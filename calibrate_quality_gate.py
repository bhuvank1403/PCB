"""Leave-one-group-out calibration and evaluation of an interpretable PCB quality gate."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pcb_quality import QualityRuleThresholds, evaluate_quality_rules


BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "image_quality_robustness_results" / "robustness_per_image.csv"
OUT_DIR = BASE_DIR / "quality_gate_results"
GROUPS = ["44000", "50600", "77000"]
PRIMARY_THRESHOLD = 0.25


def load_per_image_rows(threshold: float = PRIMARY_THRESHOLD) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with INPUT_CSV.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if abs(float(r["threshold"]) - threshold) > 1e-9:
                continue
            parsed = dict(r)
            for int_col in ("gt_count", "pred_count", "tp", "fp", "fn", "critical_fn", "zero_detections", "missed_critical"):
                parsed[int_col] = int(r[int_col])
            for float_col in (
                "laplacian_var",
                "tenengrad",
                "gray_mean",
                "gray_std",
                "pct_dark",
                "pct_bright",
                "noise_proxy",
                "dynamic_range_p95_p5",
            ):
                parsed[float_col] = float(r[float_col])
            rows.append(parsed)

    # Attach paired clean FN and critical FN
    clean_by_file = {
        r["filename"]: r for r in rows if r["condition"] == "original"
    }
    for r in rows:
        base = clean_by_file[r["filename"]]
        r["add_fn"] = r["fn"] - base["fn"]
        r["add_crit_fn"] = r["critical_fn"] - base["critical_fn"]
        r["unreliable_fn"] = int(r["add_fn"] >= 1)
        r["unreliable_crit"] = int(r["add_crit_fn"] >= 1)
    return rows


def evaluate_policy(
    rows: list[dict[str, Any]],
    thresholds: QualityRuleThresholds,
    label_key: str = "unreliable_fn",
) -> dict[str, Any]:
    n = len(rows)
    clean_rows = [r for r in rows if r["condition"] == "original"]
    bad_rows = [r for r in rows if r[label_key] == 1]

    rejected_flags = [
        len(evaluate_quality_rules(r, thresholds)) > 0 for r in rows
    ]
    n_rej = sum(rejected_flags)
    n_acc = n - n_rej

    clean_rej = sum(
        1 for r, rej in zip(rows, rejected_flags) if r["condition"] == "original" and rej
    )
    bad_caught = sum(
        1 for r, rej in zip(rows, rejected_flags) if r[label_key] == 1 and rej
    )

    acc_tp = sum(r["tp"] for r, rej in zip(rows, rejected_flags) if not rej)
    acc_fn = sum(r["fn"] for r, rej in zip(rows, rejected_flags) if not rej)
    acc_crit_fn = sum(r["critical_fn"] for r, rej in zip(rows, rejected_flags) if not rej)

    rej_tp = sum(r["tp"] for r, rej in zip(rows, rejected_flags) if rej)
    rej_fn = sum(r["fn"] for r, rej in zip(rows, rejected_flags) if rej)
    rej_crit_fn = sum(r["critical_fn"] for r, rej in zip(rows, rejected_flags) if rej)

    total_fn_all = acc_fn + rej_fn

    return {
        "n_total": n,
        "coverage": n_acc / n if n else 0.0,
        "rejection_fraction": n_rej / n if n else 0.0,
        "clean_acceptance": 1.0 - (clean_rej / len(clean_rows) if clean_rows else 0.0),
        "clean_rejection": clean_rej / len(clean_rows) if clean_rows else 0.0,
        "bad_detection_recall": bad_caught / len(bad_rows) if bad_rows else 0.0,
        "accepted_recall": acc_tp / (acc_tp + acc_fn) if (acc_tp + acc_fn) else 0.0,
        "accepted_fn": int(acc_fn),
        "accepted_critical_fn": int(acc_crit_fn),
        "rejected_fn": int(rej_fn),
        "rejected_critical_fn": int(rej_crit_fn),
        "overall_fn_including_abstentions": int(total_fn_all),
    }


def fit_thresholds_on_train(
    train_rows: list[dict[str, Any]],
    max_clean_reject_rate: float = 0.03,
    mode: str = "multi_rule",
    label_key: str = "unreliable_fn",
) -> QualityRuleThresholds:
    """Tune interpretable rule cutoffs on training groups only."""
    clean = [r for r in train_rows if r["condition"] == "original"]
    max_clean_rej = int(np.floor(max_clean_reject_rate * len(clean)))

    # Candidate quantiles from clean training images for each single-feature direction
    # Low-bound features: tenengrad, laplacian_var, gray_mean, gray_std, dynamic_range_p95_p5
    # High-bound features: noise_proxy, gray_mean, pct_dark, pct_bright
    ten_q = np.quantile([r["tenengrad"] for r in clean], np.linspace(0.0, 0.10, 21))
    lap_q = np.quantile([r["laplacian_var"] for r in clean], np.linspace(0.0, 0.10, 21))

    if mode == "sharpness_only":
        best_score = -1.0
        best_thr = QualityRuleThresholds()
        for t_cut in ten_q:
            thr = QualityRuleThresholds(min_tenengrad=float(t_cut))
            m = evaluate_policy(train_rows, thr, label_key=label_key)
            if (1.0 - m["clean_acceptance"]) * len(clean) <= max_clean_rej + 1e-9:
                if m["bad_detection_recall"] > best_score:
                    best_score = m["bad_detection_recall"]
                    best_thr = thr
        return best_thr

    # Multi-rule greedy + coordinate refinement constrained by clean rejection budget
    noise_cands = np.quantile([r["noise_proxy"] for r in clean], [0.95, 0.98, 0.99, 1.0])
    # Also include midpoints above max clean noise_proxy so severe/moderate noise is caught cleanly
    max_clean_noise = max(r["noise_proxy"] for r in clean)
    noise_cands = np.unique(
        np.concatenate([noise_cands, np.linspace(max_clean_noise, max_clean_noise * 2.5, 10)])
    )
    std_cands = np.quantile([r["gray_std"] for r in clean], [0.0, 0.01, 0.02, 0.05])
    mean_low_cands = np.quantile([r["gray_mean"] for r in clean], [0.0, 0.01, 0.02])
    dark_cands = np.quantile([r["pct_dark"] for r in clean], [0.98, 0.99, 1.0])

    # Step 1: pick best sharpness cutoff (tenengrad) with small budget
    best_ten = float(ten_q[0])
    best_bad = -1.0
    for t_cut in ten_q:
        thr = QualityRuleThresholds(min_tenengrad=float(t_cut))
        m = evaluate_policy(train_rows, thr, label_key=label_key)
        if m["clean_rejection"] <= max_clean_reject_rate * 0.5 + 1e-9:
            if m["bad_detection_recall"] > best_bad:
                best_bad = m["bad_detection_recall"]
                best_ten = float(t_cut)

    # Step 2: add noise_proxy cutoff (catches gaussian_noise where sharpness rises)
    best_noise = float(noise_cands[-1])
    best_bad = -1.0
    for n_cut in noise_cands:
        thr = QualityRuleThresholds(min_tenengrad=best_ten, max_noise_proxy=float(n_cut))
        m = evaluate_policy(train_rows, thr, label_key=label_key)
        if m["clean_rejection"] <= max_clean_reject_rate * 0.8 + 1e-9:
            if m["bad_detection_recall"] > best_bad:
                best_bad = m["bad_detection_recall"]
                best_noise = float(n_cut)

    # Step 3: refine contrast/exposure guard within full budget
    best_thr = QualityRuleThresholds(min_tenengrad=best_ten, max_noise_proxy=best_noise)
    best_bad = evaluate_policy(train_rows, best_thr, label_key=label_key)["bad_detection_recall"]

    for s_cut in std_cands:
        for m_low in mean_low_cands:
            for d_cut in dark_cands:
                thr = QualityRuleThresholds(
                    min_tenengrad=best_ten,
                    max_noise_proxy=best_noise,
                    min_gray_std=float(s_cut),
                    min_gray_mean=float(m_low),
                    max_pct_dark=float(d_cut) + 5.0,
                )
                m = evaluate_policy(train_rows, thr, label_key=label_key)
                if m["clean_rejection"] <= max_clean_reject_rate + 1e-9:
                    if m["bad_detection_recall"] > best_bad:
                        best_bad = m["bad_detection_recall"]
                        best_thr = thr

    return best_thr


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_per_image_rows(PRIMARY_THRESHOLD)

    # Condition-level summary of additional misses
    cond_stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "unreliable_fn": 0, "unreliable_crit": 0, "sum_add_fn": 0}
    )
    for r in rows:
        key = (r["condition"], r["severity"])
        cond_stats[key]["n"] += 1
        cond_stats[key]["unreliable_fn"] += r["unreliable_fn"]
        cond_stats[key]["unreliable_crit"] += r["unreliable_crit"]
        cond_stats[key]["sum_add_fn"] += r["add_fn"]

    # Leave-one-group-out evaluation
    fold_rows: list[dict[str, Any]] = []
    candidate_modes = ["no_gate", "sharpness_only", "multi_rule"]
    oos_predictions: dict[str, list[tuple[dict[str, Any], bool]]] = defaultdict(list)

    for held_out in GROUPS:
        train_rows = [r for r in rows if r["group_id"] != held_out]
        test_rows = [r for r in rows if r["group_id"] == held_out]

        for mode in candidate_modes:
            if mode == "no_gate":
                thr = QualityRuleThresholds()
            else:
                thr = fit_thresholds_on_train(
                    train_rows, max_clean_reject_rate=0.03, mode=mode, label_key="unreliable_fn"
                )
            metrics = evaluate_policy(test_rows, thr, label_key="unreliable_fn")
            fold_rows.append(
                {
                    "held_out_group": held_out,
                    "policy": mode,
                    **metrics,
                    "thresholds_json": json.dumps(thr.to_dict()),
                }
            )
            for r in test_rows:
                rej = len(evaluate_quality_rules(r, thr)) > 0
                oos_predictions[mode].append((r, rej))

    with (OUT_DIR / "logo_fold_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fold_rows)

    # Aggregate out-of-fold metrics
    agg_summary: list[dict[str, Any]] = []
    for mode in candidate_modes:
        pairs = oos_predictions[mode]
        all_r = [p[0] for p in pairs]
        all_rej = [p[1] for p in pairs]
        n = len(all_r)
        clean_n = sum(1 for r in all_r if r["condition"] == "original")
        bad_n = sum(1 for r in all_r if r["unreliable_fn"] == 1)
        clean_rej = sum(1 for r, rej in pairs if r["condition"] == "original" and rej)
        bad_caught = sum(1 for r, rej in pairs if r["unreliable_fn"] == 1 and rej)
        acc_tp = sum(r["tp"] for r, rej in pairs if not rej)
        acc_fn = sum(r["fn"] for r, rej in pairs if not rej)
        acc_crit_fn = sum(r["critical_fn"] for r, rej in pairs if not rej)
        rej_fn = sum(r["fn"] for r, rej in pairs if rej)
        agg_summary.append(
            {
                "policy": mode,
                "coverage": (n - sum(all_rej)) / n,
                "rejection_fraction": sum(all_rej) / n,
                "clean_acceptance": 1.0 - clean_rej / clean_n,
                "bad_detection_recall": bad_caught / bad_n,
                "accepted_recall": acc_tp / (acc_tp + acc_fn) if (acc_tp + acc_fn) else 0.0,
                "accepted_fn": acc_fn,
                "accepted_critical_fn": acc_crit_fn,
                "rejected_fn": rej_fn,
            }
        )

    with (OUT_DIR / "policy_comparison_oof.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(agg_summary[0].keys()))
        writer.writeheader()
        writer.writerows(agg_summary)

    # Risk-coverage sweep across clean rejection budgets on full 200 sources (provisional)
    budgets = [0.005, 0.01, 0.02, 0.03, 0.05, 0.10]
    rc_rows: list[dict[str, Any]] = []
    for b in budgets:
        thr_b = fit_thresholds_on_train(rows, max_clean_reject_rate=b, mode="multi_rule")
        m_b = evaluate_policy(rows, thr_b)
        rc_rows.append({"clean_reject_budget": b, **m_b})

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=140)
    covs = [r["coverage"] * 100.0 for r in rc_rows]
    acc_rec = [r["accepted_recall"] * 100.0 for r in rc_rows]
    bad_rec = [r["bad_detection_recall"] * 100.0 for r in rc_rows]
    ax.plot(covs, acc_rec, marker="o", label="Accepted-Subset Detection Recall (%)")
    ax.plot(covs, bad_rec, marker="s", label="Unreliable-Image Recall (%)")
    ax.set_xlabel("Coverage (% images accepted)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Provisional Quality Gate: Risk-Coverage Tradeoff (Synthetic Degradations)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "risk_coverage_curve.png")
    plt.close(fig)

    # Final provisional fit on all 200 sources (labeled synthetic_provisional, advisory by default)
    provisional_thr = fit_thresholds_on_train(rows, max_clean_reject_rate=0.03, mode="multi_rule")
    provisional_metrics = evaluate_policy(rows, provisional_thr)

    config_payload = {
        "mode": "advisory",
        "status": "synthetic_provisional",
        "version": "1.0",
        "thresholds": provisional_thr.to_dict(),
        "provenance": {
            "source_experiment": "image_quality_robustness_results/robustness_per_image.csv",
            "model": "onnx_export_results/M2_FP32_800.onnx",
            "threshold_evaluated": PRIMARY_THRESHOLD,
            "unreliable_definition": "add_fn >= 1 compared to paired clean image at conf > 0.25",
            "groups": GROUPS,
            "note": "Provisional thresholds fitted on synthetic DeepPCB degradations; keep advisory until recalibrated on physical camera.",
            "oof_summary": agg_summary,
            "full_fit_metrics": provisional_metrics,
        },
    }
    (OUT_DIR / "quality_gate_config.json").write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )

    # Save per-image decisions for provisional config
    dec_rows = []
    for r in rows:
        reasons = evaluate_quality_rules(r, provisional_thr)
        dec_rows.append(
            {
                "filename": r["filename"],
                "group_id": r["group_id"],
                "condition": r["condition"],
                "severity": r["severity"],
                "unreliable_fn": r["unreliable_fn"],
                "rejected_by_gate": int(len(reasons) > 0),
                "reasons": "; ".join(reasons),
            }
        )
    with (OUT_DIR / "provisional_per_image_decisions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(dec_rows[0].keys()))
        writer.writeheader()
        writer.writerows(dec_rows)

    print("OOF POLICY COMPARISON (Leave-One-Group-Out):")
    for row in agg_summary:
        print(
            f"  {row['policy']:16s} | cov={row['coverage']*100:5.1f}% | "
            f"clean_acc={row['clean_acceptance']*100:5.1f}% | "
            f"bad_recall={row['bad_detection_recall']*100:5.1f}% | "
            f"acc_recall={row['accepted_recall']*100:5.1f}% | "
            f"acc_crit_fn={row['accepted_critical_fn']}"
        )
    print("\nProvisional thresholds:", provisional_thr.to_dict())


if __name__ == "__main__":
    main()
