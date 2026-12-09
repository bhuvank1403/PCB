"""Write reproducible tables and links for the exploratory baseline report."""
from run_baseline import OUT
import json


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"]*len(headers)) + " |"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def p(x):
    return f"{x:.4%}" if 0 < x < .01 else f"{x:.1%}"


def main():
    r=json.loads((OUT/"results.json").read_bytes())
    settings=json.loads((OUT/"run_settings.json").read_bytes())
    summary=r["summary"]
    source=r["source_control"]
    by_key={e["variant"]:e for e in summary}
    winner=max(summary,key=lambda e:e["f2"])
    ap_winner=max(summary,key=lambda e:e["map50"])
    key=winner["variant"]
    detail=r["per_class"]
    fixed_fields=["precision","recall","f1","f2","map50","map50_95"]
    tile_count=sum(x["total_tiles"] for x in summary)
    support=sum(x["support"] for x in detail if x["variant"]=="E1")
    f2gain=winner["f2"]-by_key["E1"]["f2"]
    gap=source[0]["map50"]-by_key["E1"]["map50"]
    lines=[
        "# DefectDet frozen M2 baseline",
        "",
        f"Exploratory replay on **{settings['images']} recovered green solder-masked PCB photographs** with **{support} compatible defect boxes**. "
        f"**{key} ({winner['method']})** had the highest observed F2 ({p(winner['f2'])}). "
        f"**{ap_winner['variant']} ({ap_winner['method']})** had the highest mAP50 ({p(ap_winner['map50'])}). "
        f"The baseline E1 to best observed F2 change was **{f2gain*100:+.1f} percentage points**. "
        "Variant ranking is descriptive and uses the same images as the reported metrics. [Dataset integrity](DATASET_INTEGRITY_REPORT.md)",
        "",
        "## Operating point and AP",
        "",
        table(["Variant","Precision","Recall","F1","F2","mAP50","mAP50–95","TP / FP / FN"],
              [[row["variant"]+" · "+row["method"],*[p(row[k]) for k in fixed_fields],
                f'{row["tp"]} / {row["fp"]} / {row["fn"]}'] for row in summary]),
        "",
        "Precision, recall, F1 and F2 are micro-averaged at score >0.25 and IoU ≥0.50. "
        "AP uses predictions above 0.001, class-wise 101-point interpolation, and equal class weights. "
        "mAP50–95 averages IoU 0.50 through 0.95 in 0.05 steps. "
        "At each IoU, score-ordered predictions match the highest-IoU unmatched ground truth of the same class in that image. "
        "Each ground-truth box can match once. Model classes 2 (mousebite) and 5 (pin-hole) are out of scope. "
        "After attempting compatible matching, a remaining compatible prediction is ignored when at least half its predicted area overlaps a missing-pad box. "
        "The results CSV includes strict precision with these ignored predictions counted as false positives. "
        "All unsupported predictions above the post-NMS score floor are retained in the raw JSONL files. Separate CSVs report those at the operating threshold. "
        "FP and FN counts describe this annotated cohort. No verified good-board false-alarm rate is available. "
        "[Results CSV](results.csv) · [Unsupported predictions](unsupported_predictions_summary.csv) · [Precision-recall curves](precision_recall.png)",
        "",
        "## Per-class results",
        "",
        table(["Variant","Class","Support","AP50","AP50–95","Recall","TP / FP / FN"],
              [[d["variant"],d["class_name"],d["support"],p(d["ap50"]),p(d["ap50_95"]),p(d["recall"]),
                f'{d["tp"]} / {d["fp"]} / {d["fn"]}'] for d in detail]),
        "",
        "[Per-class CSV](per_class.csv) · [Per-class plots](per_class_performance.png) · [Prefix-level metrics](by_candidate_prefix.csv)",
        "",
        "## Defect size",
        "",
        "Size is the shorter ground-truth box edge in native pixels. Counts come from the same one-to-one matches as overall recall. "
        "Box size is an annotation measure and does not calibrate physical defect size. Very small and large bins have limited support.",
        "",
        table(["Variant","<32 px","32–<64 px","64–<128 px","≥128 px"],
              [[v,*[f'{d["tp"]}/{d["support"]} ({p(d["recall"])})' if d["support"] else "0 support"
                     for d in r["defect_size"] if d["variant"]==v and d["class_id"]=="all"]] for v in by_key]),
        "",
        "[Size recall plot](recall_by_defect_size.png) · [Recall by size and class](defect_size_recall.csv)",
        "",
        "## Latency, CPU memory and tiles",
        "",
        table(["Variant","Mean ms","P95 ms","Mean RSS MiB","Max sampled RSS MiB","Calls per frame min / mean / max","Total calls","Cap hits"],
              [[s["variant"],f'{s["mean_ms"]:.1f}',f'{s["p95_ms"]:.1f}',f'{s["mean_rss_mib"]:.1f}',
                f'{s["max_rss_mib"]:.1f}',f'{s["min_tiles"]} / {s["mean_tiles"]:.2f} / {s["max_tiles"]}',
                s["total_tiles"],s["capped_calls"]] for s in summary]),
        "",
        "Measured on a Windows laptop with an Intel Core i5-12450HX using ONNX Runtime CPU (four intra-op threads), OpenCV (one thread), "
        "and the verified M2 FP32 800 model. One warmed process replayed all variants on every image. "
        "Image order was seeded and variant order rotated by image. Timings start after decode and hashing and include preprocessing, tile copies, "
        "letterboxing, inference, and local and merged NMS. Dataset I/O, metric scoring, and chart generation are outside the timing interval. "
        f"RSS samples were taken after each frame/variant. The shared process measured {settings['initial_rss_mib']:.1f} MiB before loading the model "
        f"and {settings['warmed_rss_mib']:.1f} MiB after warmup. These samples include allocator reuse and do not measure instantaneous peak RSS or exclusive per-variant memory. "
        "Frame means and P95s describe this host and run. Each whole-frame variant uses one call. "
        f"The replay used {tile_count:,} model calls in total, excluding warmup. [Accuracy versus latency](accuracy_latency.png) · [Run settings](run_settings.json)",
        "",
        "Whole frames use the production 800-pixel letterbox. E2 uses grayscale replicated across channels. "
        "E3 and E5 use grayscale CLAHE (clip limit 2.0, 8×8 grid) applied to the whole source frame before resizing or cropping, respectively. "
        "E4 and E5 use native 800×800 crops at 600 px stride, add terminal tiles flush to the far edges, translate detections to original coordinates "
        "and merge with class-aware NMS at IoU 0.70. Terminal overlap can exceed 200 px. The per-call cap is 1,000 output detections.",
        "",
        "## DeepPCB domain gap",
        "",
        "The historical 150-image binary DeepPCB reference was rescored using the same four classes, thresholds, and matching rules. "
        "DeepPCB source-only labels were treated as ignore regions using the same predicted-area rule as target missing pads. "
        "E1–E4 use historical C1, C2, C3, and C8 predictions. E5 uses C3 because each native 640×640 reference frame fits in one tile, "
        "so the preprocessed input is identical. This is a descriptive comparison across datasets. Historical timing was excluded.",
        "",
        table(["Variant","DeepPCB mAP50","DefectDet mAP50","DeepPCB recall","DefectDet recall","mAP50 change (pp)"],
              [[d["variant"],p(d["map50"]),p(t["map50"]),p(d["recall"]),p(t["recall"]),
                f'{(t["map50"]-d["map50"])*100:+.1f}'] for d,t in zip(source,summary)]),
        "",
        f"E1 mAP50 was {gap*100:.1f} percentage points lower on DefectDet. Differences in trace contrast, mask texture, silkscreen and reflective pads "
        "coincide with a large framing and resolution change from 640×640 source images to roughly 2,000-pixel board photos. "
        "Downsampling can suppress defect detail. Class mix, box geometry, and design composition also differ, so the comparison cannot attribute the gap to mask or scale alone. "
        "[Domain comparison plot](deep_pcb_domain_gap.png) · [Source rescoring](deep_pcb_reference_rescored.csv) · [Source per class](deep_pcb_reference_per_class.csv)",
        "",
        "## Visual analysis",
        "",
    ]
    for mode in by_key:
        links=[("truth versus predictions","ground_truth_vs_predictions"),("hits","successful_detections"),
               ("misses","missed_defects"),("false positives","false_positives")]
        valid=[f"[{label}]({mode}_{name}.jpg)" for label,name in links if (OUT/f"{mode}_{name}.jpg").exists()]
        lines.append(f"- **{mode}** " + " · ".join(valid))
    lines.extend(["","E1 through E4 produced zero operating-point hits. E5 matched two short circuits, both under candidate prefix 106. "
                  "They were the only target true positives at the operating point. Subthreshold examples show genuine IoU matches retained for AP. "
                  "The DeepPCB control examples show source-domain hits at the same operating point. "
                  "[Both DefectDet hits](E5_both_operating_point_hits.jpg) ? [E2 subthreshold](E2_subthreshold_matches.jpg) ? [E3 subthreshold](E3_subthreshold_matches.jpg) ? "
                  "[E5 subthreshold](E5_subthreshold_matches.jpg) ? [DeepPCB hits](deep_pcb_successful_detections.jpg)",
                  "",
                  "A fresh E1 replay of 10 historical DeepPCB frames reproduced 35 TP, 13 FP, 2 FN, and AP50 of 93.40% for the four scored classes. "
                  "[Live positive control](live_deep_pcb_positive_control.json)",
                  "",
                  "All variants use the same four whole-frame examples. Close-ups use per-class high-confidence hits and false positives, "
                  "and large missed ground-truth boxes. They illustrate cases and do not estimate how common each visual failure is. "
                  "[Selected cases and coordinates](visual_examples.csv)","","## Reproducibility","",
                  "The original archive, recovered PNGs, production dashboard, and model weights were preserved. "
                  "The model SHA-256 matched the established frozen hash before and after replay. "
                  "This run used no training. [Replay script](run_baseline.py) · [Analysis script](analyze_baseline.py) · "
                  "[Transfer learning assessment](TRANSFER_LEARNING_RECOMMENDATION.md)"])
    (OUT/"DEFECTDET_BASELINE_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
