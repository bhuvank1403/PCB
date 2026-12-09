"""Summarize completed or interrupted DefectDet R1/R2 training from measured artifacts."""
import csv
import json
from pathlib import Path
import shutil
import statistics

from preflight import OUT,ROOT,EXPERIMENT,WEIGHTS,READY,sha,write_json


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="",encoding="utf-8-sig") as stream:
        return [{k.strip():v.strip() for k,v in row.items()} for row in csv.DictReader(stream)]


def aggregate(tag):
    folder=EXPERIMENT/"runs"/tag
    results=read_csv(folder/"results.csv")
    gpu=[row for path in sorted(OUT.glob(f"{tag}_gpu_epochs_*.csv")) for row in read_csv(path)]
    attempts=[json.loads(path.read_bytes()) for path in sorted(OUT.glob(f"{tag}_attempt_*.json"))]
    end=OUT/f"{tag}_completion.json"
    complete=json.loads(end.read_bytes()) if end.exists() else {}
    last=folder/"weights/last.pt"
    info=OUT/f"{tag}_active_verification.json"
    stats=dict(run=tag,epochs_logged=len(results),last_logged_epoch=int(float(results[-1]["epoch"])) if results else 0,
               verified=bool(info.exists()),checkpoint_exists=last.exists(),completed=bool(complete),
               elapsed_s=sum(x.get("duration_s",0) for x in attempts),gpu_samples=len(gpu))
    if attempts and "duration_s" not in attempts[-1] and gpu:
        stats["elapsed_s"]+=float(gpu[-1]["elapsed_s"])
    if gpu:
        stats.update(peak_allocated_mib=max(float(r["max_allocated_mib"]) for r in gpu),
                     peak_reserved_mib=max(float(r["max_reserved_mib"]) for r in gpu),
                     max_used_sample_mib=max(float(r["cuda_used_at_epoch_end_mib"]) for r in gpu),
                     median_completed_epoch_s=statistics.median(float(r["epoch_s"]) for r in gpu))
    if complete:
        assert stats["last_logged_epoch"]==100 and len(results)==100 and sha(last)==complete["last_sha256"]
        stats.update(last_sha256=complete["last_sha256"], final_development=complete["final_development_diagnostics"])
    if folder.exists():
        for name in ("args.yaml","results.csv","results.png"):
            source=folder/name
            if source.is_file():
                shutil.copyfile(source,OUT/f"{tag}_actual_{name}")
    return stats,results


def render(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout="constrained")
    for ax,short in zip(axes,("box","cls","dfl")):
        for tag,data in rows.items():
            if data:
                ax.plot([int(float(r["epoch"])) for r in data],
                        [float(r[f"train/{short}_loss"]) for r in data],
                        label=tag,linewidth=1.6)
        ax.set(title=f"{short.upper()} training loss",xlabel="Epoch",ylabel="Loss")
        ax.grid(alpha=.25)
        if any(rows.values()):
            ax.legend()
    fig.savefig(OUT/"matched_training_losses.png",dpi=180)
    plt.close(fig)


def main():
    stats,rows={},{}
    for tag in ("R1","R2"):
        stats[tag],rows[tag]=aggregate(tag)
    if any(rows.values()):
        render(rows)
    pre=json.loads((OUT/"preflight.json").read_bytes())
    assert all(sha(WEIGHTS[tag])==digest for tag,digest in pre["checkpoint_sha256"].items())
    assert sha(READY/"holdout_manifest.json")==pre["holdout_manifest_sha256"]
    write_json(OUT/"training_summary.json",stats)
    report=[
      "# R1 and R2 DefectDet training",
      "",
      "The 199 development images form one connected component of 12 candidate prefixes. "
      "Splitting them for validation would put linked layouts on both sides. "
      "The protocol therefore fixed both runs at 100 epochs and selected the final epoch checkpoint. "
      "The isolated dataset tree contains 199 development images and 957 labels, with zero overlapping holdout IDs or image hashes. "
      "Both YAML train and diagnostic entries resolve to the same sealed development list. "
      "Runtime checks verify both loaders before the first optimization step. "
      "The 24-image holdout was excluded from training, diagnostics, selection, and tuning. [Preflight evidence](preflight.json)",
      "",
      "Both runs used 960 px RGB, batch 4, seed 42, AMP, four training workers, CUDA GPU 0, AdamW, "
      "and identical augmentation and optimization settings. The source checkpoints remained unchanged. "
      "Ultralytics early stopping was disabled with infinite patience. The wrapper left the final "
      "`last.pt` resumable and skipped the library's usual second validation pass on `best.pt`. "
      "Only `last.pt` at epoch 100 is designated for the future comparison. [R1 recipe](R1_100.yaml) · [R2 recipe](R2_100.yaml)",
      "",
      "## Completion and resources",
      "",
      "| Run | Initialization | Epochs logged | Status | Duration | Peak Torch allocated / reserved |",
      "| --- | --- | ---: | --- | ---: | ---: |",
    ]
    metric=lambda val:f"{val:.4f}" if val is not None else "Unavailable"
    for tag,s in stats.items():
        source="COCO-pretrained YOLO11n" if tag=="R1" else "DeepPCB-trained M2"
        state="Completed" if s["completed"] else "Interrupted or in progress" if s["epochs_logged"] or s["verified"] else "No completed epochs"
        mem=(f"{s['peak_allocated_mib']:.0f} / {s['peak_reserved_mib']:.0f} MiB"
             if "peak_allocated_mib" in s else "Unavailable")
        report.append(f"| {tag} | {source} | {s['last_logged_epoch']}/100 | {state} | {s['elapsed_s']/60:.2f} min | {mem} |")
    report.extend(["","Durations sum measured trainer attempts, including the last development diagnostic when complete. "
                   "GPU peaks are CUDA allocator measurements. Device-wide use was separately sampled at the end of each epoch. "
                   "R1 began on battery and switched to AC during training. R2 began on AC. Durations describe these runs without controlling for the power transition.",
                   ""])
    for tag,s in stats.items():
        log_links=[f"[Console log]({path.name})" for path in sorted(OUT.glob(f"{tag}_console_*.log"))]
        gpu_links=[f"[GPU epoch samples]({path.name})" for path in sorted(OUT.glob(f"{tag}_gpu_epochs_*.csv"))]
        misc=[f"[{name}]({filename})" for name,filename in [
            ("Active configuration",f"{tag}_active_verification.json"),("Actual training args",f"{tag}_actual_args.yaml"),
            ("Losses and metrics CSV",f"{tag}_actual_results.csv"),("Ultralytics plots",f"{tag}_actual_results.png")]
            if (OUT/filename).exists()]
        report.append(f"- **{tag}** " + " · ".join(log_links+gpu_links+misc))
        if s["completed"]:
            report.append(f"  - Final checkpoint `datasets_real_world/defectdet/training_100/runs/{tag}/weights/last.pt`. SHA-256 `{s['last_sha256']}`.")
    report.extend(["","The verified heads have five outputs per scale, ordered open circuit, short circuit, spur, spurious copper, and missing pad.",
                    "","## Final development diagnostics","",
                    "These scores reuse fitting images. Interpret them as in-sample fit checks. "
                    "The holdout has not been evaluated, and these scores do not establish generalization or a preferred model. "
                    "The zero diagnostic cells before the final epoch are framework placeholders.",
                    "",
                    "| Run | Precision | Recall | mAP50 | mAP50–95 |",
                    "| --- | ---: | ---: | ---: | ---: |"])
    for tag,s in stats.items():
        metrics=s.get("final_development",{})
        vals=[metric(metrics.get(k)) for k in ("metrics/precision(B)","metrics/recall(B)","metrics/mAP50(B)","metrics/mAP50-95(B)")]
        report.append(f"| {tag} | "+" | ".join(vals)+" |")
    if any(rows.values()):
        report.extend(["","[Matched training loss curves](matched_training_losses.png)"])
    if not all(s["completed"] for s in stats.values()):
        report.extend(["","## Resume from a saved epoch","","Run from `C:/PCB`. The commands retain the prescribed batch, AMP, worker count, dataset and epoch budget.",
                       "","\x60\x60\x60powershell"])
        for tag,s in stats.items():
            if not s["completed"]:
                suffix=" --resume" if s["checkpoint_exists"] else ""
                report.append(f".\\.venv\\Scripts\\python.exe domain_adaptation_results/defectdet_training_100/train_one.py {tag}{suffix}")
        report.append("\x60\x60\x60")
    report.extend(["","The dataset and binary checkpoints are covered by the existing `/datasets_real_world/` Git ignore rule. "
                    "The production engine and dashboard were preserved. No commit or push was performed."])
    if (OUT/"final_checkpoint_verification.json").exists():
        report.extend(["","[Final checkpoint verification](final_checkpoint_verification.json)"])
    (OUT/"R1_R2_TRAINING_REPORT.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    main()
