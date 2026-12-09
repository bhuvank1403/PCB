"""Score and visualize the frozen DefectDet replay and comparable source control."""
from collections import Counter
import csv
import json

import cv2
import matplotlib.pyplot as plt
import numpy as np

from run_baseline import OUT, ROOT, VARIANTS, CONFIDENCE, csv_out, json_out
from domain_adaptation.evaluate import NAMES, audited_image, overlay, sheet
from domain_adaptation.metrics import evaluate, match, operating_point
from pcb_inference_engine import calculate_iou

CLASSES = (0, 1, 3, 4)
BINS = ("<32", "32-<64", "64-<128", ">=128")
CONTROL = dict(E1="C1", E2="C2", E3="C3", E4="C8", E5="C3")
DISPLAY = ["Open", "Short", "Spur", "Spurious copper"]


def load(path):
    return json.loads(path.read_bytes())


def score_details(records, variant):
    statuses, curves = [], []
    for cls in CLASSES:
        ranked = []
        support = 0
        for r in records:
            gt = [b for b in r["boxes"] if b["class_id"] == cls]
            ignored = [b for b in r["boxes"] if b["class_id"] not in CLASSES]
            pred = [p for p in r["predictions"] if p["class_id"] == cls]
            support += len(gt)
            matches,_ = match(gt,pred,.50,ignored)
            ranked.extend((pred[i]["score"],code) for i,code in matches)
            fixed = [p for p in pred if p["score"] > CONFIDENCE]
            strict, _ = match(gt,fixed,.50)
            active, missed = match(gt,fixed,.50,ignored)
            # The matcher consumes one ground-truth box per hit in descending score order.
            available = set(range(len(gt)))
            for index, code in active:
                p = fixed[index]
                entry = dict(variant=variant,image_id=r["id"],prefix=r.get("prefix",""),
                             class_id=cls,kind=code,score=p["score"],pred_box=p["bbox"])
                if code=="tp":
                    indices = sorted(available)
                    ious = calculate_iou(np.asarray(p["bbox"]),np.asarray([gt[i]["bbox"] for i in indices]))
                    best = int(np.argmax(ious))
                    assert ious[best]>=.50
                    idx = indices[best]
                    available.remove(idx)
                    entry.update(gt_box=gt[idx]["bbox"],iou=float(ious[best]),
                                 annotation_id=gt[idx].get("annotation_id"))
                statuses.append(entry)
            assert available==set(missed)
            for i in missed:
                statuses.append(dict(variant=variant,image_id=r["id"],prefix=r.get("prefix",""),
                    class_id=cls,kind="fn",gt_box=gt[i]["bbox"],annotation_id=gt[i].get("annotation_id")))
            active_idx = {i for i,_ in active}
            for i,code in strict:
                if i not in active_idx:
                    assert code=="fp"
                    statuses.append(dict(variant=variant,image_id=r["id"],prefix=r.get("prefix",""),
                        class_id=cls,kind="ignored_prediction",score=fixed[i]["score"],pred_box=fixed[i]["bbox"]))
        sorted_rows = sorted(ranked,key=lambda row:-row[0])
        hits = 0
        for i,(confidence,code) in enumerate(sorted_rows,1):
            hits += code=="tp"
            curves.append(dict(variant=variant,class_id=cls,score=confidence,
                               recall=hits/support,precision=hits/i))
    return statuses,curves


def strata(events, variant, domain):
    rows = []
    for cls in [None,*CLASSES]:
        items = [e for e in events if "gt_box" in e and (cls is None or e["class_id"]==cls)]
        values = [[0,0] for _ in BINS]
        for e in items:
            x1,y1,x2,y2=e["gt_box"]
            edge=min(x2-x1,y2-y1)
            size=np.searchsorted([32,64,128],edge,side="right")
            values[size][e["kind"]=="fn"]+=1
        for name,(hit,miss) in zip(BINS,values):
            rows.append(dict(domain=domain,variant=variant,class_id="all" if cls is None else cls,
                short_edge_px=name,support=hit+miss,tp=hit,fn=miss,recall=hit/(hit+miss) if hit+miss else None))
    return rows


def render_cases(records, by_variant):
    lookup = {r["id"]: r for r in records}
    selected = []
    images = {}
    def frame(image_id):
        if image_id not in images:
            images[image_id] = audited_image(lookup[image_id])
        return images[image_id]
    def boxed(image, box, cls, color):
        return overlay(image,[dict(bbox=box,class_id=cls)],color)
    def crop(image, box, cls, pred=None, color=(80,220,0)):
        x1,y1,x2,y2=box
        if pred:
            x1,y1,x2,y2=min(x1,pred[0]),min(y1,pred[1]),max(x2,pred[2]),max(y2,pred[3])
        pad=max(28,.6*max(x2-x1,y2-y1))
        x0,y0=max(0,int(x1-pad)),max(0,int(y1-pad))
        x9,y9=min(image.shape[1],int(np.ceil(x2+pad))),min(image.shape[0],int(np.ceil(y2+pad)))
        im=image[y0:y9,x0:x9].copy()
        shift=lambda b:[b[0]-x0,b[1]-y0,b[2]-x0,b[3]-y0]
        im=boxed(im,shift(box),cls,color)
        return boxed(im,shift(pred),cls,(255,160,0)) if pred else im
    base_by_class = {cls:next(r for r in records if r["prefix"]==prefix and any(b["class_id"]==cls for b in r["boxes"]))
                     for cls,prefix in zip(CLASSES,(17,21,48,94))}
    for key, (scored,events) in by_variant.items():
        panels=[]
        pred_lookup={r["id"]:r["predictions"] for r in scored}
        for r in base_by_class.values():
            image = frame(r["id"])
            gt=overlay(image,[b for b in r["boxes"] if b["class_id"] is None],(170,170,170))
            gt=overlay(gt,[b for b in r["boxes"] if b["class_id"] is not None],(80,220,0))
            good=[p for p in pred_lookup[r["id"]] if p["score"]>CONFIDENCE and p["class_id"] in CLASSES]
            unsupported=[p for p in pred_lookup[r["id"]] if p["score"]>CONFIDENCE and p["class_id"] not in CLASSES]
            pred=overlay(image,good,(255,160,0))
            pred=overlay(pred,unsupported,(160,125,190))
            problems=[e for e in events if e["image_id"]==r["id"]]
            errors=overlay(image,[dict(bbox=e["gt_box"],class_id=e["class_id"]) for e in problems if e["kind"]=="fn"],(0,155,255))
            errors=overlay(errors,[dict(bbox=e["pred_box"],class_id=e["class_id"]) for e in problems if e["kind"]=="fp"],(45,45,255))
            panels.extend([(r["id"]+" | ground truth",gt),(key+" | predictions >0.25",pred),("Misses orange / false positives red",errors)])
        sheet(OUT/f"{key}_ground_truth_vs_predictions.jpg",panels)
        for kind,filename in [("tp","successful_detections"),("fn","missed_defects"),("fp","false_positives")]:
            panels=[]
            for cls in CLASSES:
                pool=[e for e in events if e["kind"]==kind and e["class_id"]==cls]
                if kind=="fn":
                    pool.sort(key=lambda p:-min(p["gt_box"][2]-p["gt_box"][0],p["gt_box"][3]-p["gt_box"][1]))
                else:
                    pool.sort(key=lambda p:-p["score"])
                if not pool:
                    continue
                example=pool[0]
                r=lookup[example["image_id"]]
                im=frame(r["id"])
                gt,pred=example.get("gt_box"),example.get("pred_box")
                color = (0,155,255) if kind=="fn" else (45,45,255) if kind=="fp" else (80,220,0)
                snippet=crop(im,gt or pred,cls,pred if gt else None,color)
                value=(f" | score {example['score']:.2f}" if "score" in example else "")
                title=f"{NAMES[cls]} | {r['id']}{value}"
                if kind=="tp":
                    title+=f" | IoU {example['iou']:.2f}"
                panels.append((title,snippet))
                selected.append(example)
            sheet(OUT/f"{key}_{filename}.jpg",panels)
            images = {r["id"]: images[r["id"]] for r in base_by_class.values()}
    csv_out("visual_examples.csv",selected)


def plots(summary, detail, curves, sizes, control):
    plt.style.use("seaborn-v0_8-whitegrid")
    keys=list(VARIANTS)
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True,sharey=True)
    for cls,title,ax in zip(CLASSES,DISPLAY,axes.flat):
        for key in keys:
            rows=[r for r in curves if r["variant"]==key and r["class_id"]==cls]
            ax.plot([r["recall"] for r in rows],[r["precision"] for r in rows],label=key,linewidth=1.4)
        ax.set(title=title,xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1.02))
    axes[0,0].legend()
    fig.tight_layout()
    fig.savefig(OUT/"precision_recall.png",dpi=190)
    axes[0,0].set_xlim(0,max(.01,1.06*max(r["recall"] for r in curves)))
    axes[0,0].set_ylim(0,max(.005,1.10*max(r["precision"] for r in curves)))
    for ax in axes.flat:
        ax.set_xlabel("Recall (zoomed)")
        ax.set_ylabel("Precision (zoomed)")
    fig.savefig(OUT/"precision_recall_zoomed.png",dpi=190)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    fields=["ap50","ap50_95","recall"]
    for field,title,ax in zip(fields,["AP50","AP50-95","Recall at score >0.25"],axes):
        for j,key in enumerate(keys):
            y=[next(r[field] for r in detail if r["variant"]==key and r["class_id"]==c) for c in CLASSES]
            ax.bar(np.arange(4)+(j-2)*.15,y,width=.15,label=key)
        ax.set(title=title,xticks=range(4),xticklabels=DISPLAY,ylim=(0,max(.0001,1.16*max(r[field] for r in detail))))
        ax.tick_params(axis='x',rotation=26)
    axes[0].legend(ncol=2)
    fig.tight_layout()
    fig.savefig(OUT/"per_class_performance.png",dpi=190)
    plt.close(fig)
    fig, axes=plt.subplots(1,2,figsize=(11,4))
    for ax,xs,xlabel in zip(axes,["mean_ms","p95_ms"],["Mean latency (ms)","P95 latency (ms)"]):
        for r in summary:
            ax.scatter(r[xs],r["f2"])
            offset = {"E1": (-8, 7), "E2": (0, 21), "E3": (9, 7)}.get(r["variant"], (5, 5))
            ax.annotate(r["variant"],(r[xs],r["f2"]),xytext=offset,textcoords="offset points")
        ax.set(xlabel=xlabel,ylabel="F2 at score >0.25")
    fig.tight_layout()
    fig.savefig(OUT/"accuracy_latency.png",dpi=190)
    plt.close(fig)
    fig, ax=plt.subplots(figsize=(8,4))
    for key in keys:
        rows=[r for r in sizes if r["variant"]==key and r["class_id"]=="all"]
        ax.plot(BINS,[r["recall"] for r in rows],marker="o",label=key)
    ax.set(xlabel="Ground-truth short edge (native pixels)",ylabel="Recall at score >0.25",ylim=(0,1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT/"recall_by_defect_size.png",dpi=190)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for field,title,ax in zip(["map50","recall"],["Four-class mAP50","Four-class recall at score >0.25"],axes):
        ax.bar(np.arange(5)-.18,[r[field] for r in control],.36,label="Historical DeepPCB reference")
        ax.bar(np.arange(5)+.18,[r[field] for r in summary],.36,label="DefectDet recovered")
        ax.set(title=title,ylim=(0,1),xticks=range(5),xticklabels=keys)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT/"deep_pcb_domain_gap.png",dpi=190)
    plt.close(fig)


def main():
    records=load(OUT/"valid_manifest.json")
    settings=load(OUT/"run_settings.json")
    root=ROOT/"domain_adaptation_results"
    source_records=[r for r in load(root/"deep_pcb_reference_manifest.json")["records"] if r["split"]=="test"]
    reference = root/"deep_pcb_reference"
    historical = load(reference/"results.json")
    assert historical["model_sha256"]==settings["model_sha256_after"]
    assert historical["prediction_floor"]==settings["floor"] and historical["operating_confidence"]==CONFIDENCE
    assert historical["class_aware_nms_iou"]==settings["nms_iou"] and historical["cap_per_call"]==settings["cap"]
    summary,detail,curves,sizes,source_sizes,source_summary,source_detail,groups,unsupported=[],[],[],[],[],[],[],[],[]
    by_variant={}
    for key in VARIANTS:
        with (OUT/f"{key}_predictions.jsonl").open(encoding="utf-8") as f:
            entries=[json.loads(line) for line in f]
        preds={e["id"]:e["predictions"] for e in entries}
        assert len(entries)==len(preds)==len(records) and preds.keys()=={r["id"] for r in records}
        scored=[dict(r,predictions=preds[r["id"]]) for r in records]
        res,failures=evaluate(scored,CLASSES,CONFIDENCE)
        events,pr=score_details(scored,key)
        for code in ("tp","fp","fn"):
            assert res[code]==sum(e["kind"]==code for e in events)
        cases=[dict(image_id=r["id"], **p) for r in scored for p in r["predictions"]
               if p["class_id"] not in CLASSES and p["score"]>CONFIDENCE]
        csv_out(f"{key}_unsupported_predictions.csv",cases)
        csv_out(f"{key}_matches_and_errors.csv",events)
        csv_out(f"{key}_failures.csv",failures)
        with (OUT/f"{key}_timings.csv").open() as f:
            data=list(csv.DictReader(f))
        assert len(data)==len(records)
        col=lambda field: np.array([float(r[field]) for r in data])
        tiles=col("tiles").astype(int)
        stats=dict(mean_ms=float(col("total_ms").mean()), p95_ms=float(np.percentile(col("total_ms"),95)),
                   mean_rss_mib=float(col("rss_mib").mean()),max_rss_mib=float(col("rss_mib").max()),
                   mean_tiles=float(tiles.mean()),min_tiles=int(tiles.min()),max_tiles=int(tiles.max()),
                   total_tiles=int(tiles.sum()),capped_calls=int(col("capped_calls").sum()))
        ignored=sum(e["kind"]=="ignored_prediction" for e in events)
        summary.append(dict(variant=key, method=VARIANTS[key][0], **stats, ignored_missing_pad_predictions=ignored,
                            strict_precision=operating_point(res["tp"],res["fp"]+ignored,res["fn"])["precision"],
                            **{k:v for k,v in res.items() if k!="per_class"}))
        detail.extend(dict(variant=key,class_id=c,class_name=NAMES[c],**v) for c,v in res["per_class"].items())
        curves.extend(pr)
        sizes.extend(strata(events,key,"DefectDet"))
        by_variant[key]=(scored,events)
        for group in sorted({r["prefix"] for r in records}):
            counts=Counter(e["kind"] for e in events if e["prefix"]==group)
            groups.append(dict(variant=key,prefix=group,**operating_point(*(counts[k] for k in ("tp","fp","fn")))))
        for c in (2,5):
            detections=[p for p in cases if p["class_id"]==c]
            unsupported.append(dict(variant=key,class_id=c,class_name=NAMES[c],
                                    above_operating_threshold=len(detections), affected_images=len({p["image_id"] for p in detections}),
                                    above_prediction_floor=sum(p["class_id"]==c for values in preds.values() for p in values)))
        equiv=CONTROL[key]
        historical_predictions=load(reference/f"test_{equiv}"/"detections.json")
        assert historical_predictions.keys()=={r["id"] for r in source_records}
        # Source-only labels use the same ignore-region policy as target-only missing pad.
        ref=[dict(r,boxes=[dict(b,class_id=b["class_id"] if b["class_id"] in CLASSES else None) for b in r["boxes"]],
                  predictions=historical_predictions[r["id"]]) for r in source_records]
        source, _ = evaluate(ref,CLASSES,CONFIDENCE)
        source_events,_ = score_details(ref,key)
        source_sizes.extend(strata(source_events,key,"DeepPCB"))
        source_summary.append(dict(variant=key,historical_variant=equiv,**{k:v for k,v in source.items() if k!="per_class"}))
        source_detail.extend(dict(variant=key,class_id=c,class_name=NAMES[c],**v) for c,v in source["per_class"].items())
    for filename,rows in [("results.csv",summary),("per_class.csv",detail),("precision_recall.csv",curves),
        ("defect_size_recall.csv",sizes+source_sizes),("by_candidate_prefix.csv",groups),
        ("unsupported_predictions_summary.csv",unsupported),("deep_pcb_reference_rescored.csv",source_summary),
        ("deep_pcb_reference_per_class.csv",source_detail)]:
        csv_out(filename,rows)
    json_out("results.json",dict(summary=summary,per_class=detail,defect_size=sizes,unsupported=unsupported,
                                source_control=source_summary,source_per_class=source_detail))
    plots(summary,detail,curves,sizes,source_summary)
    render_cases(records,by_variant)


if __name__=="__main__":
    main()
