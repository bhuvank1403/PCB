"""Compare paired hits, confidence sensitivity, and projected box scale."""
from collections import Counter
import csv
import json

import numpy as np

from run_baseline import OUT, ROOT, VARIANTS, csv_out
from domain_adaptation.evaluate import audited_image, overlay, sheet
from domain_adaptation.metrics import operating_point
from pcb_inference_engine import calculate_iou


def csv_read(name):
    with (OUT/name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    records=json.loads((OUT/"valid_manifest.json").read_bytes())
    source=[r for r in json.loads((ROOT/"domain_adaptation_results/deep_pcb_reference_manifest.json").read_bytes())["records"]
            if r["split"]=="test"]
    compatible=(0,1,3,4)
    conditions=[]
    for name, cohort in [("DeepPCB",source),("DefectDet",records)]:
        ratio=lambda r:800/max(r["width"],r["height"])
        for cls in [None,*compatible]:
            dims=[(edge,edge*ratio(r)) for r in cohort for b in r["boxes"]
                  if b["class_id"] in compatible and (cls is None or b["class_id"]==cls)
                  for x1,y1,x2,y2 in [b["bbox"]] for edge in [min(x2-x1,y2-y1)]]
            native,effective=np.asarray(dims).T
            conditions.append(dict(domain=name,class_id="all" if cls is None else cls,support=len(dims),
              native_median_px=float(np.median(native)),whole_input_median_px=float(np.median(effective)),
              whole_input_under_16_px=int(np.sum(effective<16)), whole_input_under_8_px=int(np.sum(effective<8))))
    csv_out("box_scale_domain_comparison.csv",conditions)
    paired=[]
    def results(key):
        return {e["annotation_id"]:e for e in csv_read(f"{key}_matches_and_errors.csv") if e["kind"] in ("tp","fn")}
    baseline=results("E1")
    for key in list(VARIANTS)[1:]:
        other=results(key)
        assert other.keys()==baseline.keys()
        for cls in ["all",*map(str,compatible)]:
            counts=Counter((a["kind"],other[k]["kind"]) for k,a in baseline.items()
                           if cls=="all" or a["class_id"]==cls)
            paired.append(dict(variant=key,class_id=cls,recovered=counts[("fn","tp")],
                  newly_missed=counts[("tp","fn")],both_detected=counts[("tp","tp")],both_missed=counts[("fn","fn")]))
    csv_out("paired_changes_vs_E1.csv",paired)

    refs={r["id"]:r for r in records}
    fp_summary=[]
    for key in VARIANTS:
        assigned=[]
        for event in csv_read(f"{key}_matches_and_errors.csv"):
            if event["kind"]!="fp":
                continue
            truth=[b for b in refs[event["image_id"]]["boxes"] if b["class_id"] in compatible]
            box=json.loads(event["pred_box"])
            overlaps=calculate_iou(np.asarray(box),np.asarray([b["bbox"] for b in truth])) if truth else []
            cls=int(event["class_id"])
            same=max((v for v,b in zip(overlaps,truth) if b["class_id"]==cls),default=0.)
            other=max((v for v,b in zip(overlaps,truth) if b["class_id"]!=cls),default=0.)
            category=("duplicate_overlap" if same>=.50 else "other_class_overlap" if other>=.50 else
                      "partial_same_class_overlap" if same>=.10 else "low_compatible_overlap")
            assigned.append(dict(event,fp_category=category,same_class_max_iou=same,other_class_max_iou=other))
        counts=Counter(x["fp_category"] for x in assigned)
        for category in ("duplicate_overlap","other_class_overlap","partial_same_class_overlap","low_compatible_overlap"):
            fp_summary.append(dict(variant=key,fp_category=category,count=counts[category]))
        csv_out(f"{key}_fp_overlap_diagnostics.csv",assigned)
    csv_out("false_positive_overlap_summary.csv",fp_summary)

    # Reconstruct class-ranked TP/FP increments and pool across classes for threshold sensitivity.
    per=csv_read("per_class.csv")
    curve_data=csv_read("precision_recall.csv")
    sweep=[]
    for key in VARIANTS:
        score_hits=Counter()
        score_counts=Counter()
        for cls in map(str,compatible):
            cls_rows=[d for d in curve_data if d["variant"]==key and d["class_id"]==cls]
            support=int(next(d["support"] for d in per if d["variant"]==key and d["class_id"]==cls))
            last=0
            for d in cls_rows:
                score=float(d["score"])
                hits=round(float(d["recall"])*support)
                score_hits[score]+=hits-last
                score_counts[score]+=1
                last=hits
        tp=fp=0
        gt=len(baseline)
        candidates=[]
        for score,n in sorted(score_counts.items(),reverse=True):
            new=score_hits[score]
            tp+=new
            fp+=n-new
            candidates.append(dict(variant=key,score_inclusive=score,**operating_point(tp,fp,gt-tp)))
        if candidates:
            sweep.extend([dict(point="best_exploratory_f2",**max(candidates,key=lambda row:row["f2"])),
                          dict(point="lowest_retained_score",**candidates[-1])])
    csv_out("confidence_sensitivity.csv",sweep)

    panels=[]
    for label, cohort in [("DeepPCB",source),("DefectDet",records)]:
        chosen = next(r for r in cohort if sum(b["class_id"] in compatible for b in r["boxes"])>=4)
        im=audited_image(chosen)
        panels.append((f"{label} | {chosen['id']} | {chosen['width']} x {chosen['height']}",
                       overlay(im,[b for b in chosen["boxes"] if b["class_id"] in compatible],(80,220,0))))
    sheet(OUT/"deep_pcb_vs_defectdet_examples.jpg",panels)


if __name__=="__main__":
    main()
