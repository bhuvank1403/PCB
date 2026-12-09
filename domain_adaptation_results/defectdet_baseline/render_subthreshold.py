"""Find and render score-ranked, same-class target hits below the operating point."""
import json
from itertools import groupby

import numpy as np

from run_baseline import OUT, ROOT, VARIANTS, CONFIDENCE, csv_out
from pcb_inference_engine import calculate_iou
from domain_adaptation.evaluate import audited_image, overlay, sheet, NAMES
from domain_adaptation.metrics import match

CLASSES=(0,1,3,4)


def closeup(im, gt, pred, cls):
    left,top=min(gt[0],pred[0]),min(gt[1],pred[1])
    right,bottom=max(gt[2],pred[2]),max(gt[3],pred[3])
    pad=max(32,(right-left)*.6,(bottom-top)*.6)
    x,y=max(0,int(left-pad)),max(0,int(top-pad))
    r,b=min(im.shape[1],int(np.ceil(right+pad))),min(im.shape[0],int(np.ceil(bottom+pad)))
    crop=im[y:b,x:r]
    for box,color in [(gt,(80,220,0)),(pred,(255,160,0))]:
        crop=overlay(crop,[dict(bbox=[box[0]-x,box[1]-y,box[2]-x,box[3]-y],class_id=cls)],color)
    return crop


def collect(records,predictions,scope):
    found=[]
    for record in records:
        for cls in CLASSES:
            gt=[b for b in record["boxes"] if b["class_id"]==cls and not b.get("ignore")]
            pred=[p for p in predictions[record["id"]] if p["class_id"]==cls]
            if not gt or not pred:
                continue
            eligible=set(range(len(gt)))
            outcomes,_=match(gt,pred,.50)
            for j,state in outcomes:
                if state=="tp":
                    pb=pred[j]
                    ordered=sorted(eligible)
                    overlaps=calculate_iou(np.asarray(pb["bbox"]),np.asarray([gt[g]["bbox"] for g in ordered]))
                    idx=int(np.argmax(overlaps))
                    chosen=ordered[idx]
                    eligible.remove(chosen)
                    assert overlaps[idx]>=.50
                    found.append(dict(scope=scope,image=record["id"],class_id=cls,score=pb["score"],
                            iou=float(overlaps[idx]),truth=gt[chosen]["bbox"],prediction=pb["bbox"],
                            above_operating_threshold=pb["score"]>CONFIDENCE))
    return found


def render(file,rows,lookup):
    panels=[]
    for cls, group in groupby(sorted(rows,key=lambda e:e["class_id"]),key=lambda e:e["class_id"]):
        best=max(group,key=lambda e:e["score"])
        im=audited_image(lookup[best["image"]])
        panels.append((f"{NAMES[cls]} | {best['image']} | score {best['score']:.4f} | IoU {best['iou']:.2f}",
                       closeup(im,best["truth"],best["prediction"],cls)))
    sheet(OUT/file,panels)


def main():
    records=json.loads((OUT/"valid_manifest.json").read_bytes())
    all_hits=[]
    for key in VARIANTS:
        with (OUT/f"{key}_predictions.jsonl").open() as stream:
            preds={row["id"]:row["predictions"] for line in stream if (row:=json.loads(line))}
        subset=collect(records,preds,key)
        all_hits.extend(subset)
        render(f"{key}_subthreshold_matches.jpg",[e for e in subset if not e["above_operating_threshold"]],
               {r["id"]:r for r in records})
    csv_out("target_matches_all_retained_scores.csv",all_hits)
    source=[r for r in json.loads((ROOT/"domain_adaptation_results/deep_pcb_reference_manifest.json").read_bytes())["records"]
            if r["split"]=="test"]
    preds=json.loads((ROOT/"domain_adaptation_results/deep_pcb_reference/test_C1/detections.json").read_bytes())
    hits=collect(source,preds,"DeepPCB historical C1")
    render("deep_pcb_successful_detections.jpg",[e for e in hits if e["above_operating_threshold"]],
           {r["id"]:r for r in source})
    print("Target matches by variant and threshold",
          [(key,sum(e["scope"]==key for e in all_hits),sum(e["scope"]==key and e["above_operating_threshold"] for e in all_hits)) for key in VARIANTS])


if __name__=="__main__":
    main()
