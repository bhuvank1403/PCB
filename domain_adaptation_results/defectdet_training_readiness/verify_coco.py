"""Re-score the saved frozen outputs with independent pycocotools COCOeval."""
import contextlib
import importlib.metadata
import io
import json
import sys

import numpy as np

from prepare_defectdet import ROOT,OUT,BASELINE,write_csv,write_json
sys.path.insert(0,str(ROOT/"datasets_real_world/defectdet/.verification_coco"))
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from domain_adaptation.metrics import evaluate

CLASSES=(0,1,3,4)
MODES=[
 ("matched_strict", False,.001,10000),
 ("stock_max100", False,.001,100),
 ("stock_floor025", False,.25,100),
 ("crowd_matched_cap", True,.001,10000),
]


def xywh(box):
    x1,y1,x2,y2=box
    return [x1,y1,x2-x1,y2-y1]


def independent(records, crowd, floor, cap):
    categories=[dict(id=k+1,name=str(k)) for k in CLASSES]
    coco=COCO()
    images=[dict(id=r["coco_image_id"],width=r["width"],height=r["height"]) for r in records]
    anns=[]
    predictions=[]
    for r in records:
        image_id=r["coco_image_id"]
        for b in r["boxes"]:
            cls=b["class_id"]
            if cls not in CLASSES and not crowd:
                continue
            box=xywh(b["bbox"])
            for key in (CLASSES if cls is None else (cls,)):
                anns.append(dict(id=len(anns)+1,image_id=image_id,category_id=key+1,
                                 bbox=box,area=box[2]*box[3],iscrowd=int(cls is None)))
        for p in r["predictions"]:
            if p["class_id"] in CLASSES and p["score"]>floor:
                predictions.append(dict(image_id=image_id,category_id=p["class_id"]+1,
                                        bbox=xywh(p["bbox"]),score=p["score"]))
    coco.dataset=dict(info={},images=images,annotations=anns,categories=categories)
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
        est=COCOeval(coco,coco.loadRes(predictions),"bbox")
        est.params.maxDets=[1,10,cap]
        est.evaluate()
        est.accumulate()
    pr=est.eval["precision"][:,:,:,0,2] # all sizes, largest tested maximum
    def average(a):
        return float(a[a>=0].mean())
    tp=fp=fn=0
    for frame in est.evalImgs:
        if frame is None or frame["aRng"]!=est.params.areaRng[0]:
            continue
        matches=frame["dtMatches"][0]>0
        scored=(~frame["dtIgnore"][0]) & (np.asarray(frame["dtScores"])>.25)
        hits=int(np.sum(matches&scored))
        tp+=hits
        fp+=int(np.sum(~matches&scored))
        fn+=int(np.sum(~frame["gtIgnore"].astype(bool)))-hits
    return dict(map50=average(pr[0]),map50_95=average(pr),tp=tp,fp=fp,fn=fn),[
        dict(class_id=k,ap50=average(pr[0,:,i]),ap50_95=average(pr[:,:,i])) for i,k in enumerate(CLASSES)]


def main():
    source=json.loads((BASELINE/"valid_manifest.json").read_bytes())
    cases=[]
    category=[]
    for key in ("E1","E2","E3","E4","E5"):
        with (BASELINE/f"{key}_predictions.jsonl").open() as stream:
            predictions={r["id"]:r["predictions"] for line in stream if (r:=json.loads(line))}
        rows=[dict(r,predictions=predictions[r["id"]]) for r in source]
        strict=[dict(r,boxes=[b for b in r["boxes"] if b["class_id"] in CLASSES]) for r in rows]
        for name,cohort in [("project_ignore",rows),("project_strict",strict)]:
            result,_=evaluate(cohort,CLASSES)
            cases.append(dict(variant=key,protocol=name,**{k:result[k] for k in ("map50","map50_95","tp","fp","fn")}))
        for name,crowd,floor,cap in MODES:
            result,per_name=independent(rows,crowd,floor,cap)
            cases.append(dict(variant=key,protocol=name,**result))
            category.extend(dict(variant=key,protocol=name,**r) for r in per_name)
        print(key,"COCOeval complete",flush=True)
    write_csv("independent_coco_metrics.csv",cases)
    write_csv("independent_coco_per_class.csv",category)
    write_json("independent_coco_settings.json",dict(pycocotools=importlib.metadata.version("pycocotools"),
        modes=MODES, source_id_mapping={x:x+1 for x in CLASSES}, images=len(source)))


if __name__=="__main__":
    main()
