"""Cross-check standalone ONNX against native Ultralytics PyTorch inference."""
import hashlib
import json
import os
from pathlib import Path
import sys

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT))
os.environ["YOLO_CONFIG_DIR"]=str(ROOT/"datasets_real_world/defectdet/.verification_yolo_settings")
os.environ["YOLO_AUTOINSTALL"]="false"

import cv2
import numpy as np
import torch
from ultralytics import YOLO, __version__ as ultralytics_version

from pcb_inference_engine import PCBInferenceEngine, letterbox, calculate_iou
from domain_adaptation.evaluate import MODEL, SHA256, audited_image, CAP
from domain_adaptation.metrics import evaluate
from domain_adaptation.preprocess import preprocess, tile_origins
from domain_adaptation_results.defectdet_baseline.run_baseline import predict
from prepare_defectdet import write_csv,write_json,BASELINE

CHECKPOINT=ROOT/"runs/pcb_M2_group_baseline_img960/weights/best.pt"
CLASSES=(0,1,3,4)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(values):
    return [dict(bbox=x[:4].tolist(),score=float(x[4]),class_id=int(x[5])) for x in values]


def compare(a,b,threshold):
    a=[p for p in a if p["score"]>threshold]
    b=[p for p in b if p["score"]>threshold]
    eligible=set(range(len(b)))
    diagnostics=[]
    for p in sorted(a,key=lambda item:-item["score"]):
        choices=[i for i in sorted(eligible) if b[i]["class_id"]==p["class_id"]]
        if not choices:
            continue
        iou=calculate_iou(np.array(p["bbox"]),np.array([b[i]["bbox"] for i in choices]))
        best=int(np.argmax(iou))
        if iou[best]<.95:
            continue
        j=choices[best]
        eligible.remove(j)
        diagnostics.append((float(iou[best]),abs(p["score"]-b[j]["score"]),
                            max(abs(x-y) for x,y in zip(p["bbox"],b[j]["bbox"]))))
    values=np.asarray(diagnostics).reshape(-1,3)
    return dict(onnx=len(a),pytorch=len(b),matched=len(values),
                min_iou=float(values[:,0].min()) if len(values) else "",
                max_score_delta=float(values[:,1].max()) if len(values) else "",
                max_coord_delta_px=float(values[:,2].max()) if len(values) else "")


def unpack(x):
    return np.array([p["bbox"]+[p["score"],p["class_id"]] for p in x],dtype=np.float32).reshape(-1,6)


def raw_array(value):
    return (value[0] if isinstance(value,(tuple,list)) else value).detach().cpu().numpy()


def main():
    engine_file=ROOT/MODEL
    before={str(p.relative_to(ROOT)):digest(p) for p in (engine_file,CHECKPOINT)}
    assert before[str(MODEL)]==SHA256
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    engine=PCBInferenceEngine(engine_file,threads=4,confidence=.001,max_det=CAP)
    yolo=YOLO(str(CHECKPOINT),task="detect")
    records=json.loads((BASELINE/"valid_manifest.json").read_bytes())
    picked={}
    for r in sorted(records,key=lambda r:r["coco_image_id"]):
        picked.setdefault((r["prefix"],r["side"]),r)
    samples=list(picked.values())
    tile_ids={"img173.png","img205.png","img18.png","img176.png"}
    tile_samples=[r for r in records if r["id"] in tile_ids]
    raw_rows,det_rows,merged_rows=[],[],[]
    saved={}
    partitions={}
    for method,items in [("E1",samples),("E5",tile_samples)]:
        image_scores={"onnx":[],"pytorch":[]}
        for r in items:
            image=audited_image(r)
            h,w=image.shape[:2]
            ready=preprocess(image,"C3") if method=="E5" else image
            origins=[(x,y) for y in tile_origins(h) for x in tile_origins(w)] if method=="E5" else [(0,0)]
            native=[]
            for x,y in origins:
                frame=ready[y:y+800,x:x+800].copy() if method=="E5" else ready
                result=yolo.predict(frame,imgsz=800,rect=False,device="cpu",conf=.001,iou=.70,max_det=1000,
                                    agnostic_nms=False,augment=False,half=False,save=False,verbose=False)[0]
                boxed=result.boxes
                pt=pack(torch.cat((boxed.xyxy,boxed.conf[:,None],boxed.cls[:,None]),dim=1).cpu().numpy())
                onnx=pack(engine.predict(frame)[0])
                for threshold in (.001,.25):
                    det_rows.append(dict(method=method,image=r["id"],tile_x=x,tile_y=y,threshold=threshold,
                                         **compare(onnx,pt,threshold)))
                for p in pt:
                    p["bbox"]=[v+d for v,d in zip(p["bbox"],[x,y,x,y])]
                native.extend(pt)
                if method=="E1" or (x,y)==(0,0):
                    inp,_,_,_=letterbox(frame,800)
                    ptinp=yolo.predictor.preprocess([frame])
                    assert inp.shape==tuple(ptinp.shape)==(1,3,800,800)
                    ort_raw=engine.session.run([engine.output_name],{engine.input_name:inp})[0]
                    with torch.inference_mode():
                        pt_raw=raw_array(yolo.predictor.model(ptinp))
                    assert ort_raw.shape==pt_raw.shape
                    delta=np.abs(ort_raw-pt_raw)
                    score=np.maximum(ort_raw[:,4:].max(axis=1),pt_raw[:,4:].max(axis=1))
                    active=score>.001
                    disagreement=ort_raw[:,4:].argmax(axis=1)!=pt_raw[:,4:].argmax(axis=1)
                    raw_rows.append(dict(method=method,image=r["id"],x=x,y=y,
                        input_max_abs=float(np.max(np.abs(inp-ptinp.cpu().numpy()))),
                        input_different=int(np.count_nonzero(inp!=ptinp.cpu().numpy())),
                        raw_coord_max_abs=float(delta[:,:4].max()),
                        raw_class_score_max_abs=float(delta[:,4:].max()),
                        active_anchors=int(active.sum()),active_anchor_class_disagreements=int((active&disagreement).sum())))
            if method=="E5" and native:
                # Ultralytics NMS on already decoded native per-tile predictions.
                # Class offset is larger than either source image dimension.
                from torchvision.ops import nms
                a=unpack(native)
                boxes=torch.from_numpy(a[:,:4]+a[:,5:6]*4096)
                keep=nms(boxes,torch.from_numpy(a[:,4]),.70).numpy()
                native=[native[i] for i in keep]
            merged=predict(engine,image,"C3" if method=="E5" else "C1",method=="E5")[0]
            for threshold in (.001,.25):
                merged_rows.append(dict(method=method,image=r["id"],threshold=threshold,**compare(merged,native,threshold)))
            saved[f"{method}/{r['id']}"]={"onnx":merged,"pytorch":native}
            for label,pred in [("onnx",merged),("pytorch",native)]:
                image_scores[label].append(dict(r,predictions=pred))
        partitions[method]={name:evaluate(scored,CLASSES)[0] for name,scored in image_scores.items()}
        print(method,len(items),"frames checked",flush=True)
    prior={}
    for method in partitions:
        with (BASELINE/f"{method}_predictions.jsonl").open() as stream:
            for line in stream:
                row=json.loads(line)
                key=f"{method}/{row['id']}"
                if key in saved:
                    prior[key]=compare(row["predictions"],saved[key]["onnx"],.001)
    assert len(prior)==len(saved)
    after={str(p.relative_to(ROOT)):digest(p) for p in (engine_file,CHECKPOINT)}
    assert before==after
    write_csv("native_raw_and_tensor_parity.csv",raw_rows)
    write_csv("native_per_call_parity.csv",det_rows)
    write_csv("native_merged_parity.csv",merged_rows)
    write_json("native_matched_sample_predictions.json",saved)
    write_json("native_parity_summary.json",dict(torch=torch.__version__,ultralytics=ultralytics_version,
        hashes=after,whole_frames=len(samples),tiled_frames=len(tile_samples),scores=partitions,baseline_replay=prior))


if __name__=="__main__":
    main()
