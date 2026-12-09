"""Freeze the matched fixed-epoch protocol and copy only development media."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

import yaml

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
READY=OUT.parent/"defectdet_training_readiness"
DATA=ROOT/"datasets_real_world/defectdet/defectdet_yolo_v1"
EXPERIMENT=ROOT/"datasets_real_world/defectdet/training_100"
DEV=EXPERIMENT/"development_only"
WEIGHTS={"R1": ROOT/"yolo11n.pt", "R2": ROOT/"runs/pcb_M2_group_baseline_img960/weights/best.pt"}
NAMES=["open_circuit","short_circuit","spur","spurious_copper","missing_pad"]


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,default=str)+"\n",encoding="utf-8")


def main():
    assert not EXPERIMENT.exists()
    report=(READY/"TRAINING_READINESS_REPORT.md").read_text(encoding="utf-8-sig")
    assert "199-image component stays intact" in (READY/"DEFECTDET_DATASET_PREPARATION.md").read_text(encoding="utf-8-sig")
    assert "five-class" in report
    dev=json.loads((READY/"development_manifest.json").read_bytes())
    sealed=READY/"holdout_manifest.json"
    seal=(READY/"holdout_manifest.sha256").read_text().split()[0]
    assert sha(sealed)==seal
    holdout=json.loads(sealed.read_bytes())
    assert (len(dev),len(holdout))==(199,24) and sum(r["boxes"] for r in dev)==957
    assert len({r["family"] for r in dev})==1
    prefixes={r["prefix"] for r in dev}
    links={p:set() for p in prefixes}
    with (READY/"family_links.csv").open() as stream:
        for row in csv.DictReader(stream):
            a,b=int(row["prefix_a"]),int(row["prefix_b"])
            if a in links and b in links:
                links[a].add(b)
                links[b].add(a)
    seen=set()
    todo=[min(prefixes)]
    while todo:
        p=todo.pop()
        if p not in seen:
            seen.add(p)
            todo.extend(links[p]-seen)
    assert seen==prefixes
    assert not ({r["image_sha256"] for r in dev}&{r["image_sha256"] for r in holdout})
    assert not ({r["id"] for r in dev}&{r["id"] for r in holdout})
    for name in ("images","labels"):
        (DEV/name).mkdir(parents=True)
    for row in dev:
        for kind in ("image","label"):
            src=(DATA/row[kind]).resolve()
            assert src.is_relative_to(DATA.resolve()) and src.parent.name=="development"
            dst=DEV/("images" if kind=="image" else "labels")/src.name
            assert sha(src)==row[kind+"_sha256"]
            shutil.copyfile(src,dst)
            assert sha(dst)==row[kind+"_sha256"]
    for folder in ("images","labels"):
        assert len(list((DEV/folder).iterdir()))==199
    listing=DEV/"development.txt"
    listing.write_text("".join(f"./images/{r['id']}\n" for r in dev),encoding="utf-8")
    data=DEV/"data.yaml"
    data.write_text(yaml.safe_dump(dict(path=DEV.as_posix(),train=listing.name,val=listing.name,
                    names=dict(enumerate(NAMES))),sort_keys=False),encoding="utf-8")
    initial={}
    configs={}
    for tag, source in [("R1","R1_coco_yolo11n.yaml"),("R2","R2_deep_pcb_m2.yaml")]:
        cfg=yaml.safe_load((READY/source).read_text(encoding="utf-8-sig"))
        assert (ROOT/cfg["model"]).resolve()==WEIGHTS[tag].resolve()
        initial[tag]=sha(WEIGHTS[tag])
        cfg.update(data=data.as_posix(),model=WEIGHTS[tag].as_posix(),project=(EXPERIMENT/"runs").as_posix(),
                   name=tag,epochs=100,workers=4,amp=True,batch=4,device=0,imgsz=960,seed=42,
                   val=False,patience=0,save=True,save_period=10,plots=True,verbose=True)
        (OUT/f"{tag}_100.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf-8")
        configs[tag]=cfg
    assert {k:v for k,v in configs["R1"].items() if k not in ("model","name")}=={
            k:v for k,v in configs["R2"].items() if k not in ("model","name")}
    write_json(OUT/"preflight.json",dict(holdout_manifest_sha256=seal,holdout_media_opened=False,
               connected_development_prefixes=sorted(seen),candidate_components=1,development_images=199,
               development_boxes=957,holdout_images=24,holdout_common_paths=0,holdout_common_hashes=0,
               training_train_list=listing.as_posix(),training_diagnostic_list=listing.as_posix(),
               dataset_yaml_sha256=sha(data),development_list_sha256=sha(listing),
               checkpoint_sha256=initial,dataset_root=DEV.as_posix()))
    print("Preflight passed: connected 12-prefix development component, 199 development-only files, zero holdout overlap.",flush=True)


if __name__=="__main__":
    main()
