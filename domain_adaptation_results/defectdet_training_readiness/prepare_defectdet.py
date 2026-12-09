"""Prepare an isolated five-class YOLO dataset from the verified DefectDet cohort."""
import csv
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from domain_adaptation.preprocess import tile_origins

DATA = ROOT / "datasets_real_world/defectdet/defectdet_yolo_v1"
BASELINE = OUT.parent / "defectdet_baseline"
AUDIT = OUT.parent / "defectdet_audit"
NAMES = ["open_circuit", "short_circuit", "spur", "spurious_copper", "missing_pad"]
CLASS_ID = dict(OC=0, SC=1, SP=2, SPC=3, MP=4)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_csv(name, records, fields=None):
    if fields is None:
        fields = list(records[0])
    with (OUT / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(records)


def read_csv(path):
    with path.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def perceptual(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    hashes = []
    for orient in (small, np.fliplr(small)):
        for k in range(4):
            rotated = np.rot90(orient, k)
            dh = cv2.resize(rotated, (9, 8), interpolation=cv2.INTER_AREA)
            coeff = cv2.dct(cv2.resize(rotated, (32, 32)).astype(np.float32))[:8, :8].flatten()[1:]
            ph = coeff > np.median(coeff)
            hashes.append((int.from_bytes(np.packbits(dh[:, :-1] > dh[:, 1:])), int.from_bytes(np.packbits(ph))))
    return hashes


def main():
    assert not DATA.exists(), f"Refusing to overwrite {DATA}"
    records = json.loads((BASELINE/"valid_manifest.json").read_bytes())
    integrity = json.loads((BASELINE/"integrity.json").read_bytes())
    assert len(records) == integrity["valid"] == 223
    assert len({r["id"] for r in records}) == 223
    assert sum(len(r["boxes"]) for r in records) == 1071
    assert all(r["zip_crc_pass"] for r in records)
    cv2.setNumThreads(1)
    evidence, hashes, pixels = [], {}, {}
    prefixes = sorted({r["prefix"] for r in records})
    root = {key: key for key in prefixes}

    def find(key):
        while root[key] != key:
            key = root[key]
        return key

    def join(a, b):
        a, b = sorted((find(a), find(b)))
        root[b] = a

    source = ROOT/"datasets_real_world/defectdet/DefectDet.partial/images"
    for row in records:
        raw = (source/row["id"]).read_bytes()
        assert sha(raw) == row["sha256"]
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        assert image.shape[:2] == (row["height"], row["width"])
        pixels[row["id"]] = sha(str(image.shape).encode() + image.tobytes())
        hashes[row["id"]] = perceptual(image)

    for pair in read_csv(AUDIT/"layout_registration_candidates.csv"):
        if pair["cross_prefix"] == "True":
            a,b = [int(pair[k].split("_")[0]) for k in ("a","b")]
            join(a,b)
            evidence.append(dict(a=pair["a"],b=pair["b"],prefix_a=a,prefix_b=b,
                                 reason="prior_sift_registration_candidate",
                                 evidence=f"inliers={pair['inliers']}; hull={pair['frame_hull_fraction']}"))
    near = []
    for a,b in itertools.combinations(records, 2):
        dh,ph = hashes[a["id"]][0]
        distances = [((dh^d).bit_count(),(ph^p).bit_count()) for d,p in hashes[b["id"]]]
        similar = [(d,p) for d,p in distances if d<=8 and p<=6]
        exact = a["sha256"]==b["sha256"] or pixels[a["id"]]==pixels[b["id"]]
        if exact or similar:
            d,p=min(similar or distances)
            ra,rb=a["prefix"],b["prefix"]
            near.append(dict(a=a["id"],b=b["id"],prefix_a=ra,prefix_b=rb,
                             exact=exact,dhash_distance=d,phash_distance=p))
            if ra!=rb:
                join(ra,rb)
                evidence.append(dict(a=a["id"],b=b["id"],prefix_a=ra,prefix_b=rb,
                                     reason="exact_or_dual_perceptual_candidate",evidence=f"exact={exact}; dHash={d}; pHash={p}"))

    members=defaultdict(list)
    for prefix in prefixes:
        members[find(prefix)].append(prefix)
    component={p:"family_"+"_".join(map(str,group)) for group in members.values() for p in group}
    families=Counter(component[r["prefix"]] for r in records)
    if len(families)<2:
        raise RuntimeError("All candidate families joined. No defensible group-disjoint holdout.")
    biggest=max(families,key=families.get)
    candidates=sorted(set(families)-{biggest})
    subsets=(keys for n in range(1,len(candidates)+1) for keys in itertools.combinations(candidates,n))
    holdout=set(min(subsets,key=lambda keys:(abs(sum(families[k] for k in keys)/len(records)-.20),-len(keys),keys)))
    manifests=defaultdict(list)
    box_rows=[]
    layout_counts=defaultdict(Counter)
    labels={}
    for row in records:
        fam=component[row["prefix"]]
        split="holdout" if fam in holdout else "development"
        w,h=row["width"],row["height"]
        yolo=[]
        counts=Counter()
        for ann in row["boxes"]:
            cls=CLASS_ID[ann["source_class"]]
            x1,y1,x2,y2=ann["bbox"]
            assert 0<=x1<x2<=w and 0<=y1<y2<=h
            coords=[(x1+x2)/(2*w),(y1+y2)/(2*h),(x2-x1)/w,(y2-y1)/h]
            line=f"{cls} "+" ".join(f"{n:.10f}" for n in coords)
            xc,yc,bw,bh=map(float,line.split()[1:])
            reverse=[(xc-bw/2)*w,(yc-bh/2)*h,(xc+bw/2)*w,(yc+bh/2)*h]
            assert np.max(np.abs(np.array(reverse)-ann["bbox"]))<1e-6
            yolo.append(line)
            counts[NAMES[cls]]+=1
            edge=min(x2-x1,y2-y1)
            origins=((x,y) for y in tile_origins(h) for x in tile_origins(w))
            margins=[min(x1-x,y1-y,x+800-x2,y+800-y2) for x,y in origins]
            max_margin=max(margins)
            box_rows.append(dict(annotation_id=ann["annotation_id"],image=row["id"],split=split,
                class_name=NAMES[cls], native_short_px=edge, px_640=edge*640/max(w,h),
                px_800=edge*800/max(w,h),px_960=edge*960/max(w,h), full_tile=max_margin>=0,
                tile_margin_px=max_margin, tile_short_px=edge if max_margin>=0 else ""))
        stem=Path(row["id"]).stem
        contents=("\n".join(yolo)+"\n").encode()
        labels[row["id"]]=contents
        target=dict(id=row["id"], original=row["original"], prefix=row["prefix"], side=row["side"],
                    token=row["token"], suffix=row["suffix"], family=fam, split=split, width=w,height=h,
                    image=f"images/{split}/{row['id']}",label=f"labels/{split}/{stem}.txt",
                    image_sha256=row["sha256"],label_sha256=sha(contents),boxes=len(yolo),
                    **{name:counts[name] for name in NAMES})
        manifests[split].append(target)
        layout_counts[split,fam,row["prefix"]].update(dict(images=1,boxes=len(yolo),**{row["side"]:1},**counts))

    assert {m["family"] for m in manifests["development"]}.isdisjoint(m["family"] for m in manifests["holdout"])
    leakage=[z for z in near if (component[z["prefix_a"]] in holdout)!=(component[z["prefix_b"]] in holdout)]
    assert not leakage
    assert sum(r["boxes"] for group in manifests.values() for r in group)==1071
    assert all(any(r[name]>0 for r in group) for group in manifests.values() for name in NAMES)
    for split, entries in manifests.items():
        for folder in ("images","labels"):
            (DATA/folder/split).mkdir(parents=True)
        for row in entries:
            dst=DATA/row["image"]
            shutil.copyfile(source/row["id"],dst)
            assert sha(dst.read_bytes())==row["image_sha256"]
            (DATA/row["label"]).write_bytes(labels[row["id"]])
        (DATA/f"{split}.txt").write_text("".join(f"./{r['image']}\n" for r in entries),encoding="utf-8")
        write_csv(f"{split}_manifest.csv",entries)
        write_json(f"{split}_manifest.json",entries)
    names="names:\n"+"".join(f"  {idx}: {name}\n" for idx,name in enumerate(NAMES))
    for filename, val in [("development.yaml","development"),("holdout_evaluation.yaml","holdout")]:
        (DATA/filename).write_text(f"path: {DATA.as_posix()}\ntrain: development.txt\nval: {val}.txt\n"+names,encoding="utf-8")
    write_csv("family_links.csv",evidence)
    write_csv("duplicate_candidates.csv",near)
    write_csv("group_distributions.csv",[
        dict(split=s,family=f,prefix=p,**{k:c[k] for k in ("images","boxes","TOP","BOTTOM",*NAMES)})
        for (s,f,p),c in sorted(layout_counts.items())])
    write_csv("defect_sizes.csv",box_rows)
    size_summary=[]
    for scope in ["all","development","holdout"]:
        for name in ["all",*NAMES]:
            subset=[r for r in box_rows if (scope=="all" or r["split"]==scope) and (name=="all" or r["class_name"]==name)]
            for method in ["px_640","px_800","px_960","tile_short_px"]:
                a=np.asarray([r[method] for r in subset if r[method]!=""])
                size_summary.append(dict(scope=scope,category=name,method=method,retained=len(a),
                    total=len(subset), min=float(a.min()), p10=float(np.percentile(a,10)), median=float(np.median(a)),
                    under_8=int(np.sum(a<8)),under_16=int(np.sum(a<16)),under_32=int(np.sum(a<32))))
    write_csv("defect_size_summary.csv",size_summary)
    holdout_path=OUT/"holdout_manifest.json"
    (OUT/"holdout_manifest.sha256").write_text(f"{sha(holdout_path.read_bytes())}  {holdout_path.name}\n",encoding="utf-8")
    write_json("split_summary.json",dict(families=dict(families), holdout_families=sorted(holdout),
        near_candidates=len(near),cross_split_candidates=len(leakage),exact_pairs=sum(x["exact"] for x in near),
        fully_contained_tile_boxes=sum(r["full_tile"] for r in box_rows),
        tile_boxes_with_16px_context=sum(r["tile_margin_px"]>=16 for r in box_rows),
        distribution={key:dict(images=len(entries),boxes=sum(r["boxes"] for r in entries),
          **{name:sum(r[name] for r in entries) for name in NAMES}) for key,entries in manifests.items()}))
    render(manifests)


def render(manifests):
    from domain_adaptation.evaluate import sheet
    colors=[(120,230,50),(40,190,255),(255,180,50),(220,80,180),(80,80,235)]
    for split,entries in manifests.items():
        panels=[]
        used=set()
        for row in sorted(entries,key=lambda r:(r["prefix"],r["side"],r["id"])):
            key=(row["prefix"],row["side"])
            if key in used:
                continue
            used.add(key)
            image=cv2.imread(str(DATA/row["image"]))
            h,w=image.shape[:2]
            for line in (DATA/row["label"]).read_text().splitlines():
                cls,xc,yc,bw,bh=map(float,line.split())
                i=int(cls)
                x1,y1=round((xc-bw/2)*w),round((yc-bh/2)*h)
                x2,y2=round((xc+bw/2)*w),round((yc+bh/2)*h)
                cv2.rectangle(image,(x1,y1),(x2,y2),colors[i],5)
                cv2.putText(image,NAMES[i],(x1,max(35,y1-10)),cv2.FONT_HERSHEY_SIMPLEX,1.05,colors[i],3,cv2.LINE_AA)
            panels.append((f"{row['id']} / {row['original']}",image))
            if len(panels)==12:
                break
        sheet(OUT/f"{split}_yolo_preview.jpg",panels)


if __name__=="__main__":
    main()
