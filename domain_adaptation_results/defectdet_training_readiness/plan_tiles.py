"""Measure alternate native tile grids while preserving board-level split identity."""
from collections import Counter
import json

from prepare_defectdet import OUT,BASELINE,write_csv
from domain_adaptation.preprocess import tile_origins


def main():
    membership={}
    for split in ("development","holdout"):
        for r in json.loads((OUT/f"{split}_manifest.json").read_bytes()):
            membership[r["id"]]=(split,r["family"])
    records=json.loads((BASELINE/"valid_manifest.json").read_bytes())
    summaries=[]
    for stride in (600,500,400):
        grid=[]
        totals=Counter()
        metrics=Counter()
        for r in records:
            split,family=membership[r["id"]]
            maxima={}
            origins=[(x,y) for y in tile_origins(r["height"],800,stride) for x in tile_origins(r["width"],800,stride)]
            for x,y in origins:
                full,partial=[],[]
                for b in r["boxes"]:
                    x1,y1,x2,y2=b["bbox"]
                    annotation=b["annotation_id"]
                    margin=min(x1-x,y1-y,x+800-x2,y+800-y2)
                    maxima[annotation]=max(maxima.get(annotation,margin),margin)
                    if margin>=0:
                        full.append(annotation)
                    elif min(x+800,x2)>max(x,x1) and min(y+800,y2)>max(y,y1):
                        partial.append(annotation)
                if stride==500:
                    grid.append(dict(image=r["id"],split=split,family=family,
                                   x=x,y=y,width=800,height=800,
                                   fully_contained_annotation_ids=" ".join(map(str,full)),
                                   intersecting_partial_annotation_ids=" ".join(map(str,partial))))
            for scope in ("all",split):
                totals[scope]+=1
                metrics[scope,"tiles"]+=len(origins)
                metrics[scope,"boxes"]+=len(maxima)
                metrics[scope,"contained"]+=sum(a>=0 for a in maxima.values())
                metrics[scope,"context16"]+=sum(a>=16 for a in maxima.values())
        if grid:
            write_csv("planned_native_tiles_stride500.csv",grid)
        for scope in ("all","development","holdout"):
            summaries.append(dict(stride=stride,scope=scope,images=totals[scope],
                  **{k:metrics[scope,k] for k in ("tiles","boxes","contained","context16")},
                  mean_tiles=metrics[scope,"tiles"]/totals[scope]))
    write_csv("tile_grid_comparison.csv",summaries)


if __name__=="__main__":
    main()
