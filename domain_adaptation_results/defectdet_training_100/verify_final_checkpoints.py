"""Verify the two selected final-epoch checkpoints without loading any image."""
import csv
import json
import os
from pathlib import Path

from preflight import EXPERIMENT,NAMES,OUT,sha,write_json

os.environ["YOLO_CONFIG_DIR"]=str(EXPERIMENT/"ultralytics_settings")
os.environ["YOLO_AUTOINSTALL"]="false"
import torch


def main():
    torch.set_num_threads(1)
    verified={}
    for tag in ("R1","R2"):
        path=EXPERIMENT/"runs"/tag/"weights/last.pt"
        completion=json.loads((OUT/f"{tag}_completion.json").read_bytes())
        digest=sha(path)
        assert digest==completion["last_sha256"]
        checkpoint=torch.load(path,map_location="cpu",weights_only=False)
        model=checkpoint["ema"]
        head=model.model[-1]
        assert checkpoint["epoch"]==99 and checkpoint["optimizer"]
        assert head.nc==5 and list(model.names.values())==NAMES
        assert all(branch[-1].out_channels==5 for branch in head.cv3)
        assert all(torch.isfinite(tensor).all() for tensor in model.state_dict().values())
        args=checkpoint["train_args"]
        assert (args["epochs"],args["imgsz"],args["batch"],args["seed"],args["amp"],args["workers"],args["val"])==(
               100,960,4,42,True,4,False)
        with Path(completion["results"]).open() as stream:
            rows=list(csv.DictReader(stream))
        assert [int(r["epoch"]) for r in rows]==list(range(1,101))
        verified[tag]=dict(epoch_index=checkpoint["epoch"],epochs_completed=len(rows),
            sha256=digest,head_class_count=head.nc,class_names=model.names,optimizer_state_preserved=True,
            ema_update_count=checkpoint["updates"],train_diagnostics_path=completion["results"])
    write_json(OUT/"final_checkpoint_verification.json",verified)
    print("Verified both epoch-100 EMA checkpoints, five-class heads, optimizer states and full metric logs.")


if __name__=="__main__":
    main()
