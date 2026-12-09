"""Run one of the two frozen DefectDet training recipes, or resume its last checkpoint."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

from preflight import OUT,ROOT,DEV,EXPERIMENT,NAMES,WEIGHTS,sha,write_json
os.environ["YOLO_CONFIG_DIR"]=str(EXPERIMENT/"ultralytics_settings")
os.environ["YOLO_AUTOINSTALL"]="false"
os.environ["PYTHONUNBUFFERED"]="1"
os.environ["MPLBACKEND"]="Agg"

import torch
import yaml
from ultralytics import __version__
from ultralytics.models.yolo.detect import DetectionTrainer


def frozen_paths():
    meta=json.loads((OUT/"preflight.json").read_bytes())
    data=DEV/"data.yaml"
    listing=DEV/"development.txt"
    assert sha(data)==meta["dataset_yaml_sha256"] and sha(listing)==meta["development_list_sha256"]
    cfg=yaml.safe_load(data.read_text(encoding="utf-8"))
    assert Path(cfg["path"]).resolve()==DEV.resolve()
    assert cfg["train"]==cfg["val"]==listing.name and "test" not in cfg
    assert list(cfg["names"].values())==NAMES
    images={str((DEV/line).resolve()) for line in listing.read_text().splitlines()}
    assert len(images)==199 and images=={str(p.resolve()) for p in (DEV/"images").glob("*.png")}
    assert all(Path(p).parent==(DEV/"images").resolve() for p in images)
    return data,listing,images,meta


class FixedEpochTrainer(DetectionTrainer):
    """Avoid stock final validation of best.pt and keep resumable last.pt intact."""

    def get_dataset(self):
        data,listing,_,_=frozen_paths()
        assert Path(self.args.data).resolve()==data.resolve()
        result=super().get_dataset()
        assert Path(result["train"]).resolve()==Path(result["val"]).resolve()==listing.resolve()
        assert result["nc"]==5 and list(result["names"].values())==NAMES
        return result

    def final_eval(self):
        # The training loop already records the last epoch's development-only
        # diagnostic metrics. Never reopen best.pt or strip the resume state.
        return None


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("run",choices=("R1","R2"))
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    tag=args.run
    data,_,expected,meta=frozen_paths()
    cfg=yaml.safe_load((OUT/f"{tag}_100.yaml").read_text())
    assert Path(cfg["data"]).resolve()==data.resolve()
    assert (cfg["epochs"],cfg["imgsz"],cfg["batch"],cfg["seed"],cfg["amp"],cfg["workers"],cfg["device"],
            cfg["val"],cfg["patience"])==(100,960,4,42,True,4,0,False,0)
    assert sha(WEIGHTS[tag])==meta["checkpoint_sha256"][tag]
    run=EXPERIMENT/"runs"/tag
    if args.resume:
        last=run/"weights/last.pt"
        assert last.is_file()
        cfg.update(model=last.as_posix(),resume=last.as_posix(),exist_ok=True,save_dir=run.as_posix())
    else:
        assert not run.exists()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    trainer=FixedEpochTrainer(overrides=cfg)
    stamp=time.strftime("%Y%m%d_%H%M%S")
    stats=OUT/f"{tag}_gpu_epochs_{stamp}.csv"
    started=time.perf_counter()
    status="interrupted_or_failed"
    info=dict(run=tag,started_at=time.strftime("%Y-%m-%d %H:%M:%S %z"),torch=torch.__version__,
              ultralytics=__version__,gpu=torch.cuda.get_device_name(0),resumed=args.resume,
              results_directory=str(run),memory_file=stats.name)
    write_json(OUT/f"{tag}_attempt_{stamp}.json",info)

    def verify_active(t):
        assert t.args.epochs==100 and t.args.val is False and t.stopper.patience==float("inf")
        assert t.batch_size==4 and t.train_loader.batch_size==4
        assert t.args.workers==4 and t.train_loader.num_workers==4
        assert t.device.type=="cuda" and t.device.index==0 and bool(t.amp)
        assert t.model.model[-1].nc==5 and list(t.model.names.values())==NAMES
        assert all(branch[-1].out_channels==5 for branch in t.model.model[-1].cv3)
        for loader in (t.train_loader,t.test_loader):
            assert {str(Path(p).resolve()) for p in loader.dataset.im_files}==expected
        write_json(OUT/f"{tag}_active_verification.json",dict(epochs=t.epochs,amp=bool(t.amp),
            batch=t.train_loader.batch_size,workers=t.train_loader.num_workers,
            device=str(t.device),classes=t.model.names,classifier_shapes=[list(b[-1].weight.shape)
            for b in t.model.model[-1].cv3],parameters=sum(p.numel() for p in t.model.parameters()),
            train_images=len(t.train_loader.dataset),diagnostic_images=len(t.test_loader.dataset),
            checked_no_holdout_in_both_loaders=True))
        torch.cuda.reset_peak_memory_stats(t.device)

    def assert_batch(t):
        if t.batch_size!=4 or t.train_loader.batch_size!=4:
            raise RuntimeError("Ultralytics changed the requested batch size")

    def memory(t):
        assert_batch(t)
        free,total=torch.cuda.mem_get_info(t.device)
        row=dict(epoch=t.epoch+1,elapsed_s=round(time.perf_counter()-started,3),
                 epoch_s=round(t.epoch_time,3),
                 max_allocated_mib=round(torch.cuda.max_memory_allocated(t.device)/2**20,2),
                 max_reserved_mib=round(torch.cuda.max_memory_reserved(t.device)/2**20,2),
                 cuda_used_at_epoch_end_mib=round((total-free)/2**20,2))
        with stats.open("a",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,row)
            if stream.tell()==0:
                writer.writeheader()
            writer.writerow(row)
        print(f"{tag} ended epoch {row['epoch']}/100 | {row['elapsed_s']:.1f}s | "
              f"peak reserved {row['max_reserved_mib']:.0f} MiB",flush=True)

    trainer.add_callback("on_train_start",verify_active)
    trainer.add_callback("on_train_epoch_end",assert_batch)
    trainer.add_callback("on_fit_epoch_end",memory)
    try:
        trainer.train()
        assert trainer.epoch==99 and (run/"weights/last.pt").exists()
        assert sha(WEIGHTS[tag])==meta["checkpoint_sha256"][tag]
        status="completed"
        write_json(OUT/f"{tag}_completion.json",dict(epochs=100,seconds=time.perf_counter()-started,
            last_checkpoint=str(run/"weights/last.pt"),last_sha256=sha(run/"weights/last.pt"),
            results=str(run/"results.csv"),final_development_diagnostics=trainer.metrics))
    finally:
        info.update(status=status,duration_s=time.perf_counter()-started)
        write_json(OUT/f"{tag}_attempt_{stamp}.json",info)


if __name__=="__main__":
    main()
