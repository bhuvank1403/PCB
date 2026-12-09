"""Check the actual proposed model construction without optimization or training."""
import hashlib
import os
from copy import deepcopy
from unittest.mock import patch

from prepare_defectdet import ROOT,OUT,DATA,NAMES,write_json
os.environ["YOLO_CONFIG_DIR"]=str(ROOT/"datasets_real_world/defectdet/.verification_yolo_settings")
os.environ["YOLO_AUTOINSTALL"]="false"

import torch
from ultralytics import YOLO, __version__
from ultralytics.cfg import get_cfg
from ultralytics.models.yolo.detect import DetectionTrainer
import yaml

from ultralytics.nn.tasks import DetectionModel


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    dataset=yaml.safe_load((DATA/"development.yaml").read_text())
    assert list(dataset["names"].values())==NAMES
    configurations=[yaml.safe_load((OUT/name).read_text(encoding="utf-8-sig"))
                    for name in ("R1_coco_yolo11n.yaml","R2_deep_pcb_m2.yaml")]
    comparable=lambda cfg:{k:v for k,v in cfg.items() if k not in ("model","name")}
    assert comparable(configurations[0])==comparable(configurations[1])
    hashes={}
    outputs={}
    matched_heads=[]
    topology=None
    for proposal,expect_nc in zip(configurations,(80,6)):
        args=get_cfg(overrides=proposal)
        path=ROOT/args.model
        hashes[path]=sha(path)
        src=YOLO(str(path),task="detect").model.float()
        source_head=src.model[-1]
        assert source_head.nc==expect_nc
        assert len(src.names)==expect_nc
        target=DetectionTrainer.__new__(DetectionTrainer)
        target.data=dict(nc=5,channels=3,names=dataset["names"])
        target.args=args
        # Inspect the final target shapes after any stock branch rebuild and before transfer.
        initial={}
        load=DetectionModel.load

        def audited_load(model,weights):
            def before_state_copy(module,state_dict,*unused):
                initial.update({k:v.clone() for k,v in module.state_dict().items()})
            with model.register_load_state_dict_pre_hook(before_state_copy):
                return load(model,weights)

        torch.manual_seed(args.seed)
        with patch.object(DetectionModel,"load",audited_load):
            new=target.get_model(cfg=deepcopy(src.yaml),weights=src,verbose=False).eval()
        new.names=dict(dataset["names"])
        head=new.model[-1]
        assert head.nc==5
        head_prefix=f"model.{len(new.model)-1}."
        shapes={}
        source_state=src.state_dict()
        target_state=new.state_dict()
        current={k:tuple(v.shape) for k,v in target_state.items()}
        if topology is not None:
            assert topology==current
        topology=current
        same_shape=[k for k,v in target_state.items() if k in source_state and v.shape==source_state[k].shape]
        inherited=[k for k in same_shape if torch.equal(target_state[k],source_state[k])]
        skipped=sorted(set(target_state)-set(same_shape))
        fresh_classifier={}
        for level,branch in enumerate(head.cv3):
            assert branch[-1].out_channels==5
            shapes[str(level)]=list(branch[-1].weight.shape)
            for suffix in ("weight","bias"):
                key=head_prefix+f"cv3.{level}.2.{suffix}"
                assert key in skipped and torch.equal(target_state[key],initial[key])
                fresh_classifier[key]=target_state[key].clone()
        matched_heads.append(fresh_classifier)
        assert len(inherited)==len(same_shape)
        with torch.inference_mode():
            result=new(torch.zeros(1,3,640,640))
        tensor=result[0] if isinstance(result,tuple) else result
        assert tensor.shape==(1,9,8400) and torch.isfinite(tensor).all()
        outputs[args.name]=dict(source=str(path.relative_to(ROOT)),source_sha256=hashes[path],
            source_classes=source_head.nc,source_names=src.names,target_names=new.names,target_classes=head.nc,
            classifier_weights_shapes=shapes,forward_shape=list(tensor.shape),
            loaded_tensor_count=len(inherited),target_state_tensor_count=len(target_state),
            skipped_shape_mismatch=skipped,parameters=sum(v.numel() for v in new.parameters()))
        print(args.name,head.nc,"classes,",len(inherited),"tensors inherited,",tuple(tensor.shape),flush=True)
    for key in matched_heads[0]:
        assert torch.equal(matched_heads[0][key],matched_heads[1][key])
    assert all(sha(path)==value for path,value in hashes.items())
    write_json("head_initialization.json",dict(torch=torch.__version__,ultralytics=__version__,
        cuda_available=torch.cuda.is_available(),proposals=outputs,
        identical_fresh_classifier_tensors=True,identical_target_topology=True))


if __name__=="__main__":
    main()
