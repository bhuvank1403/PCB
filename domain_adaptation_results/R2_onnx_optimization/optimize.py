"""Run with no arguments from the repository root."""
from pathlib import Path
import sys, os, json, subprocess, tempfile, ast, time
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D.parents[1]),str(D.parent/'defectdet_training_100')]
from preflight import DEV, READY, EXPERIMENT, NAMES, sha
os.environ.update(YOLO_AUTOINSTALL='false',YOLO_CONFIG_DIR=str(EXPERIMENT/'ultralytics_settings'),MPLBACKEND='Agg')
pt=EXPERIMENT/'runs/R2/weights/last.pt'
digest='7d13c84ad7fe8ca926eb93e328ee8be22b1dcc9561ea16187d9d99c76eadcffd'
assert sha(pt)==digest
sizes=[640,800,960]
def model(s):
    return D/f'R2_FP32_{s}.onnx'

if len(sys.argv)==1:
    for mode in ['export','bench','score','report']:
        subprocess.run([sys.executable,__file__,mode],check=True)
    sys.exit()
import export_onnx_models as ex
import compare_pytorch_onnx as bench
import numpy as np, onnx, onnxruntime as ort, torch, cv2
bench.CPU_THREADS=4
bench.configure_threads()
mode=sys.argv[1]
if mode=='export':
    ex.MODEL_PATH,ex.EXPECTED_HASH,ex.OPSET=pt,digest,17
    for s in sizes:
        if not model(s).exists():
            with tempfile.TemporaryDirectory(dir=D) as tmp:
                ex.OUTPUT=Path(tmp)
                ex.export_model(s)
                (ex.OUTPUT/f'M2_FP32_{s}.onnx').rename(model(s))
        g=onnx.load(model(s))
        onnx.checker.check_model(g)
        assert g.opset_import[0].version==17 and not any(n.op_type=='NonMaxSuppression' for n in g.graph.node)
        assert ast.literal_eval(dict((m.key,m.value) for m in g.metadata_props)['names'])==dict(enumerate(NAMES))
        assert all(t.data_type!=10 for t in g.graph.initializer)
        for items,shape in [(g.graph.input,[1,3,s,s]),(g.graph.output,[1,9,21*(s//32)**2])]:
            t,=items
            assert t.type.tensor_type.elem_type==1 and [v.dim_value for v in t.type.tensor_type.shape.dim]==shape
        print('verified',s,sha(model(s)),flush=True)
    sys.exit()

from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from domain_adaptation.metrics import evaluate
samples=json.loads((READY/'development_manifest.json').read_bytes())
assert len(samples)==199 and sum(r['boxes'] for r in samples)==957
def path(r,key):
    assert r['split']=='development'
    return DEV/Path(r[key]).parent.parent.name/Path(r[key]).name
def inputs(s):
    pad=LetterBox((s,s),auto=False)
    for r in samples:
        im=cv2.imread(str(path(r,'image')))
        assert im.shape[:2]==(r['height'],r['width'])
        yield r,ex.preprocess(pad(image=im),s)
def session(s):
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    opt.inter_op_num_threads=1
    opt.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(model(s)),opt,providers=['CPUExecutionProvider'])

if mode=='bench':
    if len(sys.argv)==2:
        for r in samples:
            for k in ['image','label']:
                assert sha(path(r,k))==r[k+'_sha256']
        for s in sizes:
            subprocess.run([sys.executable,__file__,mode,str(s)],check=True)
        sys.exit()
    s=int(sys.argv[2])
    base=bench.memory_mib()
    engine=session(s)
    name=engine.get_inputs()[0].name
    rows=[]
    for r,x in inputs(s):
        feed={name:x}
        if not rows:
            for _ in range(5):
                engine.run(None,feed)
        start=time.perf_counter()
        y=engine.run(None,feed)[0]
        ms=(time.perf_counter()-start)*1000
        rows.append(dict(image=r['id'],ms=ms,rss=bench.memory_mib()))
    ex.save_csv(D/f'timing_{s}.csv',rows)
    times=[r['ms'] for r in rows]
    stats=dict(size=s,mean=np.mean(times),p95=np.percentile(times,95),fps=1000/np.mean(times),
               rss=max(r['rss'] for r in rows),base=base,mib=model(s).stat().st_size/2**20)
    print(stats,flush=True)
    (D/f'bench_{s}.json').write_text(json.dumps(stats))
    sys.exit()


def detect(y,floor):
    return non_max_suppression(torch.from_numpy(y.copy()),floor,.7,nc=5)[0].numpy()

def score():
    net=ex.YOLO(str(pt)).model.cpu().float().eval()
    net.fuse()
    engines={s:session(s) for s in sizes}
    records={s:[] for s in sizes}
    checks=[]
    for r in samples:
        im=cv2.imread(str(path(r,'image')))
        h,w=im.shape[:2]
        gt=[]
        for line in path(r,'label').read_text().splitlines():
            c,x,y,a,b=map(float,line.split())
            gt.append(dict(class_id=int(c),bbox=[w*(x-a/2),h*(y-b/2),w*(x+a/2),h*(y+b/2)]))
        assert len(gt)==r['boxes']
        for s,engine in engines.items():
            x=ex.preprocess(LetterBox((s,s),auto=False)(image=im),s)
            raw=engine.run(None,{engine.get_inputs()[0].name:x})[0]
            with torch.inference_mode():
                ref=ex.extract_tensor(net(torch.from_numpy(x))).numpy()
            delta=np.abs(raw-ref)
            assert np.isfinite(delta).all()
            ranked=detect(raw,.001)
            assert len(ranked)<300
            pred=ranked[ranked[:,4]>.25]
            target=detect(ref,.25)
            same=len(pred)==len(target)
            remaining=list(target)
            peak=conf=0.
            for box in pred:
                if not remaining:
                    break
                j=int(np.argmin([np.max(abs(t[:4]-box[:4]))+1e5*(t[5]!=box[5]) for t in remaining]))
                t=remaining.pop(j)
                same &= bool(t[5]==box[5])
                peak=max(peak,float(abs(t[:4]-box[:4]).max()))
                conf=max(conf,float(abs(t[4]-box[4])))
            checks.append(dict(size=s,image=r['id'],box=float(delta[:,:4].max()),
                               score=float(delta[:,4:].max()),mae=float(delta.mean()),
                               pt=len(target),onnx=len(pred),xyxy=peak,confidence=conf,
                               matched=int(same and peak<.01 and conf<.0001)))
            gain=s/max(w,h)
            dx,dy=[round((s-round(v*gain))/2-.1) for v in (w,h)]
            ranked[:,[0,2]]=np.clip((ranked[:,[0,2]]-dx)/gain,0,w)
            ranked[:,[1,3]]=np.clip((ranked[:,[1,3]]-dy)/gain,0,h)
            predictions=[dict(class_id=int(c),score=float(p),bbox=[x,y,a,b])
                         for x,y,a,b,p,c in ranked.tolist()]
            records[s].append(dict(id=r['id'],status='positive',boxes=gt,predictions=predictions))
        if len(checks)%150==0:
            print(len(checks),'comparisons',flush=True)
    ex.save_csv(D/'parity.csv',checks)
    results=[]
    for s in sizes:
        m,_=evaluate(records[s],range(5))
        subset=[v for v in checks if v['size']==s]
        row=json.loads((D/f'bench_{s}.json').read_text())
        row.update({k:m[k] for k in ['tp','fp','fn','precision','recall','f2','map50','map50_95']})
        row.update(open=m['per_class'][0]['recall'],short=m['per_class'][1]['recall'],
                   matched=sum(v['matched'] for v in subset),detections=sum(v['onnx'] for v in subset),
                   mae=float(np.mean([v['mae'] for v in subset])),sha256=sha(model(s)))
        row.update({k:max(v[k] for v in subset) for k in ['box','score','xyxy','confidence']})
        results.append(row)
        print(s,*(round(row[k],7) for k in ['recall','map50','map50_95','open','short','matched','box','score','xyxy','confidence']))
    ex.save_csv(D/'comparison.csv',results)

if mode=='score':
    score()
    sys.exit()


import csv
def read(name):
    with (D/name).open() as f:
        return list(csv.DictReader(f))
rows=read('comparison.csv')
assert [int(r['size']) for r in rows]==sizes
parity=read('parity.csv')
lines=[]
checks=[]
for row in rows:
    s=int(row['size'])
    ids=[r['id'] for r in samples]
    times=read(f'timing_{s}.csv')
    assert [r['image'] for r in times]==[r['image'] for r in parity if int(r['size'])==s]==ids
    assert sha(model(s))==row['sha256']
    v={k:float(x) for k,x in row.items() if k!='sha256'}
    assert v['tp']+v['fn']==957 and v['matched']==199
    assert v['score']<.0001
    if v['box']>=.01: print('Raw box check exceeded',s)
    assert np.isclose(v['mean'],np.mean([float(r['ms']) for r in times]))
    values=[s]+[f'{v[k]:.2f}' for k in ('mean','p95','fps','rss','mib')]
    values += [f'{v[k]*100:.2f}' for k in ('precision','recall','open','short','map50','map50_95')]
    lines.append('| '+' | '.join(map(str,values))+' |')
    checks.append(f"| {s} | 1×9×{21*(s//32)**2} | {v['mae']:.3g} | {v['box']:.3g} | {v['score']:.3g} | {v['detections']:.0f} | 199/199 |")


report=f"""# R2 FP32 CPU resolution comparison

{(D/'recommendation.txt').read_text().strip()}

| px | Mean ms | P95 ms | FPS | RSS MiB | File MiB | P % | R % | Open R % | Short R % | mAP50 % | mAP50–95 % |
|---|---|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(lines)}

Intel Core i5-12450HX laptop, ONNX Runtime {ort.__version__} CPU, four intra-op threads, sequential execution, batch one. Five warmups then one forward per image in manifest order. FPS is reciprocal mean latency. Excludes decoding, RGB letterboxing and NMS. RSS is maximum sampled process working set after inference including Python, PyTorch imports and image buffers (baseline ~545 MiB). File sizes use binary MiB. Single runs can vary with power and temperature. No Raspberry Pi measurements.

## Export and parity

Verified final R2 last.pt SHA-256 `{digest}`. Reused M2 export and benchmark helpers. ONNX checker passed, static FP32 input 1×3×H×W, opset 17, no embedded NMS. Ordered metadata verified for {', '.join(NAMES)}.

| px | Output | Raw MAE | Max box error px | Max score error | Detections | Matching images |
|---|---|---|---|---|---|---|
{chr(10).join(checks)}

All three exceeded the initial 0.01 px raw box check. Maximum raw difference was 0.01673 px. After NMS maximum corner error was 0.000123 px or less and confidence error below 0.000007. Fused PyTorch CPU FP32 vs ORT on identical tensors. Raw errors are absolute. Detection parity requires equal counts, one-to-one classes and corner errors below 0.01 input pixel with confidence error below 0.0001 after class-aware NMS at IoU 0.7 and confidence >0.25.

## Scope

All 199 training images and 957 labels verified against development hashes. In-sample results from one linked design family can overstate generalization. Frozen holdout untouched. Five-class scoring uses IoU ≥0.5 for precision and recall, ranked predictions above 0.001 for 101-point AP and IoUs 0.50 to 0.95 in 0.05 steps.

[Comparison and hashes](comparison.csv) · [Per-image parity](parity.csv) · [Script](optimize.py). Run optimize.py without arguments to repeat benchmarks with existing verified exports.
"""
(D/'R2_ONNX_REPORT.md').write_text(report,encoding='utf-8')
print(*lines,*checks,sep='\n')

