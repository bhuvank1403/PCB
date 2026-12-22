"""Run from repository root. Use --report to replay the saved predictions."""
import csv, json, os, sys
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/'defectdet_training_100'), str(HERE.parents[1])]
from preflight import DATA, READY, OUT, EXPERIMENT, WEIGHTS, NAMES, sha, write_json
from domain_adaptation.metrics import evaluate

os.environ.update(YOLO_CONFIG_DIR=str(EXPERIMENT/'ultralytics_settings'), YOLO_AUTOINSTALL='false')
manifest = READY/'holdout_manifest.json'
assert sha(manifest) == (READY/'holdout_manifest.sha256').read_text().split()[0]
samples = json.loads(manifest.read_bytes())
paths = {'M2': WEIGHTS['R2']}
expected = {'M2': json.loads((READY/'head_initialization.json').read_bytes())['proposals']['R2_deep_pcb_m2_960']['source_sha256']}
for tag in ('R1','R2'):
    paths[tag] = EXPERIMENT/'runs'/tag/'weights/last.pt'
    expected[tag] = json.loads((OUT/f'{tag}_completion.json').read_bytes())['last_sha256']
assert {k:sha(v) for k,v in paths.items()} == expected
records, images = [], []
for s in samples:
    for key in ('image','label'):
        assert sha(DATA/s[key]) == s[key+'_sha256']
    im = cv2.imread(str(DATA/s['image']))
    h,w = im.shape[:2]
    assert (w,h) == (s['width'],s['height'])
    images.append(im)
    boxes = []
    for line in (DATA/s['label']).read_text().splitlines():
        c,x,y,a,b = map(float,line.split())
        boxes.append(dict(class_id=int(c),bbox=[w*(x-a/2),h*(y-b/2),w*(x+a/2),h*(y+b/2)]))
    assert len(boxes)==s['boxes']
    assert all(sum(b['class_id']==i for b in boxes)==s[name] for i,name in enumerate(NAMES))
    records.append(dict(id=s['id'],status='positive',boxes=boxes))
assert len(set(r['id'] for r in records))==len(records)==24 and sum(len(r['boxes']) for r in records)==114
print('Hashes verified')
seal = dict(manifest=sha(manifest), checkpoints=expected)
if '--report' not in sys.argv:
    import torch, ultralytics
    from ultralytics import YOLO
    for tag,path in paths.items():
        model = YOLO(str(path))
        print(tag,model.names)
        mapping = {0:0,1:1,3:2,4:3} if tag=='M2' else dict(enumerate(range(5)))
        if tag!='M2':
            assert list(model.names.values())==NAMES
        opts = dict(imgsz=960,batch=4,device=0,rect=False,half=False,conf=.001,iou=.7,
                    max_det=300,verbose=False,save=False)
        # Ultralytics converts OpenCV BGR arrays to RGB tensors.
        for _ in range(3):
            model.predict(images[:4],**opts)
        preds,times = [],[]
        for i in range(0,24,4):
            for result in model.predict(images[i:i+4],**opts):
                assert len(result.boxes)<300
                times.append(result.speed['inference'])
                preds.append([dict(class_id=mapping[int(c)],score=p,bbox=[x,y,a,b])
                              for x,y,a,b,p,c in result.boxes.data.cpu().tolist() if int(c) in mapping])
        write_json(HERE/f'{tag}.json',dict(seal=seal,options=opts,gpu=torch.cuda.get_device_name(0),
                   version=ultralytics.__version__,names=model.names,ms=times,predictions=preds))

rows,summary,examples = [],[],[]
for tag in paths:
    data = json.loads((HERE/f'{tag}.json').read_bytes())
    assert data['seal']==seal and len(data['ms'])==len(data['predictions'])==24
    for r,p in zip(records,data['predictions']):
        r['predictions']=p
    for n in ([4] if tag=='M2' else [4,5]):
        m,errors = evaluate(records,range(n))
        mean,p95=np.mean(data['ms']),np.percentile(data['ms'],95)
        for label,v in [('all',m)]+[(NAMES[i],v) for i,v in m['per_class'].items()]:
            row=dict(model=tag,classes=n,label=label,support=v['tp']+v['fn'])
            row.update({k:v[k] for k in ('tp','fp','fn','precision','recall','f1','f2')})
            row.update(ap50=v.get('ap50',m['map50']),ap50_95=v.get('ap50_95',m['map50_95']),
                       mean_ms=mean,p95_ms=p95)
            rows.append(row)
        line=[tag,str(n),f"{m['tp']}/{m['fp']}/{m['fn']}"]+[f'{100*x:.2f}' for x in
              [m[k] for k in ('precision','recall','f1','f2','map50','map50_95')]+
              [m['per_class'][i]['recall'] for i in (0,1)]]+[f'{mean:.2f}/{p95:.2f}']
        summary.append('| '+' | '.join(line)+' |')
        print(summary[-1])
    write_json(HERE/f'{tag}_errors.json',errors)
    for kind in ('TP','FN','FP'):
        choices=[]
        for im,r in zip(images,records):
            for b in r['boxes']+r['predictions']:
                if b.get('score',1)<=.25:
                    continue
                state = next((e['kind'].upper() for e in errors if e['image_id']==r['id']
                              and e['bbox']==b['bbox'] and ('score' in e)==('score' in b)), 'TP')
                if state==kind and (state!='TP' or 'score' in b):
                    choices.append((im,r,b))
        if not choices:
            continue
        im,r,b=min(choices,key=lambda t:t[2]['class_id']>1)
        x,y,a,d=b['bbox']
        left,top=max(0,int((x+a)/2)-180),max(0,int((y+d)/2)-180)
        crop=im[top:top+360,left:left+360].copy()
        for obj in r['boxes']+r['predictions']:
            if obj.get('score',1)>.25:
                x,y,a,d=np.rint(obj['bbox']).astype(int)
                cv2.rectangle(crop,(x-left,y-top),(a-left,d-top),
                              (0,180,255) if 'score' in obj else (255,255,0),2)
        name=f'{tag}_{kind}.png'
        assert cv2.imwrite(str(HERE/name),crop)
        assert cv2.imread(str(HERE/name)).shape==crop.shape
        examples.append(f"[{tag} {kind} {NAMES[b['class_id']]} ({r['id']})]({name})")
with (HERE/'metrics.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(data['gpu'],len(set(s['family'] for s in samples)))


report = HERE/'R1_R2_HOLDOUT_REPORT.md'
details=[]
for row in rows:
    if row['label']=='all' or (row['model']!='M2' and row['classes']==4):
        continue
    details.append('| {model} | {label} | {tp}/{fp}/{fn} | '.format(**row)+
                   ' | '.join(f'{row[k]*100:.2f}' for k in
                              ('precision','recall','f1','f2','ap50','ap50_95'))+' |')
assert len(details)==14 and len(summary)==5
report.write_text(f"""# DefectDet frozen holdout

**Provisional choice — R2.** R2 missed one open and five shorts versus two and seven for R1. R1 localized better by five-class mAP50–95 (+3.98 points), including higher open and short AP50–95. Give the three fewer critical misses priority pending independent validation.

24 RGB images. Four shared classes cover 94 annotations. Adding missing pad gives 114. Scores in percent, latency in ms/image.

| Model | Classes | TP/FP/FN | P | R | F1 | F2 | mAP50 | mAP50–95 | Open R | Short R | Mean/P95 |
|---|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(summary)}

## Per class

| Model | Class | TP/FP/FN | P | R | F1 | F2 | AP50 | AP50–95 |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(details)}

## Protocol and limits

SHA-256 matched the sealed manifest, 24 images, 24 labels, M2 best.pt and both epoch-100 last.pt files. Model JSON files contain hashes, predictions and timings. [CSV](metrics.csv) · [Evaluator](evaluate_holdout.py)

Ultralytics {data['version']}, GPU 0 ({data['gpu']}), FP32, 960 square, batch 4, class-aware NMS IoU 0.7. Mean and P95 use six warmed batch forward times divided by four after three warmups, excluding preprocessing and NMS. P95 is approximate at this sample size.

Micro counts use confidence >0.25 and greedy one-to-one same-class matching at IoU ≥0.50. AP uses ranked detections above 0.001, 101 recall levels and class means, with IoU steps of 0.05 through 0.95. Shared scoring excludes missing pad, mousebite and pin-hole without ignore regions.

Previously explored holdout with only two design families and no verified defect-free boards. Clean-board false alarm rates and generalization to new designs remain unknown.

## Example crops

Cyan shows labels and orange shows predictions above 0.25. M2 had no true positives.

{' · '.join(examples)}
""",encoding='utf-8')
assert len(list(csv.DictReader((HERE/'metrics.csv').open())))==27
assert all(line in report.read_text(encoding='utf-8') for line in summary)
