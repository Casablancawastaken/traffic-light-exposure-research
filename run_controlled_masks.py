import argparse
import copy
import json
import time
from pathlib import Path

import cv2
import numpy as np
import run_controlled_tuning as tuning
import diagnose_controlled_pipeline as diagnostic

ROOT = Path(__file__).resolve().parent
CORE = tuning.core


def illumination(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(np.percentile(gray, 60))


def rank_match(manifest, source_root):
    revised = copy.deepcopy(manifest)
    scores = {}
    for row in manifest['scenes']:
        for source in row['sources'].values():
            name = source['image']
            if name not in scores:
                scores[name] = illumination(tuning.read_source(source, source_root))
    bg_order = sorted(revised['scenes'], key=lambda row: (scores[row['sources']['background']['image']], row['id']))
    for klass in ('person', 'car'):
        donors = sorted((row['sources'][klass] for row in manifest['scenes']), key=lambda s: (scores[s['image']], s['image']))
        for row, source in zip(bg_order, donors):
            row['sources'][klass] = copy.deepcopy(source)
    for row in revised['scenes']:
        row['illumination_scores'] = {k: scores[v['image']] for k, v in row['sources'].items()}
    revised['scope'] = 'TUNING_ONLY; same 45 backgrounds and same donor pools; donors reassigned by rank of image luminance before inference; no detector-based selection'
    revised['composition_version'] = 'grabcut_rank_luminance_v1'
    return revised


def mask_crop(image, box):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    h, w = image.shape[:2]
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f'Invalid source box {box}')
    bw, bh = x2-x1, y2-y1
    px, py = max(6, round(bw*0.25)), max(6, round(bh*0.25))
    l, t, r, b = max(0,x1-px), max(0,y1-py), min(w,x2+px), min(h,y2+py)
    roi = image[t:b, l:r].copy()
    rect = (x1-l,y1-t,bw,bh)
    mask = np.zeros(roi.shape[:2], np.uint8)
    status = 'MASK_ESTIMATED_REVIEW_REQUIRED'
    try:
        cv2.grabCut(roi, mask, rect, np.zeros((1,65),np.float64), np.zeros((1,65),np.float64), 5, cv2.GC_INIT_WITH_RECT)
        fg = np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.float32)
        a = fg[y1-t:y2-t, x1-l:x2-l].copy()
        fraction = float(a.mean())
    except cv2.error:
        a = np.zeros((bh,bw), np.float32)
        fraction = 0.0
        status = 'GRABCUT_ERROR'
    if fraction < 0.10:
        status = 'FALLBACK_RECTANGLE_LOW_FOREGROUND'
        a = np.ones((bh,bw),np.float32)
        edge = min(3,bw//5,bh//5)
        for j in range(edge):
            a[j,:] *= (j+1)/(edge+1)
            a[-1-j,:] *= (j+1)/(edge+1)
            a[:,j] *= (j+1)/(edge+1)
            a[:,-1-j] *= (j+1)/(edge+1)
    elif fraction > 0.95:
        status = 'NEAR_FULL_RECTANGLE_REVIEW_REQUIRED'
    else:
        a = cv2.GaussianBlur(a,(3,3),0.55)
    return image[y1:y2,x1:x2].copy(), a.astype(np.float32), {'foreground_fraction_before_fallback':fraction,'mask_status':status}


def make_scene(row, root, cfg):
    bg = tuning.read_source(row['sources']['background'],root)
    base = CORE.linearize(cv2.resize(bg,(640,640),interpolation=cv2.INTER_AREA))
    layers, audit, mask_examples = [], {}, {}
    for klass, center in [('person',(140,455)),('car',(452,445)),('traffic light',(500,155))]:
        size = row['groups'][klass]
        j = tuning.SIZES.index(size)
        area = cfg['target_areas_px2'][j]
        if klass == 'traffic light':
            rgb, alpha, box, emission = tuning.light_patch(area,row['color'],center)
        else:
            source = row['sources'][klass]
            im = tuning.read_source(source,root)
            crop, mask, info = mask_crop(im,source['box'])
            rgb, _, box, emission = tuning.patch_object(im,source['box'],area,center)
            ww, hh = rgb.shape[1],rgb.shape[0]
            interpolation = cv2.INTER_AREA if ww < mask.shape[1] or hh < mask.shape[0] else cv2.INTER_LINEAR
            alpha = np.clip(cv2.resize(mask,(ww,hh),interpolation=interpolation),0,1).astype(np.float32)
            # Resize premultiplied color to avoid leaking the source background across the mask edge.
            premul = CORE.linearize(crop)*mask[...,None]
            premul = cv2.resize(premul,(ww,hh),interpolation=interpolation)
            rgb = np.divide(premul,alpha[...,None],out=np.zeros_like(premul),where=alpha[...,None]>1e-6)
            rgb = np.clip(rgb,0,1)
            info.update(source=source['image'],source_box=source['box'],target_box=box,alpha_fraction=float(alpha.mean()),source_illumination=row['illumination_scores'][klass],background_illumination=row['illumination_scores']['background'])
            audit[klass] = info
            mask_examples[klass] = (crop,mask)
        if tuning.size_group(box) != size:
            raise ValueError(f'Size group changed: {row["id"]} {klass}')
        layers.append({'class':klass,'size':size,'box':box,'color':row['color'] if klass=='traffic light' else None,'depth':cfg['depth_m'][j],'rgb':rgb,'alpha':alpha,'emission':emission})
    for i, a in enumerate(layers):
        for b in layers[i+1:]:
            if tuning.overlap(a['box'],b['box'])>0:
                raise ValueError(f'Overlapping GT: {row["id"]}')
    return (base,layers), audit, mask_examples


def donor_check(model, image, source, klass):
    kw = dict(imgsz=1280,conf=0.05,iou=0.70,classes=list(CORE.CLASS_IDS),verbose=False,device='cpu')
    pred = CORE.predictions_from_ultralytics(model.predict(image,**kw)[0],model)
    overlaps = [p for p in pred if CORE.match_iou(p['box'],source['box'])>=0.5]
    same = [p for p in overlaps if p['class']==klass]
    return {'source':source['image'],'gt_box':source['box'],'class':klass,'matched':bool(same),'wrong_class_only':bool(overlaps and not same),'best_matching_score':max((p['score'] for p in same),default=None),'predictions':pred}


def preview(crop,mask):
    canvas = np.zeros((160,160,3),np.uint8)+110
    comp = np.rint(crop.astype(np.float32)*mask[...,None]+110*(1-mask[...,None])).astype(np.uint8)
    s = min(150/crop.shape[1],150/crop.shape[0])
    w,h = max(1,round(crop.shape[1]*s)),max(1,round(crop.shape[0]*s))
    a = cv2.resize(comp,(w,h),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)
    canvas[(160-h)//2:(160-h)//2+h,(160-w)//2:(160-w)//2+w] = a
    return canvas


def save_sheet(items, path):
    sheet = np.full((len(items)*184, 704,3),245,np.uint8)
    for i,(name,image,examples) in enumerate(items):
        y = 184*i
        cv2.putText(sheet,name,(8,y+18),cv2.FONT_HERSHEY_SIMPLEX,0.5,(20,20,20),1,cv2.LINE_AA)
        sheet[y+24:y+184,8:168] = cv2.resize(image,(160,160),interpolation=cv2.INTER_AREA)
        for j,k in enumerate(('person','car')):
            crop,mask=examples[k]
            x=176+j*264
            sheet[y+24:y+184,x:x+160]=preview(crop,mask)
    cv2.imwrite(str(path),sheet)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-root',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--baseline',type=Path,default=ROOT/'outputs_controlled_tuning')
    p.add_argument('--output',type=Path,default=ROOT/'outputs_controlled_masks')
    args=p.parse_args()
    cv2.setRNGSeed(20261207)
    cfg=json.loads(tuning.CFG.read_text(encoding='utf-8'))
    base_manifest=args.baseline/'source_manifest.json'
    manifest=json.loads(base_manifest.read_text(encoding='utf-8'))
    base_report=json.loads((args.baseline/'clean_report.json').read_text(encoding='utf-8'))
    for file,key in ((base_manifest,'source_manifest_sha256'),(args.weights,'weights_sha256'),(tuning.CFG,'design_sha256')):
        if CORE.checksum(file)!=base_report[key]:
            raise ValueError(f'Baseline checksum mismatch: {file}')
    if len(manifest['scenes'])!=45:
        raise ValueError('Expected 45 original tuning scenes')
    out=args.output
    if (out/'report.json').exists():
        raise FileExistsError('Existing completed experiment; choose another --output')
    out.mkdir(parents=True,exist_ok=True)
    examples=out/'examples';examples.mkdir(exist_ok=True)
    manifest=rank_match(manifest,args.source_root)
    tuning.dump(out/'source_manifest.json',manifest)
    from ultralytics import YOLO
    model=YOLO(str(args.weights))
    acc={(i,s,t):tuning.empty_counts() for i in diagnostic.RESOLUTIONS for s in diagnostic.SOURCES for t in diagnostic.THRESHOLDS}
    records=[];donors=[];sheet=[];start=time.perf_counter()
    for ix,row in enumerate(manifest['scenes'],1):
        scene,masks,mask_examples=make_scene(row,args.source_root,cfg)
        image,gt,_=tuning.render(scene,affected=False)
        cv2.imwrite(str(examples/f'{row["id"]}_clean.png'),image)
        sheet.append((row['id'],image,mask_examples))
        if len(sheet)==5 or ix==45:
            save_sheet(sheet,examples/f'mask_review_{ix:03d}.jpg');sheet=[]
        entry={'id':row['id'],'gt':gt,'mask_audit':masks,'predictions':{}}
        for klass in ('person','car'):
            src=row['sources'][klass]
            donors.append({'id':row['id'],**donor_check(model,tuning.read_source(src,args.source_root),src,klass)})
        for imgsz in diagnostic.RESOLUTIONS:
            sources=diagnostic.predict(model,image,imgsz)
            entry['predictions'][str(imgsz)]=sources
            for source,pred in sources.items():
                for conf in diagnostic.THRESHOLDS:
                    limited=[x for c in tuning.CLASSES for x in diagnostic.class_predictions(pred,c,conf)]
                    counts,_=tuning.evaluate(image,gt,limited)
                    tuning.add(acc[imgsz,source,conf],counts)
        records.append(entry)
        print(f'{ix}/45 {row["id"]} | masks: '+', '.join(k+':'+v['mask_status'] for k,v in masks.items()),flush=True)
    rows,choices=diagnostic.summarize(acc,cfg)
    tuning.csv_write(out/'metrics.csv',rows)
    tuning.dump(out/'predictions.json',records)
    tuning.dump(out/'native_donor_diagnostic.json',donors)
    mask_summary={k:{'fallback':sum(r['mask_audit'][k]['mask_status'].startswith('FALLBACK') for r in records),'near_full':sum(r['mask_audit'][k]['mask_status'].startswith('NEAR_FULL') for r in records),'native_detected':sum(d['matched'] for d in donors if d['class']==k),'native_total':45} for k in ('person','car')}
    # Audit the classwise selected configurations on all scenes with both capped and uncapped output.
    raw_total=tuning.empty_counts(); cap_total=tuning.empty_counts(); selected_records=[]
    for row in records:
        image=cv2.imread(str(examples/f'{row["id"]}_clean.png'))
        raw=[];limited=[]
        for klass,x in choices.items():
            b=x['best_diagnostic']
            pred=row['predictions'][str(b['imgsz'])][b['source']]
            raw.extend(p for p in pred if p['class']==klass and p['score']>=b['conf'])
            limited.extend(diagnostic.class_predictions(pred,klass,b['conf']))
        cr,mr=tuning.evaluate(image,row['gt'],raw);cl,ml=tuning.evaluate(image,row['gt'],limited)
        assert all(tuning.totals(cl)[c]['tp']+tuning.totals(cl)[c]['fp']<=3 for c in tuning.CLASSES)
        tuning.add(raw_total,cr);tuning.add(cap_total,cl)
        selected_records.append({'id':row['id'],'raw_counts':cr,'limited_counts':cl,'raw_predictions':raw,'limited_predictions':limited,'raw_matches':mr,'limited_matches':ml})
    tuning.csv_write(out/'selected_counts.csv',tuning.table(raw_total,'uncapped')+tuning.table(cap_total,'top3_per_class'))
    tuning.dump(out/'selected_predictions.json',selected_records)
    point_pass=all(x['passing_candidates']>0 for x in choices.values())
    report={'scope':'TUNING_ONLY; same original source pools, no independent test; point minima only; masks require visual review','status':'POINT_MINIMA_PASS_REVIEW_REQUIRED' if point_pass else 'CLEAN_CONTROL_NOT_PASSED','scenes':len(records),'elapsed_seconds':time.perf_counter()-start,'weights_sha256':CORE.checksum(args.weights),'baseline_manifest_sha256':CORE.checksum(base_manifest),'source_manifest_sha256':CORE.checksum(out/'source_manifest.json'),'design_sha256':CORE.checksum(tuning.CFG),'mask_summary':mask_summary,'top_k_per_class':3,'iou_match':0.5,'classes':choices,'main_experiment_ready':False}
    tuning.dump(out/'report.json',report)
    print(json.dumps({**{k:v for k,v in report.items() if k!='classes'},'classes':{c:{k:v for k,v in d.items() if k!='all_candidates'} for c,d in choices.items()}},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
