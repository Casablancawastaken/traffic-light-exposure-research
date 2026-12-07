import argparse
import csv
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import run_effects_pilot as core

ROOT = Path(__file__).resolve().parent
CFG = ROOT / 'docs/vision_exposure/protocol/controlled_design.json'
CLASSES = ('person', 'car', 'traffic light')
SIZES = ('small', 'medium', 'large')
COLORS = ('red', 'yellow', 'green')
REPO = 'dronefreak/BDD100K'


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def csv_write(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def size_group(box):
    area = max(0, box[2]-box[0])*max(0, box[3]-box[1])
    return 'small' if area < 32**2 else 'medium' if area < 96**2 else 'large'


def video_id(name):
    return Path(name).stem.split('-')[0]


def overlap(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0]))*max(0, min(a[3], b[3])-max(a[1], b[1]))


def raw_objects(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    frames = data.get('frames')
    if not isinstance(frames, list) or not frames or not isinstance(frames[0].get('objects'), list):
        raise ValueError(f'Unsupported label schema: {path}')
    result = []
    for obj in frames[0]['objects']:
        box = obj.get('box2d')
        if not isinstance(box, dict):
            continue
        coords = [float(box[k]) for k in ('x1','y1','x2','y2')]
        if coords[2] > coords[0] and coords[3] > coords[1]:
            result.append({'class': obj.get('category'), 'box': coords, 'attributes': obj.get('attributes', {})})
    return result


def donor(objects, klass):
    options = []
    for obj in objects:
        if obj['class'] != klass:
            continue
        a = obj['attributes']; b = obj['box']; w,h = b[2]-b[0],b[3]-b[1]
        if a.get('occluded') is True or a.get('truncated') is True or min(w,h)<18 or w*h<700:
            continue
        if not (0.18 <= w/h <= 0.95 if klass=='person' else 0.7 <= w/h <= 3.5):
            continue
        if any(other is not obj and other['class'] in CLASSES and overlap(b,other['box'])>0 for other in objects):
            continue
        options.append(obj)
    return max(options, key=lambda x:(x['box'][2]-x['box'][0])*(x['box'][3]-x['box'][1]), default=None)


def choose_sources(args, cfg, out):
    from huggingface_hub import HfApi, hf_hub_download
    from concurrent.futures import ThreadPoolExecutor
    manifest = out / 'source_manifest.json'
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding='utf-8'))
        if len(data['scenes']) != args.count:
            raise ValueError('Existing manifest has a different count; use a different --output')
        return data
    source_dir = args.source_root.resolve()
    checkpoint = out / 'source_search_checkpoint.json'
    incomplete = out / 'source_search_incomplete.json'
    prior = json.loads(checkpoint.read_text(encoding='utf-8')) if checkpoint.exists() else None
    failed = json.loads(incomplete.read_text(encoding='utf-8')) if incomplete.exists() else {}
    api = HfApi()
    rev = args.revision or (prior or {}).get('revision') or failed.get('revision') or api.repo_info(repo_id=REPO,repo_type='dataset').sha
    base = 'data/labels/100k/train'
    used = set()
    old = ROOT/'docs/vision_exposure/pilot/reports/source_manifest.json'
    if old.exists():
        used.update(video_id(r['image']) for r in json.loads(old.read_text()))
    previous_video_ids = sorted(used)
    identity = {'revision':rev,'source_root':str(source_dir),'count':args.count,'config':cfg,'excluded_pilot_video_ids':previous_video_ids}
    pools = {k: [] for k in ('background','person','car')}
    seen = set()
    errors = []
    if prior is not None:
        if prior.get('identity') != identity:
            raise ValueError('Checkpoint differs in source root, revision or design; use a different --output')
        pools = prior['pools']; seen = set(prior['seen']); errors = prior.get('errors',[])
        for rows in pools.values():
            for row in rows:
                if row['video_id'] in used:
                    raise ValueError('Duplicate source in checkpoint')
                for key in ('image','label'):
                    f=source_dir/row[key]
                    if not f.is_file() or core.checksum(f)!=row[key+'_sha256']:
                        raise ValueError(f'Checkpoint source missing or changed: {f}')
                used.add(row['video_id'])
    def save_checkpoint():
        temp=checkpoint.with_suffix('.tmp')
        dump(temp,{'revision':rev,'identity':identity,'pools':pools,'seen':sorted(seen),'errors':errors})
        temp.replace(checkpoint)
    def image_path(path):
        return path.replace('data/labels/100k/','data/images_100k/100k/').removesuffix('.json')+'.jpg'
    def pinned_local(path):
        f=source_dir/path
        metadata=source_dir/'.cache/huggingface/download'/(path+'.metadata')
        if f.is_file() and metadata.is_file():
            try:
                lines=metadata.read_text(encoding='utf-8').splitlines()
                if lines[0].strip()==rev and f.stat().st_mtime-1<=float(lines[2]):
                    return f
            except (OSError,IndexError,UnicodeError,ValueError):
                pass
        return None
    def get_file(path):
        return pinned_local(path) or Path(hf_hub_download(repo_id=REPO,repo_type='dataset',revision=rev,filename=path,local_dir=source_dir))
    def fetch_label(p):
        try:
            label=get_file(p)
            return p,label,raw_objects(label),None
        except Exception as exc:
            return p,None,None,str(exc)
    def complete():
        return all(len(v)>=args.count for v in pools.values())
    def scan(paths):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0,len(paths),32):
                batch=paths[start:start+32]
                for path,label,objects,error in pool.map(fetch_label,batch):
                    if error:
                        errors.append({'path':path,'error':error}); continue
                    vid=video_id(path)
                    if vid in used:
                        seen.add(path); continue
                    options=[]
                    if not any(o['class'] in CLASSES for o in objects):
                        options.append(('background',None))
                    for klass in ('person','car'):
                        if len(pools[klass])<args.count:
                            d=donor(objects,klass)
                            if d is not None:
                                options.append((klass,d['box']))
                    options=[(k,b) for k,b in options if len(pools[k])<args.count]
                    if not options:
                        seen.add(path); continue
                    k,b=min(options,key=lambda x:len(pools[x[0]]))
                    ip=image_path(path)
                    try:
                        image=get_file(ip); im=cv2.imread(str(image))
                        if im is None:
                            raise ValueError('Unreadable image')
                        if b is not None and (b[0]<0 or b[1]<0 or b[2]>im.shape[1] or b[3]>im.shape[0]):
                            raise ValueError('Donor outside image')
                    except Exception as exc:
                        errors.append({'path':ip,'error':str(exc)}); continue
                    pools[k].append({'image':ip,'label':path,'box':b,'image_sha256':core.checksum(image),'label_sha256':core.checksum(label),'video_id':vid})
                    used.add(vid); seen.add(path)
                save_checkpoint()
                print('Source pools:',{k:len(v) for k,v in pools.items()},flush=True)
                if complete():
                    break
    local_paths=sorted(p.relative_to(source_dir).as_posix() for p in (source_dir/base).rglob('*.json'))
    local_paths=[p for p in local_paths if p not in seen and video_id(p) not in used]
    local_paths.sort(key=lambda p:not (source_dir/image_path(p)).is_file())
    print(f'Pinned revision: {rev}; local label candidates: {len(local_paths)}',flush=True)
    if not complete():
        scan(local_paths)
    if not complete():
        shard_paths=sorted(e.path for e in api.list_repo_tree(repo_id=REPO,repo_type='dataset',revision=rev,path_in_repo=base) if Path(e.path).name.startswith('shard_'))
        if not shard_paths:
            raise RuntimeError('No BDD label shards found')
        rng=random.Random(cfg['seed']); rng.shuffle(shard_paths)
        files=[]
        for shard in shard_paths[:args.shards]:
            f=sorted(e.path for e in api.list_repo_tree(repo_id=REPO,repo_type='dataset',revision=rev,path_in_repo=shard) if e.path.endswith('.json'))
            rng.shuffle(f); files.extend(f)
        rng.shuffle(files)
        candidates=[p for p in files if p not in seen and video_id(p) not in used][:args.max_candidates]
        print(f'Additional remote candidates: {len(candidates)}; selected shards: {min(args.shards,len(shard_paths))}',flush=True)
        scan(candidates)
    if not complete():
        save_checkpoint()
        dump(incomplete,{'counts':{k:len(v) for k,v in pools.items()},'errors':errors,'revision':rev,'checkpoint':checkpoint.name})
        raise RuntimeError('Not enough distinct sources. Checkpoint saved; rerun with more --max-candidates and/or --shards.')
    rng=random.Random(cfg['seed'])
    scenes=[]
    for i in range(args.count):
        groups={'person':SIZES[i%3],'car':SIZES[(i//3+i)%3],'traffic light':SIZES[(i//9+i)%3]}
        scenes.append({'id':f'tune_{i+1:03d}','sources':{k:pools[k][i] for k in pools},'groups':groups,'color':COLORS[(i//3)%3],'phase_offset':rng.random()})
    data={'scope':'TUNING_ONLY; distinct source video prefixes; previous pilot excluded; selected by labels not detector output','revision':rev,'repo':REPO,'scenes':scenes,'download_errors':errors,'selection_config':cfg,'selection_order':'cached labels first, then seeded remote order; no detector-based selection','search_checkpoint':checkpoint.name}
    dump(manifest,data)
    if incomplete.exists():
        incomplete.unlink()
    return data


def read_source(source, root):
    p=root/source['image']; l=root/source['label']
    if core.checksum(p)!=source['image_sha256'] or core.checksum(l)!=source['label_sha256']:
        raise ValueError(f'Source hash mismatch: {p}')
    im=cv2.imread(str(p))
    if im is None:
        raise ValueError(f'Image missing: {p}')
    return im


def patch_object(im, b, area, center, width=640):
    x1,y1,x2,y2 = [int(round(v)) for v in b]
    crop=im[y1:y2,x1:x2]
    h,w=crop.shape[:2]; ratio=w/h
    ww=max(4,round(math.sqrt(area*ratio))); hh=max(4,round(math.sqrt(area/ratio)))
    x,y=round(center[0]-ww/2),round(center[1]-hh/2)
    if min(x,y)<0 or x+ww>width or y+hh>width:
        raise ValueError('Object placement outside canvas')
    color=cv2.resize(crop,(ww,hh),interpolation=cv2.INTER_AREA if ww<w else cv2.INTER_LINEAR)
    alpha=np.ones((hh,ww),np.float32)
    edge=min(3,ww//5,hh//5)
    for j in range(edge):
        alpha[j,:]*=(j+1)/(edge+1); alpha[-1-j,:]*=(j+1)/(edge+1)
        alpha[:,j]*=(j+1)/(edge+1); alpha[:,-1-j]*=(j+1)/(edge+1)
    return core.linearize(color),alpha,[x,y,x+ww,y+hh],np.zeros((hh,ww,3),np.float32)


def light_patch(area, color, center):
    w=max(8,round(math.sqrt(area/2.75))); h=round(w*2.75)
    x,y=round(center[0]-w/2),round(center[1]-h/2)
    bgr=np.full((h,w,3),(18,20,23),np.uint8)
    cv2.rectangle(bgr,(0,0),(w-1,h-1),(65,70,75),1)
    mask=np.zeros((h,w),np.uint8)
    for j,c in enumerate(COLORS):
        pt=(w//2,round((j+.5)*h/3)); rad=max(2,round(w*.3))
        cv2.circle(bgr,pt,rad,(27,29,30),-1,cv2.LINE_AA)
        if c==color:
            cv2.circle(mask,pt,rad,255,-1,cv2.LINE_AA)
    rgb={'red':(0,0,245),'yellow':(0,225,250),'green':(0,235,0)}[color]
    signal=mask[...,None].astype(np.float32)/255*core.linearize(np.array(rgb,np.uint8).reshape(1,1,3))[0,0]*1.4
    return core.linearize(bgr),np.ones((h,w),np.float32),[x,y,x+w,y+h],signal


def make_scene(row, source_root, cfg):
    bg=read_source(row['sources']['background'],source_root)
    base=core.linearize(cv2.resize(bg,(640,640),interpolation=cv2.INTER_AREA))
    layers=[]
    for klass,center in [('person',(140,455)),('car',(452,445)),('traffic light',(500,155))]:
        size=row['groups'][klass]; j=SIZES.index(size); area=cfg['target_areas_px2'][j]
        if klass=='traffic light':
            rgb,alpha,box,em=light_patch(area,row['color'],center)
        else:
            src=row['sources'][klass]
            rgb,alpha,box,em=patch_object(read_source(src,source_root),src['box'],area,center)
        assert size_group(box)==size,(klass,box,size)
        layers.append({'class':klass,'size':size,'box':box,'color':row['color'] if klass=='traffic light' else None,'depth':cfg['depth_m'][j],'rgb':rgb,'alpha':alpha,'emission':em})
    for i,a in enumerate(layers):
        for b in layers[i+1:]:
            if overlap(a['box'],b['box'])>0:
                raise ValueError('GT boxes overlap')
    return base,layers


def render(scene, speed=0, exposure=5, frequency=100,duty=.2,phase=0,steps=128,affected=False):
    bg,layers=scene; t=exposure/1000; n=steps if affected else 1
    total=np.zeros_like(bg); gt=[]; blur=0.
    for layer in layers:
        b=layer['box']; sc=core.projection_scale(t/2,speed,layer['depth']) if affected else 1.
        mid=core.scale_box(b,sc,640,640)
        sc_end=core.projection_scale(t,speed,layer['depth']) if affected else 1.
        for x,y in [(b[0],b[1]),(b[2],b[1]),(b[0],b[3]),(b[2],b[3])]:
            blur=max(blur,math.hypot(x-320,y-320)*abs(sc_end-1))
        if min(mid[:2])<0 or max(mid[2:])>640:
            raise ValueError('Mid-exposure GT outside frame; do not silently exclude')
        gt.append({'class':layer['class'],'box':mid,'size':layer['size'],'color':layer['color']})
    for j in range(n):
        a,b=t*j/n,t*(j+1)/n
        image=bg.copy()
        for layer in layers:
            scale=core.projection_scale((a+b)/2,speed,layer['depth']) if affected else 1.
            q=core.scale_box(layer['box'],scale,640,640)
            x,y,r,d=[round(v) for v in q]; ww,hh=r-x,d-y
            if min(x,y)<0 or r>640 or d>640 or min(ww,hh)<=0:
                raise ValueError('Projected layer outside frame')
            fraction=core.pwm_fraction(a,b,frequency,duty,phase) if affected else 1.
            rgb=layer['rgb']+layer['emission']*fraction
            rgb=cv2.resize(rgb,(ww,hh),interpolation=cv2.INTER_LINEAR)
            alpha=cv2.resize(layer['alpha'],(ww,hh),interpolation=cv2.INTER_LINEAR)[...,None]
            image[y:d,x:r]=image[y:d,x:r]*(1-alpha)+rgb*alpha
        total+=np.clip(image,0,1)/n
    return core.encode(total),gt,blur


def limit_predictions(pred,k):
    return [p for c in CLASSES for p in sorted((p for p in pred if p['class']==c),key=lambda p:(-p['score'],tuple(p['box'])))[:k]]


def empty_counts():
    return {c:{s:{'tp':0,'fp':0,'fn':0,'correct_color':0,'color_errors':0} for s in SIZES} for c in CLASSES}


def evaluate(image,gt,pred):
    counts=empty_counts(); matches=[]; used=set()
    for p in sorted(pred,key=lambda x:(-x['score'],tuple(x['box']))):
        options=[(core.match_iou(p['box'],g['box']),i) for i,g in enumerate(gt) if i not in used and g['class']==p['class']]
        score,i=max(options,default=(0,-1))
        if score>=.5:
            used.add(i); g=gt[i]; cell=counts[g['class']][g['size']]; cell['tp']+=1
            color=core.classify_color(image,p['box']) if g['class']=='traffic light' else None
            if g['class']=='traffic light':
                cell['correct_color' if color==g['color'] else 'color_errors']+=1
            matches.append({'prediction':p,'gt_index':i,'iou':score,'color_pred':color,'color_gt':g['color']})
        else:
            counts[p['class']][size_group(p['box'])]['fp']+=1
    for i,g in enumerate(gt):
        if i not in used:
            counts[g['class']][g['size']]['fn']+=1
    return counts,matches


def totals(counts):
    return {c:{k:sum(counts[c][s][k] for s in SIZES) for k in counts[c][SIZES[0]]} for c in CLASSES}


def add(a,b,m=1):
    for c in CLASSES:
        for s in SIZES:
            for k in a[c][s]: a[c][s][k]+=b[c][s][k]*m


def metrics(d):
    p,r=d['tp']+d['fp'],d['tp']+d['fn']; den=d['correct_color']+d['color_errors']
    return {**d,'precision':d['tp']/p if p else None,'recall':d['tp']/r if r else None,'color_error_denominator':den,'color_error_rate':d['color_errors']/den if den else None}


def table(counts, pipeline):
    return [{'pipeline':pipeline,'class':c,'size':s,**metrics(counts[c][s] if s!='all' else totals(counts)[c])} for c in CLASSES for s in (*SIZES,'all')]


def infer(model, image, cfg):
    return core.infer_hybrid(model,image,SimpleNamespace(imgsz=cfg['detector']['imgsz'],conf=cfg['detector']['conf']))


def evaluate_frame(model,image,gt,cfg):
    raw=infer(model,image,cfg); limited=limit_predictions(raw,cfg['detector']['top_k_per_class'])
    a,ma=evaluate(image,gt,raw); b,mb=evaluate(image,gt,limited)
    assert all(totals(b)[c]['tp']+totals(b)[c]['fp']<=cfg['detector']['top_k_per_class'] for c in CLASSES)
    return {'gt':gt,'raw_predictions':raw,'limited_predictions':limited,'raw_counts':a,'limited_counts':b,'raw_matches':ma,'limited_matches':mb}


def scene_contract(counts):
    return {'person':counts['person'],'car':counts['car'],'traffic_light':totals(counts)['traffic light']}


def over_cap(counts, bound=30):
    return [f'{c}:{s}' for c in CLASSES for s in (*SIZES,'all') if (counts[c][s] if s!='all' else totals(counts)[c])['fp']>bound]


def clean_run(args,cfg,manifest,model,out):
    all_raw=empty_counts(); all_limited=empty_counts(); rows=[]; started=time.perf_counter()
    for i,row in enumerate(manifest['scenes']):
        scene=make_scene(row,args.source_root,cfg); image,gt,_=render(scene,affected=False)
        rec=evaluate_frame(model,image,gt,cfg); rec.update(id=row['id'],groups=row['groups'])
        add(all_raw,rec['raw_counts']); add(all_limited,rec['limited_counts']); rows.append(rec)
        if i<9:
            example=out/'examples'; example.mkdir(exist_ok=True)
            cv2.imwrite(str(example/f'{row["id"]}_clean.png'),image)
            cv2.imwrite(str(example/f'{row["id"]}_pred.png'),core.draw_predictions(image,gt,rec['limited_predictions']))
        print(f'{i+1}/{len(manifest["scenes"])} {row["id"]}',flush=True)
    tab=table(all_raw,'uncapped')+table(all_limited,'top3_per_class')
    limits={}; overall=totals(all_limited)
    for c in CLASSES:
        m=metrics(overall[c]); threshold=cfg['clean_min'][c]
        limits[c]={'precision':m['precision'],'recall':m['recall'],'threshold':threshold,'pass':all(v is not None and v>=threshold for v in (m['precision'],m['recall']))}
        if c=='traffic light':
            den=m['color_error_denominator']; acc=m['correct_color']/den if den else None
            limits[c].update(color_accuracy=acc,color_errors=m['color_errors'],color_denominator=den)
            limits[c]['pass'] &= acc is not None and acc>=threshold
    missing=[f'{r["class"]}:{r["size"]}' for r in tab if r['pipeline']=='top3_per_class' and r['size']!='all' and (r['tp']+r['fn']==0 or r['tp']+r['fp']==0)]
    report={'scope':'NEW_CONTROLLED_TUNING_ONLY; no independent test; point minima, not statistical certification','status':'CLEAN_POINT_MINIMA_PASS' if all(x['pass'] for x in limits.values()) and not missing else 'CLEAN_CONTROL_NOT_PASSED','scenes':len(rows),'clean_elapsed_seconds':time.perf_counter()-started,'class_checks':limits,'undefined_groups':missing,'pipeline':cfg['detector'],'weights_sha256':core.checksum(args.weights),'design_sha256':core.checksum(CFG),'source_manifest_sha256':core.checksum(out/'source_manifest.json'),'counts_by_class_and_size':tab,'raw_predictions_removed':sum(len(r['raw_predictions'])-len(r['limited_predictions']) for r in rows),'scene_rows':rows}
    dump(out/'clean_report.json',report); csv_write(out/'clean_counts.csv',tab)
    print(json.dumps({k:v for k,v in report.items() if k not in ('scene_rows','counts_by_class_and_size')},ensure_ascii=False,indent=2),flush=True)


def audit_run(args,cfg,manifest,model,out):
    from sys import path
    path.insert(0,str(CFG.parent))
    from statistical_contract import classify_mode
    clean=json.loads((out/'clean_report.json').read_text())
    if clean['status']!='CLEAN_POINT_MINIMA_PASS':
        raise RuntimeError('Clean control not passed: investigate before the affected audit')
    if clean['design_sha256']!=core.checksum(CFG) or clean['pipeline']!=cfg['detector'] or clean['weights_sha256']!=core.checksum(args.weights) or clean['source_manifest_sha256']!=core.checksum(out/'source_manifest.json'):
        raise ValueError('Clean configuration/source mismatch')
    old={r['id']:r for r in clean['scene_rows']}; modes=[]; records=[]; csvrows=[]
    proto=json.loads((CFG.parent/'criterion_config.json').read_text())
    proto['max_regimes']=cfg['candidate_grid']['max_regimes']; proto['alpha']['status_tail_budget_each']=proto['alpha']['status_budget']/(proto['max_regimes']*21*2)
    audit_n=cfg['audit_scenes']
    for case in cfg['audit_modes']:
        rid=f'v{case["speed_kmh"]}_t{case["exposure_ms"]}'; started=time.perf_counter()
        rows=[]; raw_rows=[]; violations=[]; capped_violations=[]; phase_removed=0
        for row in manifest['scenes'][:audit_n]:
            scene=make_scene(row,args.source_root,cfg); raw=empty_counts(); limited=empty_counts(); phases=[]; maxblur=0.
            for j in range(cfg['phases']):
                phase=(row['phase_offset']+j/cfg['phases'])%1
                image,gt,blur=render(scene,case['speed_kmh'],case['exposure_ms'],cfg['candidate_grid']['pwm_hz'],cfg['candidate_grid']['duty'],phase,cfg['integration_steps'],True)
                rec=evaluate_frame(model,image,gt,cfg); rec['phase']=phase; phases.append(rec)
                add(raw,rec['raw_counts']); add(limited,rec['limited_counts']); maxblur=max(maxblur,blur)
                phase_removed+=len(rec['raw_predictions'])-len(rec['limited_predictions'])
            cr=empty_counts(); cl=empty_counts(); add(cr,old[row['id']]['raw_counts'],cfg['phases']); add(cl,old[row['id']]['limited_counts'],cfg['phases'])
            p0=max(0.,1-cfg['candidate_grid']['duty']-case['exposure_ms']*cfg['candidate_grid']['pwm_hz']/1000)
            physical={'p0':p0,'blur_pixels':maxblur}
            rows.append({'clean':scene_contract(cl),'affected':scene_contract(limited),'physical':physical})
            raw_rows.append({'clean':scene_contract(cr),'affected':scene_contract(raw),'physical':physical})
            v=over_cap(raw)+['clean:'+x for x in over_cap(cr)]; cv=over_cap(limited)+['clean:'+x for x in over_cap(cl)]
            if v: violations.append({'id':row['id'],'groups':v})
            if cv: capped_violations.append({'id':row['id'],'groups':cv})
            csvrows.append({'mode':rid,'scene':row['id'],'raw_over_30':bool(v),'limited_over_30':bool(cv),'raw_exceeded_groups':';'.join(v),'limited_exceeded_groups':';'.join(cv)})
            records.append({'mode':rid,'id':row['id'],'physical':physical,'raw_scene_counts':raw,'limited_scene_counts':limited,'clean_raw_counts':cr,'clean_limited_counts':cl,'phases':phases})
            print(rid,row['id'],flush=True)
        if capped_violations:
            raise AssertionError('The predeclared detector output limit has been violated')
        limited_status=classify_mode(rows,proto); raw_status=classify_mode(raw_rows,proto)
        modes.append({'mode':rid,'scenes':len(rows),'elapsed_seconds':time.perf_counter()-started,'rendered_frames':len(rows)*cfg['phases'],'raw_over_cap_scenes':len(violations),'raw_over_cap_fraction':len(violations)/len(rows),'raw_violations':violations,'capped_over_cap_scenes':0,'removed_predictions':phase_removed,'uncapped_status_diagnostic_NOT_VALID_BOUND':raw_status['status'],'uncapped_has_undefined_intervals':any(v is None for v in raw_status['intervals'].values()),'raw_exceedance_counts_by_group':dict(Counter(g for x in violations for g in x['groups'])),'uncapped_bound_status_if_exceeded':('F_PHYSICAL' if any(r['physical']['p0']>0.05+1e-12 or r['physical']['blur_pixels']>3+1e-12 for r in raw_rows) else 'Q') if violations else None,'limited_tuning_status':limited_status['status'],'limited_intervals':limited_status['intervals']})
    dump(out/'cap_audit_report.json',{'scope':'TUNING_ONLY; raw status diagnostic lacks a guaranteed bound; no independent evidence','modes':modes,'scene_phase_records':records,'main_experiment_ready':False}); csv_write(out/'cap_audit.csv',csvrows)
    print(json.dumps(modes,ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--stage',choices=('clean','audit'),default='clean'); p.add_argument('--count',type=int,default=45); p.add_argument('--max-candidates',type=int,default=1600); p.add_argument('--shards',type=int,default=4); p.add_argument('--revision'); p.add_argument('--source-root',type=Path,required=True); p.add_argument('--weights',type=Path,required=True); p.add_argument('--output',type=Path,default=ROOT/'outputs_controlled_tuning'); args=p.parse_args()
    cfg=json.loads(CFG.read_text()); args.source_root=args.source_root.resolve(); args.weights=args.weights.resolve(); out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    if args.count!=cfg['scene_count']:
        p.error('Count fixed in controlled_design.json (45); do not change after seeing results')
    if not args.weights.is_file(): raise FileNotFoundError(args.weights)
    from ultralytics import YOLO
    manifest=choose_sources(args,cfg,out); model=YOLO(str(args.weights))
    if args.stage=='clean': clean_run(args,cfg,manifest,model,out)
    else: audit_run(args,cfg,manifest,model,out)

if __name__=='__main__': main()
