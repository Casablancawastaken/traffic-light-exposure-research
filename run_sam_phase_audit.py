import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import run_controlled_tuning as tuning
import run_controlled_sam as sam
import diagnose_controlled_pipeline as diagnostic

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT/'docs/vision_exposure/protocol'
sys.path.insert(0,str(PROTOCOL))
from statistical_contract import classify_mode


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def save(p,data):
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(p)


def select(pred,settings):
    raw=[]
    for c in tuning.CLASSES:
        raw.extend(x for x in pred if x['class']==c and x['score']>=settings[c])
    return raw,tuning.limit_predictions(raw,3)


def violations(counts):
    return [f'{c}:{s}' for c in tuning.CLASSES for s in tuning.SIZES if counts[c][s]['fp']>30]


def branch(counts):
    return tuning.scene_contract(counts)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-root',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'outputs_controlled_sam_audit')
    args=p.parse_args()
    cfg=load(tuning.CFG)
    audit_cfg=load(PROTOCOL/'sam_phase_audit_config.json')
    proto=load(PROTOCOL/'criterion_config.json')
    proto['max_regimes']=cfg['candidate_grid']['max_regimes']
    proto['alpha']['status_tail_budget_each']=proto['alpha']['status_budget']/(proto['max_regimes']*len(proto['status_tests'])*2)
    baseline=ROOT/'outputs_controlled_masks'
    mask_root=ROOT/'outputs_controlled_sam_full'
    clean_dir=ROOT/'outputs_controlled_sam_clean'
    manifest_file=baseline/'source_manifest.json'
    mask_file=mask_root/'mask_manifest.json'
    clean_report=load(clean_dir/'report.json')
    if clean_report['status']!='CLEAN_CONTROL_NOT_PASSED':
        raise ValueError('This diagnostic is for the frozen failed SAM tuning result only')
    for file,key in [(manifest_file,'source_manifest_sha256'),(mask_file,'mask_manifest_sha256'),(args.weights,'weights_sha256'),(tuning.CFG,'design_sha256')]:
        if tuning.core.checksum(file)!=clean_report[key]:
            raise ValueError(f'Checksum mismatch: {file}')
    settings=audit_cfg['class_confidence']
    for c in tuning.CLASSES:
        b=clean_report['classes'][c]['best_diagnostic']
        if (b['imgsz'],b['source'],b['conf'])!=(audit_cfg['imgsz'],audit_cfg['source'],settings[c]):
            raise ValueError(f'Configuration mismatch: {c}')
    manifest=load(manifest_file)
    masks=load(mask_file)
    records={(r['id'],r['klass']):r for r in masks}
    clean={r['id']:r for r in load(clean_dir/'selected_predictions.json')}
    rows=manifest['scenes'][:audit_cfg['audit_scenes']]
    if len(manifest['scenes'])!=45 or len(masks)!=90 or len(clean)!=45 or len(rows)!=9:
        raise ValueError('Incomplete original tuning materials')
    identity={**{k:clean_report[k] for k in ('source_manifest_sha256','mask_manifest_sha256','weights_sha256','design_sha256')},'audit_config_sha256':tuning.core.checksum(PROTOCOL/'sam_phase_audit_config.json'),'criterion_config_sha256':tuning.core.checksum(PROTOCOL/'criterion_config.json'),'clean_predictions_sha256':tuning.core.checksum(clean_dir/'selected_predictions.json')}
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    ident=out/'identity.json'
    if ident.exists() and load(ident)!=identity:
        raise ValueError('Different inputs in existing audit directory; use another --output')
    save(ident,identity)
    from ultralytics import YOLO
    model=YOLO(str(args.weights))
    mode_reports=[]
    for mode in audit_cfg['modes']:
        speed=mode['speed_kmh']; exposure=mode['exposure_ms']; rid=f'v{speed}_t{exposure}'
        path=out/f'{rid}.json'
        if path.exists():
            mode_reports.append(load(path)['summary']); print(rid,'already completed',flush=True); continue
        start=time.perf_counter(); phase_records=[]; raw_rows=[]; cap_rows=[]; issues=[]; exceed=[]; removed=0; observed_phases=0; max_blur=0.
        freq=cfg['candidate_grid']['pwm_hz']; duty=cfg['candidate_grid']['duty']; p0=max(0.,1-duty-exposure*freq/1000)
        for row in rows:
            sid=row['id']; phase_data=[]
            raw=tuning.empty_counts(); cap=tuning.empty_counts()
            raw_clean=tuning.empty_counts(); cap_clean=tuning.empty_counts()
            tuning.add(raw_clean,clean[sid]['raw_counts'],cfg['phases'])
            tuning.add(cap_clean,clean[sid]['limited_counts'],cfg['phases'])
            blur=0.
            try:
                scene=sam.make_scene(row,args.source_root,cfg,records,mask_root)
                for j in range(cfg['phases']):
                    phase=(row['phase_offset']+j/cfg['phases'])%1
                    image,gt,b=tuning.render(scene,speed,exposure,freq,duty,phase,cfg['integration_steps'],True)
                    blur=max(blur,b); max_blur=max(max_blur,b)
                    pred=diagnostic.predict(model,image,audit_cfg['imgsz'])[audit_cfg['source']]
                    rp,cp=select(pred,settings)
                    rc,rm=tuning.evaluate(image,gt,rp); cc,cm=tuning.evaluate(image,gt,cp)
                    if any(tuning.totals(cc)[c]['tp']+tuning.totals(cc)[c]['fp']>3 for c in tuning.CLASSES):
                        raise AssertionError('The predeclared detector output limit has been violated')
                    tuning.add(raw,rc); tuning.add(cap,cc); removed+=len(rp)-len(cp); observed_phases+=1
                    phase_data.append({'phase':phase,'gt':gt,'raw_predictions':rp,'limited_predictions':cp,'raw_counts':rc,'limited_counts':cc,'raw_matches':rm,'limited_matches':cm})
            except ValueError as exc:
                issues.append({'scene':sid,'error':str(exc),'completed_phases':len(phase_data)})
                phase_records.append({'scene':sid,'incomplete':True,'phases':phase_data})
                print(rid,sid,'INCOMPLETE',flush=True)
                continue
            rv=['affected:'+x for x in violations(raw)]+['clean:'+x for x in violations(raw_clean)]
            cv=violations(cap)+violations(cap_clean)
            if cv:
                raise AssertionError(f'Counter bound violated after output limit: {sid} {cv}')
            if rv: exceed.append({'scene':sid,'groups':rv})
            physical={'p0':p0,'blur_pixels':blur}
            raw_rows.append({'clean':branch(raw_clean),'affected':branch(raw),'physical':physical})
            cap_rows.append({'clean':branch(cap_clean),'affected':branch(cap),'physical':physical})
            phase_records.append({'scene':sid,'physical':physical,'raw_scene_counts':raw,'limited_scene_counts':cap,'clean_raw_counts':raw_clean,'clean_limited_counts':cap_clean,'phases':phase_data})
            print(rid,sid,flush=True)
        physical_failure=p0>0.05+1e-12 or max_blur>3+1e-12
        complete=len(cap_rows)==len(rows)
        cap_status=classify_mode(cap_rows,proto) if complete else {'status':'F' if physical_failure else 'Q','intervals':None}
        raw_diagnostic=classify_mode(raw_rows,proto) if complete and not exceed else None
        raw_bound_status=('F' if physical_failure else 'Q') if exceed or not complete else None
        summary={'mode':rid,'scenes_planned':len(rows),'scenes_complete':len(cap_rows),'observed_phases':observed_phases,'p0':p0,'max_blur_pixels_observed':max_blur,'raw_over_30_scenes':len(exceed),'raw_over_30_fraction_among_complete':len(exceed)/len(cap_rows) if cap_rows else None,'raw_exceedance_counts_by_group':dict(Counter(g for x in exceed for g in x['groups'])),'raw_exceedances':exceed,'limited_over_30_scenes':0,'raw_predictions_removed':removed,'uncapped_bound_status_if_exceeded_or_incomplete':raw_bound_status,'uncapped_status_diagnostic_NO_GUARANTEED_BOUND':raw_diagnostic,'limited_status_diagnostic':cap_status,'incomplete_scenes':issues,'elapsed_seconds':time.perf_counter()-start,'scope':'Tuning diagnostic on a failed clean control. No admission or independent inference.'}
        save(path,{'summary':summary,'scene_phase_records':phase_records})
        mode_reports.append(summary)
    final={'scope':'TUNING_ONLY; failed clean control; audit of scene counters, not a hypothesis test','clean_status':clean_report['status'],'main_experiment_ready':False,'identity':identity,'modes':mode_reports}
    save(out/'report.json',final)
    print(json.dumps({'clean_status':final['clean_status'],'main_experiment_ready':False,'modes':[{k:m[k] for k in ('mode','scenes_complete','observed_phases','raw_over_30_scenes','raw_over_30_fraction_among_complete','limited_over_30_scenes','uncapped_bound_status_if_exceeded_or_incomplete','raw_predictions_removed','elapsed_seconds')} for m in mode_reports]},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
