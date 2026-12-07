import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from criterion_example import decision_report
from plan_sample_size import actual_metrics, coupled_templates, truth
from statistical_contract import classify_mode

ROOT = Path(__file__).resolve().parent
SIZES = ('small', 'medium', 'large')
CLASSES = ('person', 'car', 'traffic light')
KEYS = ('tp', 'fp', 'fn', 'correct_color', 'color_errors')


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def summarize(data, branch):
    result = []
    for c in CLASSES:
        for g in (*SIZES, 'all'):
            vals = {k: sum(row[branch][c][s][k] for row in data for s in (SIZES if g == 'all' else (g,))) for k in KEYS}
            p, r = vals['tp'] + vals['fp'], vals['tp'] + vals['fn']
            den = vals['correct_color'] + vals['color_errors']
            result.append({'class': c, 'size': g, **vals, 'precision': vals['tp']/p if p else None, 'recall': vals['tp']/r if r else None, 'color_error_denominator': den, 'color_error_rate': vals['color_errors']/den if den else None})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tuning', type=Path, default=ROOT.parent/'tuning')
    p.add_argument('--out', type=Path, default=ROOT.parent/'tuning'/'outcome_report.json')
    p.add_argument('--repetitions', type=int, default=20)
    args = p.parse_args()
    root = args.tuning
    full = root/'04_sam_masks'
    clean_dir = root/'05_sam_clean'
    src = root/'03_grabcut'/'source_manifest.json'
    masks = load(full/'mask_manifest.json')
    report = load(clean_dir/'report.json')
    rows = load(clean_dir/'selected_predictions.json')
    preds = load(clean_dir/'predictions.json')
    source = load(src)
    assert report['status'] == 'CLEAN_CONTROL_NOT_PASSED'
    assert sha(src) == report['source_manifest_sha256']
    assert sha(full/'mask_manifest.json') == report['mask_manifest_sha256']
    assert len(masks) == 90 and len(rows) == len(preds) == len(source['scenes']) == 45
    assert len({(r['id'],r['klass']) for r in masks}) == 90
    assert all(sha(full/r['mask_file']) == r['mask_sha256'] for r in masks)
    assert [r['id'] for r in rows] == [r['id'] for r in preds] == [r['id'] for r in source['scenes']]
    assert len({s['image'] for row in source['scenes'] for s in row['sources'].values()}) == 135
    totals = summarize(rows,'limited_counts')
    raw_totals = summarize(rows,'raw_counts')
    for r in totals:
        k, g = r['class'],r['size']
        expected = report['classes'][k]['best_diagnostic']
        if g != 'all': expected = expected['groups'][g]
        assert all(r[x] == expected[x] for x in KEYS)
    assert all(sum(r['limited_counts'][c][s]['tp']+r['limited_counts'][c][s]['fp'] for s in SIZES) <= 3 for r in rows for c in CLASSES)
    caps = {}
    for c in CLASSES:
        caps[c] = {}
        for g in (*SIZES,'all'):
            v = [sum(r['raw_counts'][c][s]['fp'] for s in (SIZES if g=='all' else (g,))) for r in rows]
            caps[c][g] = {'observed_max_fp_per_clean_frame':max(v), 'frames_over_3_fp':sum(x>3 for x in v), 'denominator':len(v)}
    cfg = load(ROOT/'criterion_config.json')
    cfg['max_regimes'] = 12
    cfg['alpha']['status_tail_budget_each'] = cfg['alpha']['status_budget']/(12*21*2)
    clean = []
    for row in rows:
        d = row['limited_counts']
        c = {k:{s:{x:10*d[k][s][x] for x in ('tp','fp','fn')} for s in SIZES} for k in ('person','car')}
        c['traffic_light'] = {x:10*sum(d['traffic light'][s][x] for s in SIZES) for x in KEYS}
        clean.append(c)
    groups = [next(g['size'] for g in r['gt'] if g['class']=='person') for r in preds]
    group_n = Counter(groups)
    target = dict(zip(SIZES,(.25,.35,.40)))
    w = np.array([target[g]/group_n[g] for g in groups])
    ps = {'no_added_errors':0., 'small_degradation':.02, 'large_degradation':.08, 'severe_degradation':.20}
    templates, prob = coupled_templates(clean,w,ps)
    exact = {k:actual_metrics(v,prob,cfg) for k,v in templates.items()}
    true = {k:truth(v,cfg) for k,v in exact.items()}
    assert all(t=='F' for t in true.values())
    rng = np.random.default_rng(20261207)
    results = []
    for n in (400,4000):
        counts = {k:Counter() for k in ps}
        cover=0
        for _ in range(args.repetitions):
            mult = [int(x) for x in rng.multinomial(n,prob)]
            ok=True
            for k,v in templates.items():
                observed = classify_mode(v,cfg,mult)
                counts[k][observed['status']] += 1
                ok &= all(iv is not None and exact[k][m] is not None and iv['lower']-1e-12<=exact[k][m]<=iv['upper']+1e-12 for m,iv in observed['intervals'].items())
            cover+=ok
        results.append({'n':n,'repetitions':args.repetitions,'status_counts':{k:dict(v) for k,v in counts.items()},'all_four_modes_coverage_count':cover})
    oracle = decision_report([{'truth':v,'analytic':'A','proposed':'R'} for v in true.values()])
    out = {'scope':'TUNING ONLY; arithmetic audit and synthetic sensitivity model, NOT independent evidence', 'mask_hashes_matched':90, 'unique_source_images':135, 'clean_scenes':45, 'clean_status':report['status'], 'selected_counts':totals,'uncapped_selected_counts':raw_totals,'raw_fp_clean_frame_audit':caps,'raw_predictions_removed':sum(len(r['raw_predictions'])-len(r['limited_predictions']) for r in rows), 'ten_phase_cap_audit_completed':False,'model':{'scope':'Observed clean scene counts as templates; 10 fully dependent phases; common latent across paired variants and modes; additional errors hypothetical; no trained criterion and no independent data','person_size_weights':target,'actual_metrics':exact,'true_statuses':true,'clean_person_recall_weighted':exact['no_added_errors']['clean_person_recall_abs'],'clean_person_recall_unweighted':next(r['recall'] for r in totals if r['class']=='person' and r['size']=='all'),'added_error_probabilities':ps,'simulated_results':results,'oracle_reject_all_comparison':oracle,'candidate_volume':None,'reason':'Shared absolute clean minimum fails even for exact model means; no admissible mode exists in this empirical sensitivity model. Larger n alone cannot fix it.'},'main_experiment_ready':False}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({k:out[k] for k in ('mask_hashes_matched','unique_source_images','clean_status','raw_predictions_removed','main_experiment_ready')},ensure_ascii=False,indent=2))
    print(json.dumps(out['model']['simulated_results'],ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
