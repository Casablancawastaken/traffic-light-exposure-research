import argparse
import copy
import json
import random
from collections import Counter
from pathlib import Path
from statistical_contract import classify_mode, paired_cluster_bootstrap, truth_delta_bounds, test_specs

ROOT = Path(__file__).resolve().parent
SIZES = ('small','medium','large')


def scene(size, p, u, joint):
    clean = {'traffic_light': {'tp':10,'fn':0,'fp':0,'color_errors':0,'correct_color':10}}
    for klass in ('person','car'):
        clean[klass] = {s:{'tp':10 if s==size else 0,'fn':0,'fp':0} for s in SIZES}
    affected = copy.deepcopy(clean)
    if u < p:
        affected['traffic_light'].update(tp=0,fn=10,correct_color=0)
        if joint:
            for k in ('person','car'):
                affected[k][size].update(tp=0,fn=10,fp=10)
    elif joint and u < p+(1-p)*p:
        affected['traffic_light'].update(color_errors=10,correct_color=0)
    return {'clean':clean,'affected':affected,'physical':{'p0':0,'blur_pixels':1}}


def templates(probabilities, joint):
    edges = sorted({0.,1.,*probabilities.values(),*([p+(1-p)*p for p in probabilities.values()] if joint else [])})
    rows, probs = [], []
    for size in SIZES:
        for a,b in zip(edges,edges[1:]):
            if b>a:
                rows.append({'modes':{k:scene(size,p,(a+b)/2,joint) for k,p in probabilities.items()}})
                probs.append((b-a)/3)
    return rows,probs


def draw_weights(rng, probs,n):
    counts=Counter(rng.choices(range(len(probs)),weights=probs,k=n))
    return [counts[i] for i in range(len(probs))]


def evaluate(rows, weights, config):
    return {k:classify_mode([r['modes'][k] for r in rows],config,weights) for k in rows[0]['modes']}


def known_metrics(p, config):
    return {key:(1. if key.startswith('clean_') else p) for key in test_specs(config)}


def perfect_controls(config):
    result=[]
    for n in (400,1200,2400,4000):
        rows=[scene(s,0,.5,True) for s in SIZES]
        w=[n//3,n//3,n-2*(n//3)]
        x=classify_mode(rows,config,w)
        result.append({'n':n,'status':x['status'],'small_person_recall_drop_upper':x['intervals']['person_small_recall_drop']['upper'], 'small_person_precision_drop_upper':x['intervals']['person_small_precision_drop']['upper'], 'all_intervals':x['intervals']})
    return result


def interval_coverage(config, n, reps, seed):
    probabilities={'safe_far':.0,'safe_near':.049,'unsafe_near':.051,'unsafe_far':.20}
    rows,probs=templates(probabilities,True)
    truth={k:'S' if p<=.05 else 'F' for k,p in probabilities.items()}
    decisions={k:{'analytic':'A' if truth[k]=='S' else 'R','proposed':'R' if truth[k]=='S' else 'A'} for k in truth}
    rng=random.Random(seed)
    patterns={k:Counter() for k in truth}
    coverage=Counter(); widths={k:[] for k in truth}; family=0; delta_coverage=0; undefined=0
    for _ in range(reps):
        results=evaluate(rows,draw_weights(rng,probs,n),config)
        statuses={k:x['status'] for k,x in results.items()}
        all_cover=True
        for k,x in results.items():
            patterns[k][x['status']]+=1
            target=known_metrics(probabilities[k],config)
            covers=True
            for key,iv in x['intervals'].items():
                if iv is None:
                    undefined+=1
                    covers=False
                elif not iv['lower']-1e-12<=target[key]<=iv['upper']+1e-12:
                    covers=False
            coverage[k]+=covers
            all_cover &= covers
            iv=x['intervals']['person_small_precision_drop']
            if iv: widths[k].append(iv['upper']-iv['lower'])
        family+=all_cover
        lo,hi=truth_delta_bounds(statuses,decisions)
        delta_coverage+=lo-1e-12<=-1<=hi+1e-12
    return {'n':n,'repetitions':reps,'probabilities':probabilities,'true_statuses':truth,'status_counts':{k:dict(v) for k,v in patterns.items()},'mode_simultaneous_coverage_count':dict(coverage),'all_four_modes_coverage_count':family,'true_delta_bounds_coverage_count':delta_coverage,'undefined_intervals':undefined,'mean_small_person_precision_drop_interval_width':{k:sum(v)/len(v) if v else None for k,v in widths.items()},'seed':seed}


def bootstrap_coverage(config,n,reps,b,seed):
    probabilities={'near_safe':.049,'near_unsafe':.051}
    rows,probs=templates(probabilities,True)
    decisions={'near_safe':{'analytic':'A','proposed':'R'},'near_unsafe':{'analytic':'R','proposed':'A'}}
    rng=random.Random(seed)
    coverage=0; conservative=0; boot_worst=0; changed=0; patterns=Counter()
    for i in range(reps):
        w=draw_weights(rng,probs,n)
        result=paired_cluster_bootstrap(rows,decisions,config,repetitions=b,seed=seed+i+1,weights=w)
        coverage+=result['lower']<=-1+1e-12
        boot_worst+=result['bootstrap_worst_case_lower_diagnostic']<=-1+1e-12
        conservative+=result['true_delta_identification_bounds'][0]<=-1+1e-12
        changed+=result['status_changed_replicates']>0
        patterns['/'.join(result['statuses'].values())]+=1
    return {'n':n,'datasets':reps,'bootstrap_repetitions_each':b,'true_delta':-1,'naive_loss_bootstrap_lower_covers_true_delta_count':coverage,'worst_case_bootstrap_lower_covers_true_delta_count':boot_worst,'original_simultaneous_status_lower_covers_true_delta_count':conservative,'datasets_with_status_changes':changed,'original_status_patterns':dict(patterns),'seed':seed}


def changing_status_example(config):
    n=4000; probabilities={'low':.032,'high':.069}
    rows,probs=templates(probabilities,False)
    w=[int(n*p) for p in probs]
    for i in range(n-sum(w)): w[i]+=1
    decisions={'low':{'analytic':'R','proposed':'A'},'high':{'analytic':'A','proposed':'R'}}
    result=paired_cluster_bootstrap(rows,decisions,config,repetitions=200,seed=271127,weights=w)
    return {'n':n,'probabilities':probabilities,'template_counts':w,'result':result}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default=str(ROOT/'criterion_config.json'));ap.add_argument('--out',default=str(ROOT/'protocol_validation_report.json'));args=ap.parse_args()
    config=json.loads(Path(args.config).read_text())
    report={'scope':'SYNTHETIC_COUNTERS_ONLY; no BDD100K, no trained criterion; pre-test design study', 'model':'one person/car/light per scene, random common size, common uniform latent across regimes; all ten phases identical; clean/affected paired; joint scenario induces known miss, conditional color and size-group recall/precision drop rates', 'perfect_controls':perfect_controls(config), 'interval_coverage':[], 'bootstrap_coverage':[], 'changing_status_example':changing_status_example(config)}
    for n in (400,4000):
        report['interval_coverage'].append(interval_coverage(config,n,120,271100+n))
        print('interval coverage',n,flush=True)
        report['bootstrap_coverage'].append(bootstrap_coverage(config,n,30,80,272000+n))
        print('bootstrap coverage',n,flush=True)
    report['main_experiment_ready']=False
    report['reason']='400-scene perfect control not certified; 4000 is a feasibility example, not an approved independent sample; detector clean quality and full scene generator remain open'
    Path(args.out).write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'perfect':[{'n':r['n'],'status':r['status']} for r in report['perfect_controls']], 'changing_status_replicates':report['changing_status_example']['result']['status_changed_replicates'], 'coverage':report['interval_coverage'], 'bootstrap_coverage':report['bootstrap_coverage']},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
