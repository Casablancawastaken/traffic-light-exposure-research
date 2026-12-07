import argparse
import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
from criterion_example import decision_report
from statistical_contract import classify_mode, test_specs

ROOT=Path(__file__).resolve().parent
SIZES=('small','medium','large')
CLASSES=('person','car','traffic_light')


def clean_from_report(report):
    if report['status']!='CLEAN_POINT_MINIMA_PASS':
        raise ValueError('Clean control not passed; fix the pipeline before planning')
    rows=[]
    for r in report['scene_rows']:
        data=r['limited_counts']
        c={k:{s:{x:10*data[k][s][x] for x in ('tp','fp','fn')} for s in SIZES} for k in ('person','car')}
        c['traffic_light']={x:10*sum(data['traffic light'][s][x] for s in SIZES) for x in ('tp','fp','fn','correct_color','color_errors')}
        rows.append(c)
    groups=[r['groups']['person'] for r in report['scene_rows']]; counts=Counter(groups); target=dict(zip(SIZES,(.25,.35,.40)))
    if set(groups)!=set(SIZES): raise ValueError('Missing person size group')
    return rows,np.array([target[g]/counts[g] for g in groups])


def hypothetical_clean():
    rows=[]; weights=[]; edges=(0,.01,.025,.06,1.)
    for size,prob in zip(SIZES,(.25,.35,.40)):
        for a,b in zip(edges,edges[1:]):
            u=(a+b)/2
            clean={k:{s:{'tp':10 if size==s and u>=.01 else 0,'fn':10 if size==s and u<.01 else 0,'fp':10 if size==s and u<.06 else 0} for s in SIZES} for k in ('person','car')}
            clean['traffic_light']={'tp':10 if u>=.01 else 0,'fn':10 if u<.01 else 0,'fp':10 if u<.025 else 0,'correct_color':10 if u>=.025 else 0,'color_errors':10 if .01<=u<.025 else 0}
            rows.append(clean); weights.append(prob*(b-a))
    return rows,np.array(weights)


def affected(clean,u,p):
    a=copy.deepcopy(clean)
    for k in ('person','car'):
        target=next(s for s in SIZES if a[k][s]['tp']+a[k][s]['fn']>0); cell=a[k][target]
        if u<p and cell['tp']:
            cell['fn']+=cell['tp']; cell['tp']=0
        if u<p/2 and sum(a[k][s]['tp']+a[k][s]['fp'] for s in SIZES)<30:
            cell['fp']+=10
    light=a['traffic_light']
    if u<p and light['tp']:
        light['fn']+=light['tp']; light['tp']=0; light['correct_color']=light['color_errors']=0
    elif u<p+(1-p)*p/2:
        light['color_errors']+=light['correct_color']; light['correct_color']=0
    if u<p/2 and light['tp']+light['fp']<30: light['fp']+=10
    return a


def coupled_templates(clean,weights,ps):
    edges=sorted({0.,1.,*[v for p in ps.values() for v in (p/2,p,p+(1-p)*p/2)]})
    rows={k:[] for k in ps}; probs=[]
    for c,w in zip(clean,weights):
        for lo,hi in zip(edges,edges[1:]):
            if hi<=lo: continue
            for k,p in ps.items(): rows[k].append({'clean':c,'affected':affected(c,(lo+hi)/2,p),'physical':{'p0':0.,'blur_pixels':1.}})
            probs.append(float(w)*(hi-lo))
    probs=np.array(probs); return rows,probs/probs.sum()


def actual_metrics(rows,weights,cfg):
    def mean(branch,k,s,key):
        return sum(w*(r[branch][k][key] if k=='traffic_light' else sum(r[branch][k][g][key] for g in SIZES) if s=='all' else r[branch][k][s][key]) for r,w in zip(rows,weights))
    def ratio(branch,k,s,x,y):
        a,b=mean(branch,k,s,x),mean(branch,k,s,y)
        return float(a/(a+b)) if a+b else None
    metrics={}
    for name in cfg['status_tests']:
        if name=='traffic_light_miss': v=ratio('affected','traffic_light','all','fn','tp')
        elif name=='traffic_light_color_error_given_detected': v=ratio('affected','traffic_light','all','color_errors','correct_color')
        elif name.startswith('clean_'):
            suffix=name[6:]; klass=next(k for k in CLASSES if suffix.startswith(k+'_')); metric=suffix[len(klass)+1:]
            x,y={'recall_abs':('tp','fn'),'precision_abs':('tp','fp'),'color_abs':('correct_color','color_errors')}[metric]; v=ratio('clean',klass,'all',x,y)
        else:
            k,s,metric,_=name.split('_'); y='fn' if metric=='recall' else 'fp'; c=ratio('clean',k,s,'tp',y); a=ratio('affected',k,s,'tp',y); v=c-a if c is not None and a is not None else None
        metrics[name]=v
    return metrics


def truth(metrics,cfg):
    specs=test_specs(cfg)
    if any(v is not None and (v>specs[k]['threshold']+1e-12 if specs[k]['direction']=='max' else v<specs[k]['threshold']-1e-12) for k,v in metrics.items()): return 'F'
    return 'Q' if any(v is None for v in metrics.values()) else 'S'


def plan(clean,weights,design,cfg,ps,scenario,reps,seed):
    rows,probs=coupled_templates(clean,weights,ps); exact={k:actual_metrics(r,probs,cfg) for k,r in rows.items()}; true={k:truth(v,cfg) for k,v in exact.items()}
    types=['safe_far']*3+['unsafe_far']*3 if scenario=='far' else ['safe_far']*2+['safe_margin','unsafe_margin']+['unsafe_far']*2
    true_grid=['F']*6+[true[k] for k in types]; proposed=['R']*6+['A' if true[k]=='S' else 'R' if true[k]=='F' else 'U' for k in types]; analytic=['R']*6+['A']*6
    def compare(status): return decision_report([{'truth':t,'analytic':a,'proposed':p} for t,a,p in zip(status,analytic,proposed)])
    rng=np.random.default_rng(seed); result=[]
    for n in design['planning_sizes']:
        counts={k:Counter() for k in rows}; success=covered=full=q=0; d=[]; f=[]; cv=[]; noncoverage=Counter()
        for _ in range(reps):
            w=[int(v) for v in rng.multinomial(n,probs)]; observed={k:classify_mode(r,cfg,w) for k,r in rows.items()}; status={k:r['status'] for k,r in observed.items()}; all_cover=True
            for k,r in observed.items():
                counts[k][r['status']]+=1
                for name,iv in r['intervals'].items():
                    val=exact[k][name]
                    if iv is None or val is None or not iv['lower']-1e-12<=val<=iv['upper']+1e-12: all_cover=False; noncoverage[name]+=1
            covered+=all_cover; grid=['F']*6+[status[k] for k in types]; full+=all(x!='Q' for x in grid); q+=sum(x=='Q' for x in grid)
            r=compare(grid); lower=r['true_delta_identification_bounds'][0]; upper=r['false_allow_conservative_upper']; coverage=r['true_admissible_coverage_lower']; d.append(lower)
            if upper is not None: f.append(upper)
            if coverage is not None: cv.append(coverage)
            success+=lower>=.1-1e-12 and upper is not None and upper<=.05 and coverage is not None and coverage>=.5
        result.append({'n':n,'repetitions':reps,'status_counts':{k:dict(v) for k,v in counts.items()},'simultaneous_coverage_count':covered,'noncoverage_by_metric':dict(noncoverage),'joint_success_count':success,'joint_success_fraction':success/reps,'fully_identified_count':full,'mean_Q_grid':q/reps,'min_delta_lower':min(d),'median_delta_lower':float(np.median(d)),'median_false_allow_upper':float(np.median(f)) if f else None,'median_coverage_lower':float(np.median(cv)) if cv else None,'coverage_defined_repetitions':len(cv),'false_allow_defined_repetitions':len(f)})
        print(scenario,n,success,'/',reps,flush=True)
    return {'scenario':scenario,'probability_of_added_errors':ps,'true_metrics':exact,'true_statuses':true,'hypothetical_grid_types':types,'true_grid_comparison':compare(true_grid),'results':result,'first_candidate_under_resource_ceiling':next((r['n'] for r in result if r['n']<=design['planning_max_independent_scenes_candidate'] and r['joint_success_fraction']>=design['planning_required_success_fraction']),None)}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--clean-report',type=Path); p.add_argument('--audit-report',type=Path); p.add_argument('--demo',action='store_true'); p.add_argument('--out',type=Path,required=True); p.add_argument('--repetitions',type=int); args=p.parse_args()
    if bool(args.clean_report)==args.demo: p.error('Choose either --clean-report or --demo')
    design=json.loads((ROOT/'controlled_design.json').read_text()); cfg=json.loads((ROOT/'criterion_config.json').read_text()); cfg['max_regimes']=design['candidate_grid']['max_regimes']; cfg['alpha']['status_tail_budget_each']=cfg['alpha']['status_budget']/(cfg['max_regimes']*21*2)
    if not args.demo and not args.audit_report: p.error('--audit-report required with --clean-report')
    clean,w=hypothetical_clean() if args.demo else clean_from_report(json.loads(args.clean_report.read_text())); reps=args.repetitions or design['planning_repetitions']; ps={'safe_far':.002,'safe_margin':.025,'unsafe_margin':.055,'unsafe_far':.20}
    out={'scope':'MODEL_ONLY; hypothetical correct proposed decisions, NOT trained predictions; all ten phases perfectly dependent; same scene/latent across modes and variants; six physical failures assumed, not measured','clean_input':'hypothetical, not tuned' if args.demo else str(args.clean_report),'clean_distribution_templates':len(clean),'config':design,'alpha_per_interval':cfg['alpha']['status_tail_budget_each'],'scenarios':[],'main_experiment_ready':False}
    if args.audit_report:
        audit=json.loads(args.audit_report.read_text()); out['observed_audit_modes']=[]
        seconds=sum(m['elapsed_seconds'] for m in audit['modes']); frames=sum(m['rendered_frames'] for m in audit['modes']); out['estimated_runtime_seconds_by_n_excluding_training_controls_io']={str(n):seconds/frames*n*design['candidate_grid']['max_regimes']*design['phases'] for n in design['planning_sizes']}
        for mode in audit['modes']:
            rr=[r for r in audit['scene_phase_records'] if r['mode']==mode['mode']]
            def branch(c): return {'person':c['person'],'car':c['car'],'traffic_light':{key:sum(c['traffic light'][s][key] for s in SIZES) for key in ('tp','fp','fn','correct_color','color_errors')}}
            paired=[{'clean':branch(r['clean_limited_counts']),'affected':branch(r['limited_scene_counts']),'physical':r['physical']} for r in rr]
            values=actual_metrics(paired,np.full(len(paired),1/len(paired)),cfg)
            out['observed_audit_modes'].append({'mode':mode['mode'],'scenes':len(rr),'empirical_metrics_for_sensitivity_only':values,'raw_over_cap_fraction':mode['raw_over_cap_fraction'],'physical_max_blur_pixels':max(r['physical']['blur_pixels'] for r in rr),'p0':paired[0]['physical']['p0']})
        out['limitations']='Added errors are sensitivity assumptions, not estimated from nine audit scenes. Compare simulated metrics against observed audit metrics before choosing a sample size.'
    for i,scenario in enumerate(('far','mixed')): out['scenarios'].append(plan(clean,w,design,cfg,ps,scenario,reps,design['seed']+i))
    out['candidate_only_not_approved']=next((n for n in design['planning_sizes'] if n<=design['planning_max_independent_scenes_candidate'] and all(next(r for r in s['results'] if r['n']==n)['joint_success_fraction']>=design['planning_required_success_fraction'] for s in out['scenarios'])),None)
    args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n'); print('Candidate only:',out['candidate_only_not_approved'])

if __name__=='__main__': main()
