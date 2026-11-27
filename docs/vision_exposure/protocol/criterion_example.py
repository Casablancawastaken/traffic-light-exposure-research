import argparse
import json
import math
from pathlib import Path

from statistical_contract import truth_delta_bounds, above, below, classify_intervals, finite_number, paired_cluster_bootstrap, classify_mode, test_specs

ROOT = Path(__file__).resolve().parent


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else None


def calibration_adjustment(observed, predicted, config):
    minimum = config['calibration']['minimum_valid_scenes_per_mode_and_metric']
    q = config['calibration']['positive_residual_quantile']
    if len(observed) != len(predicted):
        raise ValueError('Mismatched calibration arrays')
    residuals = sorted(a - b for a, b in zip(observed, predicted)
                       if finite_number(a) and finite_number(b) and finite_number(a-b))
    n = len(residuals)
    value = max(0.0, residuals[math.ceil(q*n)-1]) if n >= minimum else None
    return {'estimate': value, 'valid_scenes': n, 'excluded_undefined': len(observed)-n,
            'status': 'ESTIMATED_ZERO' if value == 0 else ('ESTIMATED_POSITIVE' if value is not None else 'UNDEFINED')}


def empirical_upper_residual(observed, predicted, quantile=0.95, min_support=30):
    if not finite_number(quantile) or not 0 < quantile < 1 or len(observed) != len(predicted):
        return None
    return calibration_adjustment(observed, predicted, {'calibration': {
        'minimum_valid_scenes_per_mode_and_metric': min_support,
        'positive_residual_quantile': quantile}})['estimate']


def calibrate_by_mode_scene_records(records, config):
    buckets = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError('Calibration record must be a dict')
        mode, metric, scene_id = (record.get(k) for k in ('mode', 'metric', 'scene_id'))
        if mode is None or metric is None or scene_id is None:
            raise ValueError('Missing mode, metric or scene_id')
        buckets.setdefault((str(mode), str(metric)), []).append(record)
    result = {}
    for (mode, metric), rows in buckets.items():
        unique = {str(row['scene_id']) for row in rows}
        if len(unique) != len(rows):
            value = {'estimate': None, 'valid_scenes': 0, 'status': 'UNDEFINED', 'reason': 'duplicate_scene_id'}
        else:
            value = calibration_adjustment([row.get('observed') for row in rows],
                                           [row.get('predicted') for row in rows], config)
        result.setdefault(mode, {})[metric] = value
    return result


def explicit_zero_adjustments(scenes):
    result = {name: {'estimate': 0.0, 'status': 'ESTIMATED_ZERO'} for name in
              ('light_miss_prob', 'color_given_found_prob', 'light_fp_count')}
    for scene in scenes:
        for klass, groups in scene.get('objects', {}).items():
            for size in groups:
                result[f'{klass}_{size}_miss_prob'] = {'estimate': 0.0, 'status': 'ESTIMATED_ZERO'}
                result[f'{klass}_{size}_fp_count'] = {'estimate': 0.0, 'status': 'ESTIMATED_ZERO'}
    return result


def aggregate_forecasts(scenes, adjustment, calibration_required=True):
    adjustment = adjustment if isinstance(adjustment, dict) else {}

    def correction(name):
        if name not in adjustment:
            return None if calibration_required else 0.0
        value = adjustment[name]
        if isinstance(value, dict):
            value = value.get('estimate') if value.get('status') in ('ESTIMATED_ZERO', 'ESTIMATED_POSITIVE') else None
        return value if finite_number(value) and value >= 0 else None

    def probability(value, name):
        adj = correction(name)
        if not finite_number(value) or not 0 <= value <= 1 or adj is None:
            return None
        return min(1.0, max(0.0, value + adj))

    def count(value, name):
        adj = correction(name)
        return value + adj if finite_number(value) and value >= 0 and adj is not None and finite_number(value+adj) else None

    def add(a, b):
        return a+b if finite_number(a) and finite_number(b) else None

    def ratio(a, b):
        return safe_ratio(a, b) if finite_number(a) and finite_number(b) else None

    def product(a, b):
        if a == 0 or b == 0:
            return 0.0
        return a*b if finite_number(a) and finite_number(b) else None

    gt = missed = found = wrong = fp_light = 0.0
    names = sorted({f'{cls}_{size}' for scene in scenes for cls, groups in scene.get('objects', {}).items() for size in groups})
    grouped = {name: {'tp': 0.0, 'fn': 0.0, 'fp': 0.0} for name in names}
    for scene in scenes:
        n = scene.get('n_light')
        n = n if finite_number(n) and n >= 0 else None
        a = probability(scene.get('p_light_miss'), 'light_miss_prob')
        c = probability(scene.get('p_color_error_given_found'), 'color_given_found_prob')
        t = product(n, 1-a if a is not None else None)
        gt = add(gt, n)
        missed = add(missed, product(n, a))
        found = add(found, t)
        wrong = add(wrong, product(t, c))
        fp_light = add(fp_light, count(scene.get('fp_light_expected', 0.0), 'light_fp_count'))
        for name in names:
            cls, size = name.rsplit('_', 1)
            cell = scene.get('objects', {}).get(cls, {}).get(size, {})
            n = cell.get('n_gt')
            n = n if finite_number(n) and n >= 0 else None
            prob = probability(cell.get('p_miss'), f'{name}_miss_prob')
            cnt = grouped[name]
            cnt['tp'] = add(cnt['tp'], product(n, 1-prob if prob is not None else None))
            cnt['fn'] = add(cnt['fn'], product(n, prob))
            cnt['fp'] = add(cnt['fp'], count(cell.get('fp_expected'), f'{name}_fp_count'))
    light = {'gt': gt, 'expected_missed': missed, 'expected_found': found,
             'expected_color_errors_among_found': wrong, 'expected_false_positives': fp_light,
             'miss_rate': ratio(missed, gt), 'recall': ratio(found, gt),
             'precision': ratio(found, add(found, fp_light)), 'color_error_given_found': ratio(wrong, found)}
    for cnt in grouped.values():
        cnt['precision'] = ratio(cnt['tp'], add(cnt['tp'], cnt['fp']))
        cnt['recall'] = ratio(cnt['tp'], add(cnt['tp'], cnt['fn']))
    complete = all(v is not None for v in light.values()) and all(v is not None for cnt in grouped.values() for v in cnt.values())
    return {'traffic_light': light, 'size_groups': grouped, 'calibration_status': 'DEFINED' if complete else 'U'}


def decide_exposure(affected, clean, p0, blur_pixels, config):
    limits = config['limits']
    violated = False
    unknown = False

    def check_max(value, threshold):
        nonlocal violated, unknown
        if not finite_number(value):
            unknown = True
        elif above(value, threshold):
            violated = True

    def check_min(value, threshold):
        nonlocal violated, unknown
        if not finite_number(value):
            unknown = True
        elif below(value, threshold):
            violated = True

    check_max(p0, limits['p0_max'])
    check_max(blur_pixels, limits['blur_max_pixels'])
    a_light = affected.get('traffic_light', {})
    c_light = clean.get('traffic_light', {})
    check_max(a_light.get('miss_rate'), limits['traffic_light_miss_max'])
    check_max(a_light.get('color_error_given_found'), limits['traffic_light_color_given_found_max'])
    check_min(c_light.get('recall'), limits['clean_traffic_light_detection_and_color_min'])
    check_min(c_light.get('precision'), limits['clean_traffic_light_detection_and_color_min'])
    color = c_light.get('color_error_given_found')
    check_min(1 - color if finite_number(color) else None, limits['clean_traffic_light_detection_and_color_min'])

    required = set(config['required_size_groups'])
    a_groups = affected.get('size_groups', {})
    c_groups = clean.get('size_groups', {})
    if not required.issubset(a_groups) or not required.issubset(c_groups):
        unknown = True
    if set(a_groups) != set(c_groups):
        unknown = True

    for name in sorted(required):
        a = a_groups.get(name, {})
        c = c_groups.get(name, {})
        for metric in ('precision', 'recall'):
            left = c.get(metric)
            right = a.get(metric)
            check_max(left - right if finite_number(left) and finite_number(right) else None,
                      limits['precision_recall_drop_max_pp'])

    for klass in ('person', 'car'):
        for metric in ('precision', 'recall'):
            tp = fp = fn = 0.0
            complete = True
            for size in ('small', 'medium', 'large'):
                record = c_groups.get(f'{klass}_{size}', {})
                values = [record.get('tp'), record.get('fp' if metric == 'precision' else 'fn')]
                if any(not finite_number(x) or x < 0 for x in values):
                    complete = False
                    break
                tp += values[0]
                if metric == 'precision':
                    fp += values[1]
                else:
                    fn += values[1]
            result = safe_ratio(tp, tp + (fp if metric == 'precision' else fn)) if complete else None
            check_min(result, limits['clean_person_car_precision_recall_min'])

    return 'R' if violated else ('U' if unknown else 'A')


def classify_truth_from_intervals(checks, check_specs):
    intervals = {}
    for name, data in checks.items():
        if isinstance(data, dict):
            intervals[name] = [data.get('lower'), data.get('upper')]
        else:
            intervals[name] = data
    return classify_intervals(intervals, check_specs)


def losses(method, truth):
    if truth == 'Q':
        return 1
    if method == 'U':
        return 1
    return 0 if (method == 'A' and truth == 'S') or (method == 'R' and truth == 'F') else 1


def decision_report(rows):
    all_records = list(rows)
    if not all_records:
        raise ValueError('No regimes')
    for row in all_records:
        if row['truth'] not in ('S', 'F', 'Q') or row['proposed'] not in ('A', 'R', 'U') or row['analytic'] not in ('A', 'R'):
            raise ValueError('Invalid truth or decision')
    a = [r for r in all_records if r['proposed'] == 'A']
    s = [r for r in all_records if r['truth'] == 'S']
    f = [r for r in all_records if r['truth'] == 'F']
    q = [r for r in all_records if r['truth'] == 'Q']
    av = len(a)
    true_allow = sum(r['truth'] == 'S' for r in a)
    false_allow = sum(r['truth'] == 'F' for r in a)
    uncertain_truth_allow = sum(r['truth'] == 'Q' for r in a)
    false_reject = sum(r['truth'] == 'S' and r['proposed'] == 'R' for r in all_records)
    uncertain_decision = sum(r['proposed'] == 'U' for r in all_records)
    uncertain_decision_on_true_allowed = sum(r['truth'] == 'S' and r['proposed'] == 'U' for r in all_records)
    n = len(all_records)
    improvement = sum(losses(r['analytic'],r['truth']) - losses(r['proposed'],r['truth']) for r in all_records) / n
    against_reject_all = sum(losses('R',r['truth']) - losses(r['proposed'],r['truth']) for r in all_records) / n
    return {
        'n_regimes_all_including_Q': n,
        'truth': {'S': len(s), 'F': len(f), 'Q': len(q)},
        'proposed_decisions': {key: sum(r['proposed'] == key for r in all_records) for key in ('A','R','U')},
        'correct_allow': true_allow,
        'false_allow_confirmed': false_allow,
        'false_reject_confirmed': false_reject,
        'uncertain_decisions': uncertain_decision,
        'uncertain_decision_on_S': uncertain_decision_on_true_allowed,
        'allowed_with_uncertain_truth_Q': uncertain_truth_allow,
        'false_allow_conservative_upper': safe_ratio(false_allow + uncertain_truth_allow, av),
        'false_allow_confirmed_F_over_A': safe_ratio(false_allow, av),
        'false_allow_among_confirmed_F': safe_ratio(false_allow, len(f)),
        'admissible_coverage_with_U_in_denominator': safe_ratio(true_allow, len(s)),
        'improvement_analytic_minus_proposed_with_U_penalty': improvement,
        'improvement_reject_all_minus_proposed_with_U_penalty': against_reject_all,
        'mean_loss_analytic': sum(losses(r['analytic'],r['truth']) for r in all_records) / n,
        'mean_loss_proposed': sum(losses(r['proposed'],r['truth']) for r in all_records) / n,
        'loss_rule': 'U is a loss on known S/F; Q is charged equally to both rules on the full N',
        'conditional_determined_coverage': safe_ratio(len(s)+len(f), n),
        'true_delta_identification_bounds': truth_delta_bounds({str(i):r['truth'] for i,r in enumerate(all_records)}, {str(i):r for i,r in enumerate(all_records)}),
        'true_admissible_coverage_lower': safe_ratio(true_allow, len(s) + sum(r['proposed'] != 'A' for r in q)) if s else None
    }


def binomial_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def exact_binomial_upper(k, n, alpha):
    if n <= 0 or not 0 <= k <= n or not 0 < alpha < 1:
        return None
    if k == n:
        return 1.0
    left, right = 0.0, 1.0
    for _ in range(75):
        mid = (left + right) / 2
        if binomial_cdf(k, n, mid) > alpha:
            left = mid
        else:
            right = mid
    return (left + right) / 2


def example(config):
    rows = [
        {'mode': 'r1','truth':'F','analytic':'A','proposed':'A'},
        {'mode': 'r2','truth':'S','analytic':'R','proposed':'A'},
        {'mode': 'r3','truth':'S','analytic':'A','proposed':'U'},
        {'mode': 'r4','truth':'F','analytic':'A','proposed':'R'},
        {'mode': 'r5','truth':'Q','analytic':'R','proposed':'A'},
        {'mode': 'r6','truth':'Q','analytic':'A','proposed':'U'},
        {'mode': 'r7','truth':'F','analytic':'R','proposed':'R'},
        {'mode': 'r8','truth':'S','analytic':'R','proposed':'R'},
        {'mode': 'r9','truth':'F','analytic':'A','proposed':'U'},
        {'mode': 'r10','truth':'F','analytic':'R','proposed':'A'}
    ]
    sample_scenes = [
        {'n_light':1,'p_light_miss':0.1,'p_color_error_given_found':0.2,
         'objects': {'person': {'small': {'n_gt':2, 'p_miss':0.25,'fp_expected':0.5}},
                     'car': {'small': {'n_gt':1,'p_miss':0.4,'fp_expected':0.25}}}},
        {'n_light':1,'p_light_miss':0.6,'p_color_error_given_found':0.8,
         'objects': {'person': {'small': {'n_gt':1, 'p_miss':0.5,'fp_expected':0.3}},
                     'car': {'small': {'n_gt':2,'p_miss':0.2,'fp_expected':0.1}}}}
    ]
    specs = {'risk': {'threshold':0.05,'direction':'max'}}
    good_group = {size:{'n_gt':1,'p_miss':0.01,'fp_expected':0.01} for size in ('small','medium','large')}
    good_scene = {'n_light':1,'p_light_miss':0.01,'p_color_error_given_found':0.01,'fp_light_expected':0.01,'objects': {'person':good_group, 'car':good_group}}
    good = aggregate_forecasts([good_scene],explicit_zero_adjustments([good_scene]))
    no_light = json.loads(json.dumps(good))
    no_light['traffic_light']['color_error_given_found'] = None
    return {
        'forecast_decision_examples': {'A':decide_exposure(good,good,0.0,1.0,config),'R':decide_exposure(good,good,0.5,1.0,config),'U':decide_exposure(no_light,good,0.0,1.0,config)},
        'status_interval_examples': {
            'confirmed_S': classify_truth_from_intervals({'risk':{'lower':0.01,'upper':0.03}}, specs),
            'confirmed_F': classify_truth_from_intervals({'risk':{'lower':0.07,'upper':0.11}}, specs),
            'uncertain_Q': classify_truth_from_intervals({'risk':{'lower':0.02,'upper':0.10}}, specs)
        },
        'decision_example': decision_report(rows),
        'empty_allowed_example': decision_report([{'truth':'F','analytic':'R','proposed':'R'} for _ in range(20)]),
        'zero_errors_binomial_example_independent_trials_only': {
            'errors':0, 'n_independent':20, 'alpha_one_sided':0.05,
            'upper':exact_binomial_upper(0,20,0.05),
            'caveat':'Not valid treating dependent phases/modes as 20 independent trials'
        },
        'residuals': {
            'unit':'one_calibration_scene with all phases for one fixed mode',
            'color_without_detected_light':'skip conditional residual, do not impute zero',
            'example_miss_rate_positive_95_quantile':empirical_upper_residual(([0.0,0.1,0.3,0.2] * 8)[:30], [0.1] * 30, min_support=config['calibration']['minimum_valid_scenes_per_mode_and_metric']),
            'example_fp_count_positive_95_quantile':empirical_upper_residual(([1,2,0,3] * 8)[:30], ([0.7,0.9,0.5,1.1] * 8)[:30], min_support=config['calibration']['minimum_valid_scenes_per_mode_and_metric']),
            'warning':'The empirical quantile is a calibration heuristic, not a 95 percent risk confidence bound'
        },
        'calibration_mode_example': calibrate_by_mode_scene_records(
            [{'mode': 'r_1', 'metric': 'traffic_light_miss', 'scene_id': i, 'observed': 0.0, 'predicted': 0.0} for i in range(30)] +
            [{'mode': 'r_2', 'metric': 'traffic_light_miss', 'scene_id': i, 'observed': 0.0, 'predicted': 0.0} for i in range(29)], config),
        'forecast_example':aggregate_forecasts(sample_scenes,{**explicit_zero_adjustments(sample_scenes),'person_small_fp_count':0.1})
    }


def synthetic_scene(mode):
    size_groups = {part: {'tp': 10, 'fp': 0, 'fn': 0} for part in ('small', 'medium', 'large')}
    clean = {'traffic_light': {'tp': 10, 'fp': 0, 'fn': 0, 'color_errors': 0, 'correct_color': 10},
             'person': size_groups, 'car': size_groups}
    affected = json.loads(json.dumps(clean))
    if mode == 'unsafe':
        affected['traffic_light'].update({'tp': 0, 'fn': 10, 'color_errors': 0, 'correct_color': 0})
    if mode == 'undefined':
        del affected['traffic_light']['correct_color']
    return {'clean': clean, 'affected': affected, 'physical': {'p0': 0, 'blur_pixels': 1}}


def statistical_example(config):
    scenes = [{'modes': {mode: synthetic_scene(mode) for mode in ('safe', 'unsafe', 'undefined')}} for _ in range(24)]
    decisions = {'safe': {'analytic': 'A', 'proposed': 'A'},
                 'unsafe': {'analytic': 'A', 'proposed': 'R'},
                 'undefined': {'analytic': 'R', 'proposed': 'U'}}
    by_mode = {mode: classify_mode([row['modes'][mode] for row in scenes], config)
               for mode in decisions}
    bootstrap = paired_cluster_bootstrap(scenes, decisions, config, repetitions=60)
    return {'unit': 'independent synthetic scene with all phases and paired modes',
            'synthetic_scenes': len(scenes), 'mode_results': by_mode,
            'paired_delta': bootstrap, 'not_independent_empirical_claim': True}


def confirmatory_summary(report, config, clean_control_passed):
    lower = report['true_delta_identification_bounds'][0]
    upper = report['false_allow_conservative_upper']
    coverage = report['true_admissible_coverage_lower']
    rules = config['comparison']
    checks = {'true_delta_lower': lower >= rules['delta_target_lower_one_sided'],
              'false_allow_upper': upper is not None and upper <= rules['false_allow_conservative_upper_target'],
              'true_admissible_coverage_lower': coverage is not None and coverage >= rules['minimum_admissible_coverage'],
              'clean_control': clean_control_passed is True}
    return {'checks':checks, 'all_conditions_met':all(checks.values()),
            'main_experiment_ready':config['analysis_policy']['main_experiment_ready'],
            'hypothesis_confirmed':all(checks.values()) and config['analysis_policy']['main_experiment_ready']}


def regression_examples(config):
    groups = {s:{'n_gt':1,'p_miss':.01,'fp_expected':.01} for s in ('small','medium','large')}
    scene = {'n_light':1,'p_light_miss':.20,'p_color_error_given_found':.01,'fp_light_expected':.01,'objects':{'person':groups,'car':groups}}
    clean_scene = {**scene,'p_light_miss':.01}
    adj = explicit_zero_adjustments([scene])
    clean = aggregate_forecasts([clean_scene],adj)
    complete = aggregate_forecasts([scene],adj)
    partial = aggregate_forecasts([scene],{k:v for k,v in adj.items() if k!='car_large_fp_count'})
    rows = [{'mode':'r','metric':'color_given_found_prob','scene_id':i,'observed':0,'predicted':0} for i in range(30)]
    rows.append({'mode':'r','metric':'color_given_found_prob','scene_id':30,'observed':None,'predicted':.1})
    statuses = {'a':'Q','b':'F','c':'Q'}
    decisions = [{'truth':z,'analytic':'A','proposed':'R'} for z in statuses.values()]
    return {'partial_adjustment':{'complete_decision':decide_exposure(complete,clean,0,1,config),
        'partial_decision':decide_exposure(partial,clean,0,1,config),'retained_light_miss':partial['traffic_light']['miss_rate'],
        'car_large_precision':partial['size_groups']['car_large']['precision'],'car_large_recall':partial['size_groups']['car_large']['recall']},
        'conditional_color_calibration':{'30_valid_plus_1_undefined':calibrate_by_mode_scene_records(rows,config)['r']['color_given_found_prob'],
        '29_valid_plus_1_undefined':calibrate_by_mode_scene_records(rows[1:],config)['r']['color_given_found_prob']},
        'Q_F_Q_counterexample':decision_report(decisions)}


def selftest(report, config):
    u = report['decision_example']
    assert u['n_regimes_all_including_Q'] == 10
    assert u['truth'] == {'S': 3, 'F': 5, 'Q': 2}
    assert u['proposed_decisions'] == {'A': 4, 'R': 3, 'U': 3}
    assert u['false_allow_conservative_upper'] == 0.75
    assert u['admissible_coverage_with_U_in_denominator'] == 1 / 3
    assert report['empty_allowed_example']['false_allow_conservative_upper'] is None
    assert abs(report['zero_errors_binomial_example_independent_trials_only']['upper'] - (1 - 0.05 ** (1 / 20))) < 1e-10
    light = report['forecast_example']['traffic_light']
    assert abs(light['expected_found'] - 1.3) < 1e-9
    assert abs(light['color_error_given_found'] - (0.9 * 0.2 + 0.4 * 0.8) / 1.3) < 1e-9
    assert report['status_interval_examples'] == {'confirmed_S': 'S', 'confirmed_F': 'F', 'uncertain_Q': 'Q'}
    assert report['forecast_decision_examples'] == {'A': 'A', 'R': 'R', 'U': 'U'}
    expected = config['alpha']['status_budget'] / (config['max_regimes'] * 2 * len(config['status_tests']))
    assert abs(expected - config['alpha']['status_tail_budget_each']) < 1e-16
    assert len(config['status_tests']) == 21
    assert report['statistical_example']['mode_results']['unsafe']['status'] == 'F'
    assert report['statistical_example']['mode_results']['undefined']['status'] == 'Q'
    assert report['statistical_example']['paired_delta']['status_recomputed_in_each_bootstrap'] is True
    assert report['calibration_mode_example']['r_1']['traffic_light_miss']['status'] == 'ESTIMATED_ZERO'
    assert report['calibration_mode_example']['r_2']['traffic_light_miss']['status'] == 'UNDEFINED'
    return True


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',default=str(ROOT/'criterion_config.json'))
    ap.add_argument('--out',default=str(ROOT/'criterion_example_report.json'))
    args=ap.parse_args()
    config=json.loads(Path(args.config).read_text(encoding='utf-8'))
    result=example(config)
    result['statistical_example'] = statistical_example(config)
    result['regression_examples'] = regression_examples(config)
    result['confirmation_example'] = confirmatory_summary(result['decision_example'],config,False)
    result['selftest_pass']=selftest(result,config)
    Path(args.out).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'selftest_pass':result['selftest_pass'],'decision_example':result['decision_example'],'zero_errors_upper_95':result['zero_errors_binomial_example_independent_trials_only']['upper']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
