import math
import random
import json
from collections import Counter
from functools import lru_cache
from statistics import fmean


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def above(value, threshold, tol=1e-12):
    return value > threshold + tol


def below(value, threshold, tol=1e-12):
    return value < threshold - tol


def exact_zero_upper(n, alpha):
    if not isinstance(n, int) or n < 1 or not finite_number(alpha) or not 0 < alpha < 1:
        return None
    return -math.expm1(math.log(alpha) / n)


@lru_cache(maxsize=65536)
def bounded_kl_interval(n, avg, cap, alpha):
    x = avg / cap
    cutoff = math.log(2 / alpha) / n

    def kl(q):
        if q <= 0:
            return 0 if x == 0 else math.inf
        if q >= 1:
            return 0 if x == 1 else math.inf
        return (x * math.log(x/q) if x else 0) + ((1-x)*math.log((1-x)/(1-q)) if x < 1 else 0)

    if x == 0:
        return (0.0, cap * exact_zero_upper(n, alpha/2))
    if x == 1:
        return (cap*(1-exact_zero_upper(n, alpha/2)), cap)
    lo, hi = 0.0, x
    for _ in range(48):
        mid = (lo+hi)/2
        if kl(mid) > cutoff:
            lo = mid
        else:
            hi = mid
    lower = lo * cap
    lo, hi = x, 1.0
    for _ in range(48):
        mid = (lo+hi)/2
        if kl(mid) > cutoff:
            hi = mid
        else:
            lo = mid
    return (lower, hi*cap)


def mean_interval(values, cap, alpha, weights=None):
    weights = [1]*len(values) if weights is None else weights
    if not values or not finite_number(cap) or cap <= 0 or not finite_number(alpha) or not 0 < alpha < 1:
        return None
    if any(not finite_number(value) or value < 0 or value > cap for value in values):
        return None
    n = sum(weights)
    if n <= 0:
        return None
    avg = math.fsum(v*w for v,w in zip(values,weights))/n
    return bounded_kl_interval(n, avg, cap, alpha)


def counter_for_scene(row, variant, klass, size, key):
    branch = row.get(variant)
    if not isinstance(branch, dict) or klass not in branch:
        return None
    data = branch[klass]
    if klass in ('person', 'car'):
        if size == 'all':
            if not isinstance(data, dict) or any(x not in data for x in ('small', 'medium', 'large')):
                return None
            values = [data[part].get(key) for part in ('small', 'medium', 'large')]
            return sum(values) if all(finite_number(x) and x >= 0 for x in values) else None
        data = data.get(size)
    value = data.get(key) if isinstance(data, dict) else None
    return value if finite_number(value) and value >= 0 else None


def counter_limit(config, klass, size, key):
    caps = config['statistical_contract']['max_scene_counts']
    if klass in ('person', 'car') and size == 'all':
        return 3 * caps[key]
    return caps[key]


def ratio_bounds(scene_rows, variant, klass, size, numerator, second, alpha, config, weights=None):
    if not scene_rows:
        return None
    weights = [1]*len(scene_rows) if weights is None else weights
    xs = [counter_for_scene(row, variant, klass, size, numerator) for row in scene_rows]
    ys = [counter_for_scene(row, variant, klass, size, second) for row in scene_rows]
    if any(x is None for x in xs + ys) or sum((x+y)*w for x,y,w in zip(xs,ys,weights)) == 0:
        return None
    xcap = counter_limit(config, klass, size, numerator)
    ycap = counter_limit(config, klass, size, second)
    xi = mean_interval(xs, xcap, alpha / 2, weights)
    yi = mean_interval(ys, ycap, alpha / 2, weights)
    if xi is None or yi is None:
        return None
    low = xi[0] / (xi[0] + yi[1]) if xi[0] + yi[1] > 0 else 0.0
    high = xi[1] / (xi[1] + yi[0]) if xi[1] + yi[0] > 0 else 1.0
    return [max(0.0, low), min(1.0, high)]


def color_bounds(scene_rows, variant, alpha, config, weights=None):
    return ratio_bounds(scene_rows, variant, 'traffic_light', 'all', 'color_errors', 'correct_color', alpha, config, weights)


def paired_drop_bounds(rows, klass, size, second, alpha, config, weights=None):
    # Each construction receives half of the metric budget; their intersection is valid by union bound.
    marginal_c = ratio_bounds(rows, 'clean', klass, size, 'tp', second, alpha/4, config, weights)
    marginal_a = ratio_bounds(rows, 'affected', klass, size, 'tp', second, alpha/4, config, weights)
    if marginal_c is None or marginal_a is None:
        return None
    marginal = [marginal_c[0]-marginal_a[1], marginal_c[1]-marginal_a[0]]
    x_c = [counter_for_scene(r, 'clean', klass, size, 'tp') for r in rows]
    x_a = [counter_for_scene(r, 'affected', klass, size, 'tp') for r in rows]
    e_c = [counter_for_scene(r, 'clean', klass, size, second) for r in rows]
    e_a = [counter_for_scene(r, 'affected', klass, size, second) for r in rows]
    if any(v is None for v in x_c+x_a+e_c+e_a):
        return None
    tc = counter_limit(config, klass, size, 'tp')
    ec = counter_limit(config, klass, size, second)
    dc = [x+y for x,y in zip(x_c,e_c)]
    da = [x+y for x,y in zip(x_a,e_a)]
    # Drop = (E(e_a-e_c) + q_c E(d_c-d_a)) / E(d_a), q_c=E(e_c)/E(d_c).
    # Six mean intervals and one ratio interval, split the remaining alpha equally into seven parts.
    part = alpha/14
    def signed(a,b,cap):
        v = [x-y for x,y in zip(a,b)]
        plus = mean_interval([max(0,x) for x in v],cap,part,weights)
        minus = mean_interval([max(0,-x) for x in v],cap,part,weights)
        return [plus[0]-minus[1],plus[1]-minus[0]] if plus and minus else None
    diff_e = signed(e_a,e_c,ec)
    diff_d = signed(dc,da,tc+ec)
    denom = mean_interval(da,tc+ec,part,weights)
    q_c = ratio_bounds(rows,'clean',klass,size,second,'tp',part,config,weights)
    if not diff_e or not diff_d or not denom or not q_c or denom[0] <= 0:
        return marginal
    products = [x*y for x in q_c for y in diff_d]
    num = [diff_e[0]+min(products), diff_e[1]+max(products)]
    vals = [x/y for x in num for y in denom]
    paired = [max(-1,min(vals)), min(1,max(vals))]
    result = [max(marginal[0],paired[0]),min(marginal[1],paired[1])]
    return result if result[0] <= result[1] else None


def interval_for_test(rows, name, alpha, config, weights=None):
    if name == 'traffic_light_miss':
        return ratio_bounds(rows, 'affected', 'traffic_light', 'all', 'fn', 'tp', alpha, config, weights)
    if name == 'traffic_light_color_error_given_detected':
        return color_bounds(rows, 'affected', alpha, config, weights)
    if name.startswith('clean_'):
        suffix = name[6:]
        for klass in ('traffic_light', 'person', 'car'):
            if suffix.startswith(klass + '_'):
                metric = suffix[len(klass) + 1:]
                if metric == 'precision_abs':
                    return ratio_bounds(rows, 'clean', klass, 'all', 'tp', 'fp', alpha, config, weights)
                if metric == 'recall_abs':
                    return ratio_bounds(rows, 'clean', klass, 'all', 'tp', 'fn', alpha, config, weights)
                if metric == 'color_abs' and klass == 'traffic_light':
                    interval = color_bounds(rows, 'clean', alpha, config, weights)
                    return [1 - interval[1], 1 - interval[0]] if interval is not None else None
    for klass in ('person', 'car'):
        if name.startswith(klass + '_'):
            for size in ('small', 'medium', 'large'):
                prefix = f'{klass}_{size}_'
                if name.startswith(prefix):
                    metric = name[len(prefix):]
                    pair = {'precision_drop': ('tp', 'fp'), 'recall_drop': ('tp', 'fn')}.get(metric)
                    if pair is None:
                        return None
                    return paired_drop_bounds(rows,klass,size,pair[1],alpha,config,weights)
    return None


def test_specs(config):
    limits = config['limits']
    specs = {}
    for name in config['status_tests']:
        if name == 'traffic_light_miss':
            specs[name] = {'direction': 'max', 'threshold': limits['traffic_light_miss_max']}
        elif name == 'traffic_light_color_error_given_detected':
            specs[name] = {'direction': 'max', 'threshold': limits['traffic_light_color_given_found_max']}
        elif name.endswith('_drop'):
            specs[name] = {'direction': 'max', 'threshold': limits['precision_recall_drop_max_pp']}
        elif name.startswith('clean_traffic_light_'):
            specs[name] = {'direction': 'min', 'threshold': limits['clean_traffic_light_detection_and_color_min']}
        elif name.startswith('clean_'):
            specs[name] = {'direction': 'min', 'threshold': limits['clean_person_car_precision_recall_min']}
        else:
            raise ValueError(name)
    return specs


def classify_intervals(checks, specs):
    violated = False
    unknown = set(checks) != set(specs)
    for name, spec in specs.items():
        interval = checks.get(name)
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            unknown = True
            continue
        low, high = interval
        if not finite_number(low) or not finite_number(high) or low > high or not finite_number(spec['threshold']):
            unknown = True
            continue
        cutoff = spec['threshold']
        if spec['direction'] == 'max':
            if above(low, cutoff):
                violated = True
            elif above(high, cutoff):
                unknown = True
        elif spec['direction'] == 'min':
            if below(high, cutoff):
                violated = True
            elif below(low, cutoff):
                unknown = True
        else:
            raise ValueError(spec['direction'])
    return 'F' if violated else ('Q' if unknown else 'S')


def classify_mode(scene_rows, config, weights=None):
    if weights is not None:
        if len(weights) != len(scene_rows) or any(not isinstance(w,int) or w<0 for w in weights):
            raise ValueError("Invalid scene multiplicities")
        pairs = [(r,w) for r,w in zip(scene_rows,weights) if w]
        scene_rows = [r for r,w in pairs]
        weights = [w for r,w in pairs]
    alpha = config['alpha']['status_tail_budget_each']
    specs = test_specs(config)
    checks = {name: interval_for_test(scene_rows, name, alpha, config, weights) for name in specs}
    status = classify_intervals(checks, specs)
    violated = status == 'F'
    unknown = status == 'Q'
    for row in scene_rows:
        physical = row.get('physical')
        if not isinstance(physical, dict):
            unknown = True
            continue
        for key, bound in (('p0', config['limits']['p0_max']), ('blur_pixels', config['limits']['blur_max_pixels'])):
            value = physical.get(key)
            if not finite_number(value):
                unknown = True
            elif above(value, bound):
                violated = True
    status = 'F' if violated else ('Q' if unknown else 'S')
    return {'status': status, 'intervals': {name: {'lower': value[0], 'upper': value[1]} if value else None for name, value in checks.items()}}


def loss(decision, status):
    if status == 'Q' or decision == 'U':
        return 1
    return 0 if (decision == 'A' and status == 'S') or (decision == 'R' and status == 'F') else 1


def delta_from_statuses(statuses, decisions):
    if not statuses or set(statuses) != set(decisions):
        return None
    return sum(loss(decisions[k]['analytic'], statuses[k]) - loss(decisions[k]['proposed'], statuses[k]) for k in statuses) / len(statuses)


def percentile(values, q):
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))]


def truth_delta_bounds(statuses, decisions):
    if not statuses or set(statuses) != set(decisions):
        return None
    lower = upper = 0
    for mode, status in statuses.items():
        d = decisions[mode]
        possible = ('S','F') if status == 'Q' else (status,)
        values = [loss(d['analytic'],z)-loss(d['proposed'],z) for z in possible]
        lower += min(values)
        upper += max(values)
    return [lower/len(statuses),upper/len(statuses)]


def paired_cluster_bootstrap(scene_rows, decisions, config, repetitions=None, seed=20261120, weights=None):
    if not scene_rows or not decisions:
        return {'point': None, 'lower': None, 'status': 'INSUFFICIENT'}
    if any(set(row['modes']) != set(decisions) for row in scene_rows):
        return {'point': None, 'lower': None, 'status': 'INCOMPLETE_MODES'}
    if weights is None:
        # Compress identical complete scene records; multiplicities preserve the empirical distribution.
        buckets = {}
        for row in scene_rows:
            key = json.dumps(row, sort_keys=True)
            if key not in buckets:
                buckets[key] = [row,0]
            buckets[key][1] += 1
        scene_rows = [x[0] for x in buckets.values()]
        weights = [x[1] for x in buckets.values()]
    b = repetitions or config['statistical_contract']['bootstrap_repetitions']
    n = sum(weights)
    def statuses_for(w):
        return {mode: classify_mode([row['modes'][mode] for row in scene_rows],config,w)['status'] for mode in decisions}
    statuses = statuses_for(weights)
    point = delta_from_statuses(statuses, decisions)
    rng = random.Random(seed)
    draws = []
    worst_draws = []
    patterns = Counter()
    changed = 0
    for _ in range(b):
        sampled = Counter(rng.choices(range(len(scene_rows)),weights=weights,k=n))
        new = statuses_for([sampled[i] for i in range(len(scene_rows))])
        changed += new != statuses
        patterns['/'.join(new[k] for k in decisions)] += 1
        draws.append(delta_from_statuses(new, decisions))
        worst_draws.append(truth_delta_bounds(new,decisions)[0])
    q = config['alpha']['paired_improvement_budget']
    return {'point': point, 'lower': percentile(draws,q), 'alpha': q, 'replicates': b, 'statuses': statuses,
            'true_delta_identification_bounds': truth_delta_bounds(statuses,decisions),
            'bootstrap_worst_case_lower_diagnostic': percentile(worst_draws,q),
            'status_changed_replicates': changed, 'status_patterns': dict(patterns),
            'status_recomputed_in_each_bootstrap': True,
            'interpretation': 'Bootstrap diagnostic only. Confirmatory true-delta bound is the worst completion of Q on the original simultaneous status coverage event.'}
