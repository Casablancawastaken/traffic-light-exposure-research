import argparse
import json
import time
from pathlib import Path

import run_controlled_tuning as tuning

ROOT = Path(__file__).resolve().parent
SOURCES = ('full', 'tiles', 'merged')
THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
RESOLUTIONS = (960, 1280)


def class_predictions(predictions, klass, threshold, k=3):
    p = [x for x in predictions if x['class'] == klass and x['score'] >= threshold]
    return sorted(p, key=lambda x: (-x['score'], tuple(x['box'])))[:k]


def merge_by_class(predictions):
    return [p for c in tuning.CLASSES for p in tuning.core.nms([x for x in predictions if x['class'] == c], 0.55)]


def predict(model, image, imgsz):
    core = tuning.core
    kw = dict(imgsz=imgsz, conf=0.05, iou=0.70, classes=list(core.CLASS_IDS), verbose=False, device='cpu')
    full = core.predictions_from_ultralytics(model.predict(image, **kw)[0], model)
    windows = core.tile_regions(image.shape[1], image.shape[0])
    crops = [image[y1:y2, x1:x2] for x1, y1, x2, y2 in windows]
    tiled = []
    for result, (x1, y1, _, _) in zip(model.predict(crops, **kw), windows):
        tiled.extend(core.predictions_from_ultralytics(result, model, x1, y1))
    return {'full': full, 'tiles': merge_by_class(tiled), 'merged': merge_by_class(full + tiled)}


def summarize(acc, cfg):
    rows = []
    for (imgsz, source, conf), counts in acc.items():
        for row in tuning.table(counts, 'top3_per_class'):
            rows.append({'imgsz': imgsz, 'source': source, 'conf': conf, **row})
    choices = {}
    for klass in tuning.CLASSES:
        candidates = []
        for (imgsz, source, conf), counts in acc.items():
            c = tuning.metrics(tuning.totals(counts)[klass]); p, r = c['precision'], c['recall']
            threshold = cfg['clean_min'][klass]
            groups = {s: tuning.metrics(counts[klass][s]) for s in tuning.SIZES}
            complete = all(v['precision'] is not None and v['recall'] is not None for v in groups.values())
            color_den = c['color_error_denominator']
            color = c['correct_color']/color_den if color_den else None
            values = [p, r] + ([color] if klass == 'traffic light' else [])
            passed = complete and all(v is not None and v >= threshold for v in values)
            deficit = sum(max(0., threshold-(v if v is not None else 0.)) for v in values)
            f1 = 2*p*r/(p+r) if p is not None and r is not None and p+r else 0.
            min_group_recall = min(v['recall'] or 0. for v in groups.values())
            candidates.append({'imgsz': imgsz, 'source': source, 'conf': conf, 'pass': passed,
                'threshold': threshold, 'complete_size_groups': complete, 'color_accuracy': color,
                'minimum_deficit': deficit, 'f1': f1, 'min_group_recall': min_group_recall, **c, 'groups': groups})
        candidates.sort(key=lambda x: (not x['pass'], not x['complete_size_groups'], x['minimum_deficit'], -x['min_group_recall'], -x['f1'], x['imgsz'], x['source'], x['conf']))
        choices[klass] = {'passing_candidates': sum(x['pass'] for x in candidates), 'best_diagnostic': candidates[0], 'all_candidates': candidates}
    return rows, choices


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--baseline', type=Path, default=ROOT/'outputs_controlled_tuning')
    p.add_argument('--output', type=Path, default=ROOT/'outputs_controlled_diagnostic')
    args = p.parse_args()
    cfg = json.loads(tuning.CFG.read_text(encoding='utf-8'))
    manifest_path = args.baseline/'source_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    original = json.loads((args.baseline/'clean_report.json').read_text(encoding='utf-8'))
    for path, key in ((manifest_path, 'source_manifest_sha256'), (tuning.CFG, 'design_sha256'), (args.weights, 'weights_sha256')):
        if tuning.core.checksum(path) != original[key]:
            raise ValueError(f'Baseline checksum mismatch: {path}')
    if len(manifest['scenes']) != 45 or original['scenes'] != 45:
        raise ValueError('Expected the original 45 tuning scenes')
    baseline_rows = {r['id']:r for r in original['scene_rows']}
    args.output.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    acc = {(i,s,t): tuning.empty_counts() for i in RESOLUTIONS for s in SOURCES for t in THRESHOLDS}
    predictions = []
    started = time.perf_counter()
    for ix, row in enumerate(manifest['scenes'], 1):
        scene = tuning.make_scene(row, args.source_root, cfg)
        image, gt, _ = tuning.render(scene, affected=False)
        if gt != baseline_rows[row['id']]['gt']:
            raise ValueError(f'GT differs from the original experiment: {row["id"]}')
        entry = {'id':row['id'], 'gt':gt, 'predictions':{}}
        for imgsz in RESOLUTIONS:
            sources = predict(model, image, imgsz)
            entry['predictions'][str(imgsz)] = sources
            for source, pred in sources.items():
                for conf in THRESHOLDS:
                    limited = [x for c in tuning.CLASSES for x in class_predictions(pred, c, conf)]
                    counts, _ = tuning.evaluate(image, gt, limited)
                    tuning.add(acc[imgsz, source, conf], counts)
        predictions.append(entry)
        print(f'{ix}/45 {row["id"]}', flush=True)
    rows, choices = summarize(acc, cfg)
    tuning.csv_write(args.output/'metrics.csv', rows)
    tuning.dump(args.output/'predictions.json', predictions)
    report = {'scope':'TUNING_ONLY; same 45 scenes; selection on tuning data, not independent evidence',
        'status':'TUNING_CANDIDATES_PASS_POINT_MINIMA' if all(x['passing_candidates'] for x in choices.values()) else 'TUNING_CANDIDATES_NOT_PASSED',
        'scenes':len(predictions), 'elapsed_seconds':time.perf_counter()-started,
        'baseline_manifest_sha256':original['source_manifest_sha256'], 'weights_sha256':original['weights_sha256'],
        'resolutions':RESOLUTIONS, 'sources':SOURCES, 'thresholds':THRESHOLDS,
        'top_k_per_class':3, 'iou_match':0.5, 'nms_iou':0.70, 'merge_nms_iou':0.55,
        'selection':'point minima, nonempty size group denominators, minimum deficit, worst group recall, F1; deterministic tie break; no GT filtering of predictions', 'classes':choices}
    tuning.dump(args.output/'report.json', report)
    print(json.dumps({**{k:v for k,v in report.items() if k!='classes'}, 'classes':{c:{k:v for k,v in x.items() if k!='all_candidates'} for c,x in choices.items()}}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
