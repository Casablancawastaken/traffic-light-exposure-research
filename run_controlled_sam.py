import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import run_controlled_tuning as tuning
import diagnose_controlled_pipeline as diagnostic

ROOT = Path(__file__).resolve().parent
CORE = tuning.core


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_mask(row, klass, record, directory, source_shape):
    src = row['sources'][klass]
    if record['id'] != row['id'] or record['klass'] != klass or record['source_image'] != src['image'] or record['source_image_sha256'] != src['image_sha256'] or record['source_box'] != src['box'] or record['size_group'] != row['groups'][klass]:
        raise ValueError(f'Mask source mismatch: {row["id"]} {klass}')
    path = directory / 'masks' / f'{row["id"]}_{klass}.png'
    if CORE.checksum(path) != record['mask_sha256']:
        raise ValueError(f'Mask checksum mismatch: {path}')
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.shape != source_shape or list(mask.shape) != record['mask_shape'] or not np.isin(mask, [0, 255]).all():
        raise ValueError(f'Invalid binary mask: {path}')
    return mask.astype(np.float32)/255


def make_scene(row, source_root, cfg, records, mask_root):
    bg = tuning.read_source(row['sources']['background'], source_root)
    base = CORE.linearize(cv2.resize(bg, (640, 640), interpolation=cv2.INTER_AREA))
    layers = []
    for klass, center in [('person', (140, 455)), ('car', (452, 445)), ('traffic light', (500, 155))]:
        size = row['groups'][klass]
        j = tuning.SIZES.index(size)
        area = cfg['target_areas_px2'][j]
        if klass == 'traffic light':
            rgb, alpha, box, emission = tuning.light_patch(area, row['color'], center)
        else:
            src = row['sources'][klass]
            im = tuning.read_source(src, source_root)
            x1, y1, x2, y2 = [int(round(v)) for v in src['box']]
            crop = im[y1:y2, x1:x2].copy()
            mask = load_mask(row, klass, records[row['id'], klass], mask_root, crop.shape[:2])
            rgb, _, box, emission = tuning.patch_object(im, src['box'], area, center)
            h, w = rgb.shape[:2]
            interpolation = cv2.INTER_AREA if w < crop.shape[1] or h < crop.shape[0] else cv2.INTER_LINEAR
            alpha = np.clip(cv2.resize(mask, (w, h), interpolation=interpolation), 0, 1).astype(np.float32)
            premul = cv2.resize(CORE.linearize(crop)*mask[..., None], (w, h), interpolation=interpolation)
            rgb = np.clip(np.divide(premul, alpha[..., None], out=np.zeros_like(premul), where=alpha[..., None]>1e-6), 0, 1)
        if tuning.size_group(box) != size:
            raise ValueError(f'Size group changed: {row["id"]} {klass}')
        layers.append({'class':klass, 'size':size, 'box':box, 'color':row['color'] if klass=='traffic light' else None, 'depth':cfg['depth_m'][j], 'rgb':rgb, 'alpha':alpha, 'emission':emission})
    for i, a in enumerate(layers):
        for b in layers[i+1:]:
            if tuning.overlap(a['box'], b['box'])>0:
                raise ValueError(f'Overlapping GT: {row["id"]}')
    return base, layers


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--masks', type=Path, default=ROOT/'outputs_controlled_sam_full')
    p.add_argument('--baseline', type=Path, default=ROOT/'outputs_controlled_masks')
    p.add_argument('--output', type=Path, default=ROOT/'outputs_controlled_sam_clean')
    args = p.parse_args()
    cfg = load_json(tuning.CFG)
    source_path = args.baseline/'source_manifest.json'
    manifest = load_json(source_path)
    baseline = load_json(args.baseline/'report.json')
    mask_report = load_json(args.masks/'report.json')
    mask_manifest = load_json(args.masks/'mask_manifest.json')
    for path, key in [(source_path, 'source_manifest_sha256'), (args.weights, 'weights_sha256'), (tuning.CFG, 'design_sha256')]:
        if CORE.checksum(path) != baseline[key]:
            raise ValueError(f'Baseline checksum mismatch: {path}')
    if mask_report['baseline_manifest_sha256'] != CORE.checksum(source_path):
        raise ValueError('Mask manifest uses different source scenes')
    ids = [row['id'] for row in manifest['scenes']]
    records = {(r['id'], r['klass']):r for r in mask_manifest}
    if len(ids) != 45 or mask_report['scene_ids'] != ids or mask_report['masks'] != 90 or len(mask_manifest) != 90 or set(records) != {(i,c) for i in ids for c in ('person','car')}:
        raise ValueError('Expected all 90 masks of the 45 tuning scenes')
    old_gt = {r['id']:r['gt'] for r in load_json(args.baseline/'predictions.json')}
    if (args.output/'report.json').exists():
        raise FileExistsError('Completed output exists; specify another --output')
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    examples = out/'examples'
    examples.mkdir(exist_ok=True)
    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    acc = {(i,s,t):tuning.empty_counts() for i in diagnostic.RESOLUTIONS for s in diagnostic.SOURCES for t in diagnostic.THRESHOLDS}
    entries = []
    start = time.perf_counter()
    for i, row in enumerate(manifest['scenes'], 1):
        scene = make_scene(row, args.source_root, cfg, records, args.masks)
        image, gt, _ = tuning.render(scene, affected=False)
        if gt != old_gt[row['id']]:
            raise ValueError(f'GT differs from the preceding masked experiment: {row["id"]}')
        if not cv2.imwrite(str(examples/f'{row["id"]}_clean.png'), image):
            raise IOError('Cannot save image')
        entry = {'id':row['id'], 'gt':gt, 'mask_audit':{c:records[row['id'],c] for c in ('person','car')}, 'predictions':{}}
        for imgsz in diagnostic.RESOLUTIONS:
            sources = diagnostic.predict(model, image, imgsz)
            entry['predictions'][str(imgsz)] = sources
            for source, pred in sources.items():
                for conf in diagnostic.THRESHOLDS:
                    limited = [x for c in tuning.CLASSES for x in diagnostic.class_predictions(pred, c, conf)]
                    counts, _ = tuning.evaluate(image, gt, limited)
                    tuning.add(acc[imgsz,source,conf], counts)
        entries.append(entry)
        print(f'{i}/45 {row["id"]}', flush=True)
    rows, choices = diagnostic.summarize(acc, cfg)
    tuning.csv_write(out/'metrics.csv', rows)
    tuning.dump(out/'predictions.json', entries)
    raw_total = tuning.empty_counts()
    cap_total = tuning.empty_counts()
    selected = []
    for row in entries:
        image = cv2.imread(str(examples/f'{row["id"]}_clean.png'))
        raw, limited = [], []
        for klass, value in choices.items():
            b = value['best_diagnostic']
            pred = row['predictions'][str(b['imgsz'])][b['source']]
            raw.extend(x for x in pred if x['class']==klass and x['score']>=b['conf'])
            limited.extend(diagnostic.class_predictions(pred, klass, b['conf']))
        cr,mr = tuning.evaluate(image,row['gt'],raw)
        cl,ml = tuning.evaluate(image,row['gt'],limited)
        assert all(tuning.totals(cl)[c]['tp']+tuning.totals(cl)[c]['fp']<=3 for c in tuning.CLASSES)
        tuning.add(raw_total,cr)
        tuning.add(cap_total,cl)
        selected.append({'id':row['id'],'raw_counts':cr,'limited_counts':cl,'raw_predictions':raw,'limited_predictions':limited,'raw_matches':mr,'limited_matches':ml})
    tuning.csv_write(out/'selected_counts.csv', tuning.table(raw_total,'uncapped')+tuning.table(cap_total,'top3_per_class'))
    tuning.dump(out/'selected_predictions.json',selected)
    empty = [f'{r["id"]}:{r["klass"]}' for r in mask_manifest if r['status']=='EMPTY_MASK']
    flagged = [f'{r["id"]}:{r["klass"]}' for r in mask_manifest if r['status']=='GEOMETRY_FLAG_REVIEW_REQUIRED']
    passed = all(x['passing_candidates']>0 for x in choices.values())
    report = {'scope':'TUNING ONLY; same sources, same GT, no scene exclusions; masks unapproved; empty masks retained for diagnosis, not valid controlled scenes', 'status':'POINT_MINIMA_PASS_REVIEW_REQUIRED' if passed and not empty else 'CLEAN_CONTROL_NOT_PASSED', 'scenes':45,'masks':90,'empty_masks':empty,'geometry_flagged_masks':flagged,'elapsed_seconds':time.perf_counter()-start,'weights_sha256':CORE.checksum(args.weights),'sam_weights_sha256':mask_report['sam_weights_sha256'],'mask_manifest_sha256':CORE.checksum(args.masks/'mask_manifest.json'),'source_manifest_sha256':CORE.checksum(source_path),'design_sha256':CORE.checksum(tuning.CFG),'top_k_per_class':3,'iou_match':0.5,'classes':choices,'main_experiment_ready':False}
    tuning.dump(out/'report.json',report)
    print(json.dumps({**{k:v for k,v in report.items() if k!='classes'},'classes':{c:{k:v for k,v in x.items() if k!='all_candidates'} for c,x in choices.items()}},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
