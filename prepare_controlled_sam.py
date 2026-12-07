import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import run_controlled_tuning as tuning

ROOT = Path(__file__).resolve().parent
CORE = tuning.core


def crop_prompt(image, box):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f'Invalid source box: {box}')
    pad = max(12, round(max(x2-x1, y2-y1)*0.45))
    l, t, r, b = max(0,x1-pad), max(0,y1-pad), min(w,x2+pad), min(h,y2+pad)
    roi = image[t:b,l:r].copy()
    prompt = [x1-l,y1-t,x2-l,y2-t]
    return roi, prompt, [l,t,r,b]


def mask_result(result, shape, prompt):
    h,w = shape[:2]
    x1,y1,x2,y2 = prompt
    candidates = []
    if result.masks is not None:
        data = result.masks.data.detach().cpu().numpy()
        for i,m in enumerate(data):
            if m.shape == (h,w):
                binary = m > 0.5
            else:
                polygon = np.asarray(result.masks.xy[i], dtype=np.float32)
                canvas = np.zeros((h,w),np.uint8)
                if len(polygon) >= 3:
                    cv2.fillPoly(canvas,[np.rint(polygon).astype(np.int32)],1)
                binary = canvas.astype(bool)
            inside = binary[y1:y2,x1:x2]
            total = int(binary.sum()); overlap = int(inside.sum())
            if not overlap:
                continue
            outside = (total-overlap)/total
            fraction = overlap/inside.size
            ys,xs = np.where(inside)
            coverage = (int(xs.max()-xs.min()+1)/inside.shape[1],int(ys.max()-ys.min()+1)/inside.shape[0])
            score = overlap/(inside.size+total-overlap)
            candidates.append((score,inside.copy(),outside,fraction,coverage))
    if not candidates:
        return np.zeros((y2-y1,x2-x1),np.uint8), {'status':'EMPTY_MASK','candidates':0,'foreground_fraction':0.0,'outside_fraction':None,'box_coverage':None}
    _,mask,outside,fraction,coverage = max(candidates,key=lambda x:x[0])
    flags = []
    if fraction < 0.10 or fraction > 0.98:
        flags.append('foreground_fraction')
    if outside > 0.15:
        flags.append('outside_fraction')
    if min(coverage) < 0.70:
        flags.append('box_coverage')
    return mask.astype(np.uint8)*255, {'status':'GEOMETRY_FLAG_REVIEW_REQUIRED' if flags else 'MASK_REVIEW_REQUIRED','flags':flags,'candidates':len(candidates),'foreground_fraction':float(fraction),'outside_fraction':float(outside),'box_coverage':list(coverage)}


def preview(crop, mask, side=192):
    canvas = np.full((side,side,3),120,np.uint8)
    a = mask.astype(np.float32)[...,None]/255
    obj = np.rint(crop*a+120*(1-a)).astype(np.uint8)
    s = min((side-8)/obj.shape[1],(side-8)/obj.shape[0])
    nw,nh = max(1,round(obj.shape[1]*s)),max(1,round(obj.shape[0]*s))
    tile = cv2.resize(obj,(nw,nh),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)
    x,y=(side-nw)//2,(side-nh)//2
    canvas[y:y+nh,x:x+nw]=tile
    return canvas


def save_image(path, image):
    if not cv2.imwrite(str(path),image):
        raise IOError(f'Cannot write {path}')


def save_sheet(items,path):
    width,height=4*192+16,226
    sheet=np.full((height*len(items),width,3),245,np.uint8)
    for i,(ident,klass,crop,mask,info) in enumerate(items):
        y=i*height
        text=f'{ident} {klass}: {info["status"]}'
        cv2.putText(sheet,text,(6,y+16),cv2.FONT_HERSHEY_SIMPLEX,0.5,(20,20,20),1,cv2.LINE_AA)
        cv2.putText(sheet,'Original GT crop',(6,y+33),cv2.FONT_HERSHEY_SIMPLEX,0.45,(20,20,20),1,cv2.LINE_AA)
        cv2.putText(sheet,'Cutout',(198,y+33),cv2.FONT_HERSHEY_SIMPLEX,0.45,(20,20,20),1,cv2.LINE_AA)
        cv2.putText(sheet,'Mask overlay',(390,y+33),cv2.FONT_HERSHEY_SIMPLEX,0.45,(20,20,20),1,cv2.LINE_AA)
        cv2.putText(sheet,'Binary mask',(582,y+33),cv2.FONT_HERSHEY_SIMPLEX,0.45,(20,20,20),1,cv2.LINE_AA)
        overlay=crop.copy(); ix=mask>0
        overlay[ix]=np.rint(0.55*overlay[ix]+0.45*np.array([0,255,0])).astype(np.uint8)
        imgs=[preview(crop,np.full_like(mask,255)),preview(crop,mask),preview(overlay,np.full_like(mask,255)),preview(cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR),np.full_like(mask,255))]
        for j,tile in enumerate(imgs):
            sheet[y+34:y+226,4+j*192:196+j*192]=tile
    save_image(path,sheet)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-root',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True,help='MobileSAM weights, not YOLO weights')
    p.add_argument('--baseline',type=Path,default=ROOT/'outputs_controlled_masks')
    p.add_argument('--output',type=Path,default=ROOT/'outputs_controlled_sam_preview')
    p.add_argument('--count',type=int,default=9)
    args=p.parse_args()
    if not 1<=args.count<=45:
        p.error('--count must be 1..45')
    if not args.weights.is_file():
        p.error('MobileSAM weights must exist locally')
    manifest_path=args.baseline/'source_manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    report=json.loads((args.baseline/'report.json').read_text(encoding='utf-8'))
    if CORE.checksum(manifest_path)!=report['source_manifest_sha256']:
        raise ValueError('Previous source manifest checksum mismatch')
    if len(manifest['scenes'])!=45:
        raise ValueError('Expected all 45 original tuning scenes')
    out=args.output
    if (out/'report.json').exists():
        raise FileExistsError('Completed output exists; specify another --output')
    masks=out/'masks'; reviews=out/'review'; masks.mkdir(parents=True,exist_ok=True); reviews.mkdir(parents=True,exist_ok=True)
    from ultralytics import SAM
    import ultralytics
    model=SAM(str(args.weights))
    records=[]; batch=[]; start=time.perf_counter()
    for i,row in enumerate(manifest['scenes'][:args.count],1):
        for klass in ('person','car'):
            src=row['sources'][klass]
            im=tuning.read_source(src,args.source_root)
            roi,prompt,offset=crop_prompt(im,src['box'])
            result=model.predict(roi,bboxes=[prompt],device='cpu',imgsz=1024,verbose=False)[0]
            mask,info=mask_result(result,roi.shape,prompt)
            x1,y1,x2,y2=prompt; crop=roi[y1:y2,x1:x2].copy()
            filename=f'{row["id"]}_{klass}.png'; save_image(masks/filename,mask)
            info.update(id=row['id'],klass=klass,size_group=row['groups'][klass],source_image=src['image'],source_image_sha256=src['image_sha256'],source_box=src['box'],prompt=prompt,roi=offset,mask_file=f'masks/{filename}',mask_sha256=CORE.checksum(masks/filename),mask_shape=list(mask.shape))
            records.append(info); batch.append((row['id'],klass,crop,mask,info))
            print(f'{i}/{args.count} {row["id"]} {klass}: {info["status"]} foreground={info["foreground_fraction"]:.3f}',flush=True)
        if i%3==0 or i==args.count:
            save_sheet(batch,reviews/f'review_{i:03d}.jpg'); batch=[]
        tuning.dump(out/'mask_manifest.json',records)
    from collections import Counter
    summary={k:dict(Counter(r['status'] for r in records if r['klass']==k)) for k in ('person','car')}
    result={'scope':'TUNING MASK PREPARATION ONLY; no YOLO inference; no exclusions; no rectangular fallback; all masks need visual review','status':'REVIEW_REQUIRED','scenes':args.count,'expected_full_scenes':45,'masks':len(records),'summary':summary,'baseline_manifest_sha256':CORE.checksum(manifest_path),'sam_weights_sha256':CORE.checksum(args.weights),'ultralytics_version':ultralytics.__version__,'elapsed_seconds':time.perf_counter()-start,'scene_ids':[r['id'] for r in manifest['scenes'][:args.count]],'method':'MobileSAM box prompt on expanded source crop; mask inside original GT box; no selection by YOLO performance'}
    tuning.dump(out/'report.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
