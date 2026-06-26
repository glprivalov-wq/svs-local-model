from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable
import hashlib
import json
import random
import time

import cv2
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier


@dataclass
class TrainingReport:
    ok: bool = False
    stage: str = "idle"
    message: str = "Ready"
    progress: int = 0
    total_files: int = 0
    unique_images: int = 0
    duplicates_skipped: int = 0
    positive_images: int = 0
    negative_images: int = 0
    positive_boxes: int = 0
    training_rows: int = 0
    model_path: str = ""
    model_version: str = ""
    elapsed_seconds: float = 0.0
    error: str = ""

    def dict(self):
        return asdict(self)


def _iou(a, b):
    x0 = max(a[0], b[0]); y0 = max(a[1], b[1])
    x1 = min(a[2], b[2]); y1 = min(a[3], b[3])
    inter = max(0.0, x1-x0) * max(0.0, y1-y0)
    union = max(1.0, (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)
    return inter / union


def _features(img, r):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = map(int, r)
    x0=max(0,min(w-1,x0)); y0=max(0,min(h-1,y0)); x1=max(x0+1,min(w,x1)); y1=max(y0+1,min(h,y1))
    c = img[y0:y1, x0:x1]
    if c.size == 0:
        return None
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    v = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    e = cv2.Canny(g, 35, 110)
    d = (g < 150).astype(np.float32)
    return [
        (x1-x0)/w, (y1-y0)/h, ((x1-x0)*(y1-y0))/(w*h), (x1-x0)/max(1,y1-y0),
        g.mean()/255, g.std()/128, v[:,:,1].mean()/255, (g>180).mean(), (g<100).mean(),
        e.mean()/255, d.mean(), d.mean(1).std(), d.mean(0).std(), x0/w, y0/h, x1/w, y1/h,
    ]


def _rotate(img, boxes, k):
    h, w = img.shape[:2]
    if k == 0:
        return img, boxes
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), [(h-y1, x0, h-y0, x1) for x0,y0,x1,y1 in boxes]
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180), [(w-x1, h-y1, w-x0, h-y0) for x0,y0,x1,y1 in boxes]
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), [(y0, w-x1, y1, w-x0) for x0,y0,x1,y1 in boxes]


def _next_version(models_dir: Path):
    nums=[]
    for p in models_dir.glob("product_data_region_v*.joblib"):
        try: nums.append(int(p.stem.rsplit("v",1)[1]))
        except Exception: pass
    return max(nums, default=0) + 1


def train_local_model(root: Path, notify: Callable[[TrainingReport], None] | None = None) -> TrainingReport:
    started=time.time()
    report=TrainingReport(stage="validating", message="Checking confirmed samples", progress=3)
    def update(**kw):
        for k,v in kw.items(): setattr(report,k,v)
        if notify: notify(report)
    try:
        confirmed=root/"dataset"/"confirmed"
        models=root/"models"
        models.mkdir(parents=True,exist_ok=True)
        json_files=sorted(confirmed.glob("*.json"))
        update(total_files=len(json_files))
        if not json_files:
            raise RuntimeError("No confirmed samples. Draw a region and save at least one sample first.")

        unique=[]; seen={}
        for jf in json_files:
            ip=jf.with_suffix(".jpg")
            if not ip.exists():
                continue
            digest=hashlib.sha256(ip.read_bytes()).hexdigest()
            if digest in seen:
                report.duplicates_skipped += 1
                continue
            seen[digest]=jf.name
            data=json.loads(jf.read_text(encoding="utf-8"))
            regions=data.get("regions") or []
            unique.append((ip,data,regions))
            if regions:
                report.positive_images += 1
                report.positive_boxes += len(regions)
            else:
                report.negative_images += 1
        report.unique_images=len(unique)
        if report.positive_images < 2:
            raise RuntimeError("Need at least 2 unique positive images. More varied images are strongly recommended.")
        update(stage="building", message="Generating local training examples", progress=12)

        rng=random.Random(20260625)
        X=[]; Y=[]
        for idx,(ip,data,regions) in enumerate(unique):
            img=cv2.imread(str(ip))
            if img is None: continue
            h0,w0=img.shape[:2]
            boxes=[]
            for r in regions:
                try:
                    x=float(r["x"]); y=float(r["y"]); bw=float(r["w"]); bh=float(r["h"])
                    if bw>10 and bh>10: boxes.append((x,y,x+bw,y+bh))
                except Exception: pass
            scale=min(1.0, 360.0/max(h0,w0))
            if scale<1:
                img=cv2.resize(img,(round(w0*scale),round(h0*scale)),interpolation=cv2.INTER_AREA)
                boxes=[tuple(v*scale for v in b) for b in boxes]
            # Rotations and mild brightness variation teach the same product in different positions.
            for k in range(4):
                rim,rboxes=_rotate(img,boxes,k)
                for alpha,beta in ((1.0,0),):
                    view=np.clip(rim.astype(np.float32)*alpha+beta,0,255).astype(np.uint8)
                    H,W=view.shape[:2]
                    # Strong positives: the exact operator box plus nearby jittered boxes.
                    for g in rboxes:
                        f=_features(view,g)
                        if f is not None: X.append(f);Y.append(1)
                        x0,y0,x1,y1=g; bw=x1-x0; bh=y1-y0
                        for _ in range(6):
                            dx=rng.uniform(-.10,.10)*bw; dy=rng.uniform(-.10,.10)*bh; sc=rng.uniform(.88,1.15)
                            cx=(x0+x1)/2+dx; cy=(y0+y1)/2+dy; nw=bw*sc; nh=bh*sc
                            q=(max(0,cx-nw/2),max(0,cy-nh/2),min(W,cx+nw/2),min(H,cy+nh/2))
                            if _iou(q,g)>=.55:
                                f=_features(view,q)
                                if f is not None: X.append(f);Y.append(1)
                    # Random negatives from the same frame.
                    for _ in range(15 if rboxes else 30):
                        bw=rng.uniform(.07,.50)*W; bh=rng.uniform(.07,.48)*H
                        x0=rng.uniform(0,max(1,W-bw)); y0=rng.uniform(0,max(1,H-bh)); q=(x0,y0,x0+bw,y0+bh)
                        if max([_iou(q,g) for g in rboxes],default=0)>.15: continue
                        f=_features(view,q)
                        if f is not None: X.append(f);Y.append(0)
            update(progress=min(65,12+int(50*(idx+1)/max(1,len(unique)))), message=f"Preparing image {idx+1}/{len(unique)}")

        if not X or sum(Y)<20:
            raise RuntimeError("Not enough usable positive regions after validation.")
        report.training_rows=len(Y)
        update(stage="training", message=f"Training on {len(Y)} generated examples", progress=70)
        clf=ExtraTreesClassifier(
            n_estimators=40, max_depth=16, min_samples_leaf=1,
            class_weight={0:1,1:12}, random_state=20260625, n_jobs=-1, max_features="sqrt"
        )
        clf.fit(np.asarray(X,np.float32),np.asarray(Y,np.int32))
        update(stage="saving", message="Saving and activating the new model", progress=91)
        ver=_next_version(models)
        model_path=models/f"product_data_region_v{ver}.joblib"
        meta_path=models/f"product_data_region_v{ver}.json"
        joblib.dump(clf,model_path,compress=3)
        meta={
            "version":f"v{ver}-local-button-training",
            "created_at":time.strftime("%Y-%m-%dT%H:%M:%S"),
            "unique_training_images":report.unique_images,
            "duplicates_skipped":report.duplicates_skipped,
            "positive_images":report.positive_images,
            "negative_images":report.negative_images,
            "positive_boxes":report.positive_boxes,
            "generated_training_rows":report.training_rows,
            "feature_count":17,
            "model":"ExtraTrees local product-data-region detector",
            "warning":"Small datasets can recognize the first known product but are not production-ready. Continue collecting varied positive and negative samples."
        }
        meta_path.write_text(json.dumps(meta,indent=2),encoding="utf-8")
        report.ok=True; report.stage="complete"; report.message=f"Model v{ver} trained and activated"; report.progress=100
        report.model_path=str(model_path); report.model_version=f"v{ver}"; report.elapsed_seconds=round(time.time()-started,1)
        update()
        return report
    except Exception as e:
        report.ok=False; report.stage="error"; report.error=str(e); report.message=str(e); report.progress=100; report.elapsed_seconds=round(time.time()-started,1)
        update()
        return report
