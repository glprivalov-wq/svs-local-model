from pathlib import Path
import cv2
import numpy as np

try:
    import joblib
    JOBLIB_AVAILABLE = True
except Exception:
    joblib = None
    JOBLIB_AVAILABLE = False


def _iou(a,b):
    x0=max(a['x'],b['x']); y0=max(a['y'],b['y'])
    x1=min(a['x']+a['w'],b['x']+b['w']); y1=min(a['y']+a['h'],b['y']+b['h'])
    inter=max(0,x1-x0)*max(0,y1-y0)
    union=a['w']*a['h']+b['w']*b['h']-inter
    return inter/union if union else 0.0

class ProductLabelModel:
    def __init__(self, model_path: Path, threshold: float = 0.58, max_labels: int = 20):
        self.model_path=Path(model_path)
        self.threshold=float(threshold)
        self.max_labels=int(max_labels)
        self.model=None
        self.error=''
        if not JOBLIB_AVAILABLE:
            self.error='joblib not installed'
        elif not self.model_path.exists():
            self.error=f'model not found: {self.model_path}'
        else:
            try:
                self.model=joblib.load(self.model_path)
            except Exception as e:
                self.error=str(e)

    @property
    def loaded(self): return self.model is not None

    def _proposals(self,img):
        h,w=img.shape[:2]
        scale=min(1.0, 800.0/max(h,w))
        work=cv2.resize(img,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA) if scale<1 else img
        hh,ww=work.shape[:2]
        gray=cv2.cvtColor(work,cv2.COLOR_BGR2GRAY)
        hsv=cv2.cvtColor(work,cv2.COLOR_BGR2HSV)
        out=[]
        masks=[
            cv2.inRange(hsv,np.array([0,0,110]),np.array([179,135,255])),
            cv2.threshold(gray,155,255,cv2.THRESH_BINARY_INV)[1],
        ]
        for mask in masks:
            mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(21,9)),iterations=1)
            cnts,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            for c in sorted(cnts,key=cv2.contourArea,reverse=True)[:100]:
                x,y,bw,bh=cv2.boundingRect(c); ar=bw*bh/(ww*hh); asp=bw/max(1,bh)
                if not (.006<ar<.5 and bw>45 and bh>28 and .25<asp<5):
                    continue
                p=max(3,int(min(bw,bh)*.06))
                out.append((max(0,x-p),max(0,y-p),min(ww,x+bw+p),min(hh,y+bh+p)))
        # Multi-scale windows ensure several identical labels receive separate
        # proposals without making inference excessively slow on a CPU.
        for fw,fh,nx,ny in [
            (.13,.10,9,6), (.18,.14,9,6), (.24,.18,8,5),
            (.31,.24,7,5), (.40,.34,6,4)
        ]:
            sw,sh=max(36,int(ww*fw)),max(28,int(hh*fh))
            xs=np.linspace(sw/2,max(sw/2,ww-sw/2),nx)
            ys=np.linspace(sh/2,max(sh/2,hh-sh/2),ny)
            for cy in ys:
                for cx in xs:
                    out.append((int(cx-sw/2),int(cy-sh/2),int(cx+sw/2),int(cy+sh/2)))
        # dedupe and map to original
        rects=[]
        for x0,y0,x1,y1 in out:
            r={'x':int(x0/scale),'y':int(y0/scale),'w':max(1,int((x1-x0)/scale)),'h':max(1,int((y1-y0)/scale))}
            if any(_iou(r,q)>.92 for q in rects): continue
            rects.append(r)
            if len(rects)>=360: break
        return rects

    def _features(self,img,r):
        h,w=img.shape[:2]; x0,y0=r['x'],r['y']; x1=min(w,x0+r['w']); y1=min(h,y0+r['h'])
        c=img[y0:y1,x0:x1]
        if c.size==0: return None
        g=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY); v=cv2.cvtColor(c,cv2.COLOR_BGR2HSV); e=cv2.Canny(g,40,120); d=(g<150).astype(np.float32)
        return np.asarray([(x1-x0)/w,(y1-y0)/h,((x1-x0)*(y1-y0))/(w*h),(x1-x0)/max(1,y1-y0),g.mean()/255,g.std()/128,v[:,:,1].mean()/255,(g>180).mean(),(g<100).mean(),e.mean()/255,d.mean(),d.mean(1).std(),d.mean(0).std(),x0/w,y0/h,x1/w,y1/h],np.float32)

    def _detect_one_orientation(self, img, rotation):
        proposals=self._proposals(img)
        feats=[]; valid=[]
        for r in proposals:
            f=self._features(img,r)
            if f is not None: feats.append(f); valid.append(r)
        if not feats: return []
        probs=self.model.predict_proba(np.asarray(feats))[:,1]
        out=[]
        for r,p in zip(valid,probs):
            if p>=self.threshold:
                rr=dict(r)
                rr['confidence']=float(p)
                rr['source']='local_model'
                rr['inference_rotation']=rotation
                out.append(rr)
        return out

    @staticmethod
    def _map_rect_back(r, rotation, original_h, original_w):
        x,y,w,h=r['x'],r['y'],r['w'],r['h']
        if rotation == 90:  # image was rotated clockwise
            mapped={'x':y, 'y':original_h-(x+w), 'w':h, 'h':w}
        elif rotation == 180:
            mapped={'x':original_w-(x+w), 'y':original_h-(y+h), 'w':w, 'h':h}
        elif rotation == 270:  # image was rotated counter-clockwise
            mapped={'x':original_w-(y+h), 'y':x, 'w':h, 'h':w}
        else:
            mapped={'x':x,'y':y,'w':w,'h':h}
        mapped['x']=max(0,min(original_w-1,int(mapped['x'])))
        mapped['y']=max(0,min(original_h-1,int(mapped['y'])))
        mapped['w']=max(1,min(original_w-mapped['x'],int(mapped['w'])))
        mapped['h']=max(1,min(original_h-mapped['y'],int(mapped['h'])))
        mapped['confidence']=r['confidence']
        mapped['source']=r.get('source','local_model')
        mapped['inference_rotation']=rotation
        return mapped

    def detect(self,img):
        """Detect every spatially separate product-data region at all rotations.

        The same REF/LOT on multiple boxes is intentionally preserved. Only
        boxes that geometrically overlap the same physical region are merged.
        """
        if not self.loaded: return []
        oh,ow=img.shape[:2]
        candidates=[]
        views=[(0,img),(90,cv2.rotate(img,cv2.ROTATE_90_CLOCKWISE)),
               (180,cv2.rotate(img,cv2.ROTATE_180)),
               (270,cv2.rotate(img,cv2.ROTATE_90_COUNTERCLOCKWISE))]
        for rotation,view in views:
            for r in self._detect_one_orientation(view, rotation):
                candidates.append(self._map_rect_back(r,rotation,oh,ow))

        selected=[]
        for r in sorted(candidates,key=lambda z:z['confidence'],reverse=True):
            # Suppress only duplicate predictions of the SAME physical region.
            # Never merge separate labels just because their text is identical.
            duplicate=False
            for q in selected:
                ix=max(0,min(r['x']+r['w'],q['x']+q['w'])-max(r['x'],q['x']))
                iy=max(0,min(r['y']+r['h'],q['y']+q['h'])-max(r['y'],q['y']))
                inter=ix*iy
                containment=inter/max(1,min(r['w']*r['h'],q['w']*q['h']))
                if _iou(r,q)>.62 or containment>.90:
                    duplicate=True; break
            if duplicate: continue
            selected.append(r)
            if len(selected)>=self.max_labels: break
        return selected
