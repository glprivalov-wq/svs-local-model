from pathlib import Path
import cv2, numpy as np, joblib, json
from sklearn.ensemble import ExtraTreesClassifier
DATA=Path('/mnt/data/svs_model_build/dataset'); OUT=Path('/mnt/data/svs_model_build/svs_v1_ffmpeg_only/models'); OUT.mkdir(parents=True,exist_ok=True)
def iou(a,b):
 x0=max(a[0],b[0]);y0=max(a[1],b[1]);x1=min(a[2],b[2]);y1=min(a[3],b[3]); inter=max(0,x1-x0)*max(0,y1-y0); u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter; return inter/u if u else 0

def load(ip):
 img=cv2.imread(str(ip)); h,w=img.shape[:2]; s=min(1,640/max(h,w));
 if s<1: img=cv2.resize(img,(round(w*s),round(h*s)),interpolation=cv2.INTER_AREA)
 h2,w2=img.shape[:2]; boxes=[]; lp=ip.parents[2]/'labels'/ip.parent.name/(ip.stem+'.txt')
 for line in lp.read_text().splitlines() if lp.exists() else []:
  if not line.strip(): continue
  _,cx,cy,bw,bh=map(float,line.split()); boxes.append(((cx-bw/2)*w2,(cy-bh/2)*h2,(cx+bw/2)*w2,(cy+bh/2)*h2))
 return img,boxes

def props(img):
 h,w=img.shape[:2]; gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY); hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV); out=[]
 for mask in [cv2.inRange(hsv,np.array([0,0,110]),np.array([179,135,255])), cv2.threshold(gray,155,255,cv2.THRESH_BINARY_INV)[1]]:
  mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(21,9)),iterations=1)
  cnts,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
  for c in sorted(cnts,key=cv2.contourArea,reverse=True)[:80]:
   x,y,ww,hh=cv2.boundingRect(c); ar=ww*hh/(w*h); asp=ww/max(1,hh)
   if .006<ar<.5 and 45<ww and 28<hh and .25<asp<5:
    p=max(3,int(min(ww,hh)*.06)); out.append((max(0,x-p),max(0,y-p),min(w,x+ww+p),min(h,y+hh+p)))
 for fw,fh in [(.2,.2),(.3,.28),(.42,.38)]:
  sw,sh=int(w*fw),int(h*fh)
  for cy in np.linspace(sh/2,h-sh/2,3):
   for cx in np.linspace(sw/2,w-sw/2,5): out.append((int(cx-sw/2),int(cy-sh/2),int(cx+sw/2),int(cy+sh/2)))
 return out[:150]

def feat(img,r):
 h,w=img.shape[:2];x0,y0,x1,y1=r;c=img[y0:y1,x0:x1];g=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY);v=cv2.cvtColor(c,cv2.COLOR_BGR2HSV);e=cv2.Canny(g,40,120);d=(g<150).astype(np.float32)
 return [ (x1-x0)/w,(y1-y0)/h,((x1-x0)*(y1-y0))/(w*h),(x1-x0)/max(1,y1-y0),g.mean()/255,g.std()/128,v[:,:,1].mean()/255,(g>180).mean(),(g<100).mean(),e.mean()/255,d.mean(),d.mean(1).std(),d.mean(0).std(),x0/w,y0/h,x1/w,y1/h ]
X=[];Y=[]
for split in ['train','val']:
 for ip in list((DATA/'images'/split).glob('*.jpg')):
  img,gts=load(ip); ps=props(img)+[tuple(map(int,g)) for g in gts]
  for r in ps:
   m=max([iou(r,g) for g in gts],default=0)
   if m>=.4: y=1
   elif m<=.15:y=0
   else:continue
   X.append(feat(img,r));Y.append(y)
print('samples',len(Y),'pos',sum(Y),flush=True)
clf=ExtraTreesClassifier(n_estimators=60,max_depth=12,min_samples_leaf=2,class_weight={0:1,1:12},random_state=7,n_jobs=-1)
clf.fit(np.asarray(X,np.float32),np.asarray(Y,np.int32))
joblib.dump(clf,OUT/'product_label_region_v0.joblib',compress=3)
(OUT/'product_label_region_v0.json').write_text(json.dumps({'version':'v0-chat-seed','feature_count':17,'training_images':15,'model':'ExtraTrees candidate ranker','note':'Seed model trained from chat screenshots; collect original snapshots for v1.'},indent=2))
print('saved',flush=True)
