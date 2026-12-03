"""Typed hybrid development reader: no answer key, no automatic grading."""
import numpy as np
import cv2 as cv
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from PIL import Image

def feature(ink):
    if ink.ndim != 2 or not np.isfinite(ink).all():return None
    ys,xs=np.where(ink>.15)
    if len(xs)<4:return None
    a=ink[ys.min():ys.max()+1,xs.min():xs.max()+1].astype('float32')
    h,w=a.shape;s=12/max(h,w);h,w=max(1,round(h*s)),max(1,round(w*s))
    b=cv.resize(a,(w,h),interpolation=cv.INTER_AREA if s<1 else cv.INTER_LINEAR)
    out=np.zeros((16,16),np.float32);y,x=(16-h)//2,(16-w)//2;out[y:y+h,x:x+w]=b
    return out.ravel()

def gray_ink(im):
    a=np.asarray(im.convert('L'),dtype=np.float32)
    lo,hi=np.percentile(a,[2,95])
    if hi-lo<20:return np.zeros_like(a)
    return np.clip((hi-a)/(hi-lo),0,1)

def split_data():
    d=load_digits();train,test=train_test_split(np.arange(len(d.target)),test_size=.30,random_state=20261204,stratify=d.target)
    return d,train,test

class Reader:
    def __init__(self):
        d,train,_=split_data();X=[];y=[]
        for i in train:
            a=d.images[i].astype(np.float32)/16
            for size in (32,64):
                b=cv.resize(a,(size,size),interpolation=cv.INTER_CUBIC).clip(0,1)
                for v in (b,np.maximum(0,(b-.12)/.88)):
                    X.append(feature(v));y.append(d.target[i])
        self.svm=SVC(C=10,gamma='scale',probability=True,random_state=7).fit(X,y)
        self.knn=KNeighborsClassifier(n_neighbors=7,weights='distance').fit(X,y)
    def digit(self,ink):
        f=feature(ink)
        if f is None:return {'status':'abstain','reason':'no-ink'}
        p=self.svm.predict_proba([f])[0];i=int(np.argmax(p));s=int(self.svm.classes_[i]);k=int(self.knn.predict([f])[0])
        if s!=k or p[i]<.90:return {'status':'abstain','reason':'disagreement-or-low-domain-confidence','svm':s,'knn':k,'domainProbability':float(p[i])}
        return {'status':'candidate','prediction':str(s),'domainProbability':float(p[i])}
    def read(self,im,kind):
        # Type is supplied by question layout, never derived from answer values.
        if not 8<=min(im.size)<=max(im.size)<=2000:raise ValueError('image size')
        ink=gray_ink(im)
        if kind=='digit':r=self.digit(ink)
        elif kind=='single-digit-power':
            cols=(ink>.20).any(axis=0);runs=[];start=None
            for i,active in enumerate(np.r_[cols,False]):
                if active and start is None:start=i
                elif not active and start is not None:runs.append((start,i));start=None
            if len(runs)!=2:r={'status':'abstain','reason':'ambiguous-segmentation'}
            else:
                crops=[ink[:,a:b] for a,b in runs];bounds=[]
                for c in crops:
                    yy=np.where((c>.20).any(axis=1))[0];bounds.append((int(yy.min()),int(yy.max())))
                h1=bounds[0][1]-bounds[0][0]+1;h2=bounds[1][1]-bounds[1][0]+1
                if not (.2<=h2/h1<=.85 and bounds[1][1]<bounds[0][0]+.55*h1):r={'status':'abstain','reason':'unverified-superscript-layout'}
                else:
                    a,b=[self.digit(c) for c in crops]
                    r={'status':'candidate','prediction':a['prediction']+'^'+b['prediction']} if a['status']==b['status']=='candidate' else {'status':'abstain','reason':'unresolved-glyph'}
        else:r={'status':'abstain','reason':'requires-formula-reader'}
        return {**r,'reading':'uncertain','score':None,'publishAllowed':False}

def route(reader,image,kind,formula_reader=None):
    """Formula reader callback receives image only; its result is never verified."""
    if kind in ('digit','single-digit-power'):return reader.read(image,kind)
    r={'status':'abstain','reason':'unsupported-or-unavailable-route'}
    if kind=='formula' and formula_reader is not None and 8<=min(image.size)<=max(image.size)<=2000:
        from adaptive_benchmark import consensus
        try:r=consensus(formula_reader(image))
        except Exception:r={'status':'abstain','reason':'formula-reader-error'}
    return {**r,'reading':'uncertain','score':None,'publishAllowed':False}

def benchmark():
    import json
    from PIL import ImageOps
    d,train,test=split_data();rng=np.random.default_rng(57);reader=Reader();groups={}
    def glyph(i,size):return Image.fromarray(np.uint8(255*(1-d.images[i]/16))).resize((size,size),Image.Resampling.BICUBIC)
    def check(group,im,kind,label):
        r=route(reader,im,kind);c=groups.setdefault(group,{'correct':0,'wrong':0,'abstain':0})
        s='abstain' if r['status']=='abstain' else 'correct' if r['prediction']==label else 'wrong';c[s]+=1
    chosen={k:rng.choice(test[d.target[test]==k],20,replace=False).tolist() for k in range(10)}
    for k in range(10):
        for i in chosen[k][:10]:check('public-heldout-digits',ImageOps.expand(glyph(i,64),border=12,fill=255),'digit',str(k))
        for j in range(5):
            e=(k+j+1)%10;im=Image.new('L',(130,110),255);im.paste(glyph(chosen[k][10+j],64),(8,34));im.paste(glyph(chosen[e][15+j],32),(88,6))
            check('public-composed-powers',im,'single-digit-power',f'{k}^{e}')
    print('HYBRID_METRICS '+json.dumps({'trainSourceCount':len(train),'heldoutSourceCount':len(test),'groups':groups,'automaticGradingAllowed':False,'stagingReleaseAllowed':False}))

if __name__=='__main__':benchmark()
