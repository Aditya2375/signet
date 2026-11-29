import json,numpy as np,onnxruntime as ort,itertools,math
labels=json.load(open('/tmp/signet/models/labels.json')); g2i={g:i for i,g in enumerate(labels)}
sess=ort.InferenceSession('/tmp/signet/models/signet-100.onnx')
d=json.load(open('/tmp/webcam_eval_base.json'))
X=[(np.array(v['feats'],np.float32).reshape(-1,75,2),g2i[v['gloss']]) for v in d.values()]
POSE_FLIP=[(1,4),(2,5),(3,6),(7,8),(9,10),(11,12),(13,14),(15,16),(17,18),(19,20),(21,22),(23,24),(25,26),(27,28),(29,30),(31,32)]
def prep(s):
    s=s.reshape(len(s),150); n=len(s); idx=np.linspace(0,n-1,48); i0=np.floor(idx).astype(int); i1=np.minimum(i0+1,n-1); w=(idx-i0)[:,None]
    return ((s[i0]*(1-w)+s[i1]*w)-0.5).astype(np.float32)[None]
def swap(x):
    y=x.copy(); y[:,0:21]=x[:,21:42]; y[:,21:42]=x[:,0:21]; return y
def mirror(x):
    y=x.copy(); m=y[:,:,0]>-1.5; y[:,:,0]=np.where(m,1-y[:,:,0],y[:,:,0]); y=swap(y)
    for a,b in POSE_FLIP: y[:,42+a],y[:,42+b]=y[:,42+b].copy(),y[:,42+a].copy()
    return y
def fill0(x): return np.where(x<-1.5,0,x)
def hands_only_if_any(x): return x
def run(name,f):
    k1=k5=0
    for x,l in X:
        lg=sess.run(None,{'landmarks':prep(f(x))})[0][0]; o=np.argsort(-lg)
        k1+=o[0]==l; k5+=l in o[:5]
    print(f'{name:34s} top1 {k1}/{len(X)} ({100*k1/len(X):.1f}%)  top5 {k5} ({100*k5/len(X):.1f}%)')
run('as-is',lambda x:x); run('fill0',fill0); run('swap hands',swap); run('swap+fill0',lambda x:fill0(swap(x)))
run('mirror x (+swap, pose flip)',mirror); run('mirror+fill0',lambda x:fill0(mirror(x)))
