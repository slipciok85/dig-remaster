import onnxruntime as ort,cv2,numpy as np,pickle
from rooms import load
s=ort.InferenceSession('depth_anything_v2_vits.onnx',providers=['CPUExecutionProvider']); n=s.get_inputs()[0].name
def one(im):
    x=cv2.resize(im,(518,518),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255; x=(x-[.485,.456,.406])/[.229,.224,.225]
    o=s.run(None,{n:x.transpose(2,0,1)[None].astype(np.float32)})[0].squeeze(); return cv2.resize(o,(im.shape[1],200),interpolation=cv2.INTER_AREA)
if __name__=='__main__':
    R=load()
    D={}
    for k,r in R.items():
        im=r['img']; W=im.shape[1]
        if W<=360: D[k]=one(im); continue
        xs=np.linspace(0,W-320,int(np.ceil((W-320)/160))+1).astype(int); acc=np.zeros((200,W)); wt=np.zeros((200,W))
        for j,x in enumerate(xs):
            o=one(im[:,x:x+320]); 
            if j:   # match scale and offset where the windows overlap
                m=wt[:,x:x+320]>0; ref=(acc/np.maximum(wt,1e-6))[:,x:x+320][m]; a,b=np.polyfit(o[m],ref,1); a=np.clip(a,.4,2.5); b=np.median(ref-a*o[m]); o=a*o+b
            w=np.minimum(np.arange(320)+1,320-np.arange(320))[None]*np.ones((200,1)); acc[:,x:x+320]+=o*w; wt[:,x:x+320]+=w
        D[k]=(acc/wt).astype(np.float32)
    pickle.dump(D,open('da.pkl','wb')); print(len(D),{k:round(float(v['got'].mean()),2) for k,v in R.items() if v['got'].mean()<1})
