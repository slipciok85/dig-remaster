import numpy as np,cv2
import pickle
def find(EN,IL,g,isin,BH,BW):
    C=pickle.load(open('cels.pkl','rb'))[0]; 
    def base(pic):
        ref=next(e for e in EN if e[4]==pic and e[0]==18 and g(e[0],e[1]).shape[0]<18); a=g(ref[0],ref[1]); h=np.where(isin(a,{224,225,226})); rx,ry=h[1].min()-ref[2],h[0].min()-ref[3]; return rx,ry
    B_={p:base(p) for p in (515,519)}; out=[]
    for (c,m) in sorted(C):
        if c!=33: continue
        a=g(c,m); H,W=a.shape; q=isin(a[:14],{201,203}).astype(np.uint8); n,l,st,_=cv2.connectedComponentsWithStats(q,connectivity=8)
        if n<2: continue
        k=1+st[1:,4].argmax(); x,y,w,hh,ar=st[k]
        if ar<30 or y>3 or isin(a[y:y+13,x:x+w+2],{231,234}).sum()<6: continue
        q=a[y+3:y+13,x:x+w+2]; ha=np.where(isin(q,{201,203}))[1].mean(); sk=np.where(isin(q,{231,234,196}))[1].mean(); pic=515 if sk>ha else 519; rx,ry=B_[pic]; x0,y0=x-rx,y-ry; er=np.zeros((BH,BW),bool)
        lo=np.asarray(IL[pic][1]).reshape(BH,BW); chin=np.where(((lo>0)&(lo<255)).any(1))[0].max()+1
        for j in range(BH):
            row=y0+j
            if not 0<=row<H or j>chin: continue
            stop=[u for u in range(x,W) if a[row,u] in (192,193,194,204)]; stop=stop[0] if stop else W
            for k_ in range(BW):
                u=x0+k_
                if 0<=u<min(W,stop,x+w+2) and a[row,u] in (201,203,196,231,234,195,218,235,232,233): er[j,k_]=True
        out.append((c,m,x0,y0,pic,er))
    return out
