"brings the painted figures nearer to the build of 1995: body, arms and legs narrower, the heads as they are. python3 slim.py in out [least]"
import sys,cv2,numpy as np; from sd import *
def share(bw,bh,least): # upright ones fully, those who bend or lie less and less
    t=np.clip((bh/max(1,bw)-1.0)/.55,0,1); return 1-(1-least)*float(t*t*(3-2*t))
def slim(px,least):
    n,h,w,_=px.shape; al=px[0,...,3].astype(np.float32); ys,xs=np.where(al>60)
    if len(ys)<200: return px,1
    y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1; H=y1-y0; k=share(x1-x0,H,least)
    if k>.985: return px,1
    top=al[y0:y0+max(3,int(H*.09))]; hx=float((top.sum(0)*np.arange(w)).sum()/top.sum()); cx=float((al.sum(0)*np.arange(w)).sum()/al.sum())
    best=(1e9,0)
    for y in range(y0+int(H*.085),y0+int(H*.21)):
        r=al[y]>60; m=int(round(hx))
        if not r[m]:
            q=np.where(r)[0]
            if not len(q): continue
            m=int(q[np.argmin(abs(q-hx))])
        a=b=m
        while a>0 and r[a-1]: a-=1
        while b<w-1 and r[b+1]: b+=1
        if b-a<=best[0]: best=(b-a,y,(a+b)/2)
    neck=best[1] or y0+int(H*.14); t=np.clip((np.arange(h)-neck)/max(4,H*.055),0,1); t=t*t*(3-2*t); ky=1-(1-k)*t
    X=np.arange(w,dtype=np.float32)[None]; u=(X-(cx+(hx-cx)*k))/ky[:,None]+hx; v=np.repeat(np.arange(h,dtype=np.float32)[:,None],w,1); out=np.zeros_like(px)
    # premultiplied already; twice the size on the way, so that lines stay smooth
    for s in range(n): out[s]=cv2.remap(px[s],u.astype(np.float32),v,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    a=out[...,3:]; out=np.minimum(out,np.concatenate([np.repeat(a,3,3),np.full_like(a,255)],3)); out[a[...,0]<4]=0
    return out,k
if __name__=='__main__':
    least=float(sys.argv[3]) if len(sys.argv)>3 else .84
    head,A,P,tail=load(sys.argv[1]); use={t[0] for p in P if p['kind']==2 for t in p['parts']}; done=0; K=[]
    for i in sorted(use):
        if A[i]['s']&16: continue
        px,k=slim(pic(A[i]),least); K.append(k)
        if k<1: A[i]['z']=pack(px); done+=1
    save(sys.argv[2],head,A,P,tail); print(done,'of',len(use),'slimmer, mean',np.mean(K))
