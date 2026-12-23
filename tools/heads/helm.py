from label import *
SUIT={1:'low',2:'mag',3:'brink',8:'low',22:'brink',23:'mag'}
def rgb(c,m): return P[I[c][0]][g(c,m)].astype(int),g(c,m)>0
def skinof(q,o): r,gg,b=q[...,0],q[...,1],q[...,2]; return o&(r-b>45)&(b>45)&(r>85)&(r-gg>25)
def darkof(q,o): return o&(q.max(-1)<60)
def opening(c,m):
    a=g(c,m); H,W=a.shape
    if H<24: return None
    top=a[:24]; q,o=rgb(c,m); q,o=q[:24],o[:24]; s=skinof(q,o); n,l,st,_=cv2.connectedComponentsWithStats(s.astype(np.uint8),connectivity=4); best=None
    for k in range(1,n):
        x,y,w,h,ar=st[k]
        if ar>=14 and 3<=w<=11 and 4<=h<=12 and y>=4: best=k if best is None or ar>st[best][4] else best
    if best is None: return None
    x,y,w,h,ar=st[best]; ok=s|darkof(q,o); lim=np.zeros_like(ok); lim[max(0,y-2):y+h+2,max(0,x-5):x+w+5]=True
    n2,l2,st2,_=cv2.connectedComponentsWithStats((ok&lim).astype(np.uint8),connectivity=4); k=np.bincount(l2[l==best]).argmax(); O=l2==k
    return O,(x,y,w,h),l==best
if __name__=='__main__':
    from collections import Counter,defaultdict
    Q=defaultdict(list)
    for (c,m) in C:
        if c in SUIT:
            r=opening(c,m)
            if r is None: continue
            O,b,f=r; ys,xs=np.where(O); x0,y0=xs.min(),ys.min(); a=g(c,m)[y0:ys.max()+1,x0:xs.max()+1]*O[y0:ys.max()+1,x0:xs.max()+1]
            Q[(SUIT[c],a.shape,a.tobytes())].append((c,m,x0,y0))
    z=sorted(Q.items(),key=lambda t:(t[0][0],-len(t[1]))); print(len(z),sum(map(len,Q.values())),[ (k[0],k[1],len(v)) for k,v in z][:200])
    S=Image.new('RGB',(24*100,(len(z)//24+1)*112),(95,95,115)); D=ImageDraw.Draw(S)
    for i,(k,v) in enumerate(z):
        c,m,x,y=v[0]; a=np.frombuffer(k[2],np.uint8).reshape(k[1]); im=Image.fromarray(np.dstack([P[I[c][0]][a],np.where(a>0,255,0).astype(np.uint8)])); im=im.resize((im.width*5,im.height*6),0); S.paste(im,(i%24*100,i//24*112+12),im); D.text((i%24*100,i//24*112),f'{i}{k[0][0]}{len(v)} {c}/{m}',fill='white')
    S.save('/tmp/sp/hl.png'); pickle.dump(z,open('helm.pkl','wb'))
