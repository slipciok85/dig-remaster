"""the film in which Brink leans on an edge that is not drawn: his hand is hidden by it for a while. python3 glass.py -> out/act_brink_slant17.1.npz with the whole hand, and without the time in which he only waits"""
import numpy as np,cv2
D_='/home/claude/work/drawn/out/'; z=np.load(D_+'raw_brink_slant17.1.npz'); D,J,t,b=z['D'].copy(),z['J'],z['t'],z['box']
def way(a,c,box,guess,r=26):
    "how far the end of the sleeve goes from drawing a to drawing c"
    x0,y0,x1,y1=box; g=lambda q:cv2.GaussianBlur((q[...,:3]*(q[...,3:]/255.)+(1-q[...,3:]/255.)*np.float32((0,255,0))).astype(np.float32),(0,0),.8); T=g(D[a])[y0:y1,x0:x1]; X,Y=x0+guess[0],y0+guess[1]; S=g(D[c]); lx,ly=max(0,X-r),max(0,Y-r); R=cv2.matchTemplate(S[ly:Y+y1-y0+r,lx:X+x1-x0+r],T,cv2.TM_SQDIFF); _,_,(mx,my),_=cv2.minMaxLoc(R); return lx+mx-x0,ly+my-y0
def hand(src,line,chain,box):
    "the hand of drawing src, below the line where the sleeve ends, for the others one after the other"
    (xa,ya),(xb,yb)=line; H,W=D.shape[1:3]; yy,xx=np.mgrid[:H,:W]; below=yy>ya+(yb-ya)*(xx-xa)/(xb-xa); near=(xx>xa-40)&(xx<xb+40)&(yy<max(ya,yb)+90); n,l,st,_=cv2.connectedComponentsWithStats(((D[src][...,3]>60)&below&near).astype(np.uint8),connectivity=4); m=l==1+int(np.argmax(st[1:,4])); m=cv2.dilate(m.astype(np.uint8),np.ones((9,5),np.uint8))>0; m&=yy>ya-4+(yb-ya)*(xx-xa)/(xb-xa); # with the line around it
    P=np.where(m[...,None],D[src],0); at=(0,0); a=src; bx=list(box)
    for c in chain:
        d=way(a,c,bx,(0,0)); at=(at[0]+d[0],at[1]+d[1]); bx=[bx[0]+d[0],bx[1]+d[1],bx[2]+d[0],bx[3]+d[1]]; a=c; M=np.float32([[1,0,at[0]],[0,1,at[1]]]); p=cv2.warpAffine(P,M,(W,H)); under=yy-at[1]>ya+(yb-ya)*(xx-at[0]-xa)/(xb-xa); q=D[c].copy(); q[under&(xx-at[0]>xa-45)&(xx-at[0]<xb+30)]=0; al=q[...,3:].astype(np.float32)/255; pa=p[...,3:].astype(np.float32)/255*(1-al); all_=al+pa; o=np.where(all_>0,(q[...,:3]*al+p[...,:3]*pa)/np.maximum(all_,1e-6),0); D[c]=np.dstack([o,all_*255]).round().astype(np.uint8); print(src,'->',c,at)
        skin=(D[c][...,0]>190)&(D[c][...,1]>90)&(D[c][...,2]<140)&(D[c][...,3]>90); n,l,st,_=cv2.connectedComponentsWithStats(skin.astype(np.uint8),connectivity=8) # crumbs of the old one beside the sleeve
        for k in range(1,n):
            if st[k,4]<90 and st[k,1]>at[1]+ya-12 and st[k,0]<at[0]+xb+40 and (p[...,3][l==k]>60).mean()<.2: D[c][cv2.dilate((l==k).astype(np.uint8),np.ones((3,3),np.uint8))>0]=0
hand(9,((58,392.5),(81,402)),[10,11,12,13,14],(48,366,100,404)); hand(41,((22,414),(68,415)),[40,39,38,37,36],(16,384,74,418))
keep=[i for i in range(len(D)) if not 15<=i<=35]; print(len(keep),'drawings;',{i:keep.index(i) for i in (10,12,13,14,36,38,40,42,43,44,46,48,50,52,54,56)})
np.savez(D_+'act_brink_slant17.1.npz',D=D[keep],J=J[keep],t=t[keep],box=b)
if __name__=='__main__':
    T=[]
    for i in (9,10,11,12,13,14,36,37,38,39,40,41):
        d=D[i][360:580,0:170].astype(np.float32); a=d[...,3:]/255; g=d[...,:3]*a+np.float32((70,120,70))*(1-a); g=np.ascontiguousarray(cv2.resize(g[...,::-1],None,fx=1.8,fy=1.8,interpolation=cv2.INTER_CUBIC).clip(0,255).astype(np.uint8)); cv2.putText(g,str(i),(3,14),0,.45,(255,255,255),1); T.append(g)
    cv2.imwrite('/tmp/hands.png',np.vstack([np.hstack(T[k:k+6]) for k in (0,6)]))
