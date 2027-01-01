"""life comes back into Maggie: the light in her, green, then red, then like fire, and back. Colours laid over the painting of her, the outline shines, and around her there is a glimmer
pictures 51 to 83 of the costume 199; python3 glow.py -> /tmp/glow.jpg"""
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,cv2
PAD=26 # around the painting, for the glimmer
#  picture: (inside, outline, how much of it, glimmer)
KEYS={50:((150,110,50),(230,190,110),0.,0.),53:((168,128,44),(240,205,120),.45,.18),57:((150,176,46),(255,250,215),.72,.40),60:((118,206,48),(255,255,230),.86,.62),63:((104,226,52),(255,244,170),.94,.75),65:((150,120,40),(250,205,110),.96,.72),67:((112,26,34),(238,172,78),.97,.66),69:((255,138,62),(255,226,130),1.,1.),71:((236,100,50),(255,214,120),1.,.9),73:((112,28,34),(238,172,78),.97,.62),75:((112,198,58),(255,255,225),.90,.62),78:((142,182,52),(252,246,190),.72,.40),81:((160,122,50),(236,196,116),.42,.16),84:((150,110,50),(230,190,110),0.,0.)}
def state(i):
    K=sorted(KEYS); a=max(k for k in K if k<=i); b=min(k for k in K if k>=i); t=0. if a==b else (i-a)/(b-a); f=lambda u,v:np.float32(u)+(np.float32(v)-np.float32(u))*t; return [f(u,v) for u,v in zip(KEYS[a],KEYS[b])]
def paint(P,i):
    "P: the painting, RGBA -> the same with the light of picture i, PAD larger on every side"
    inner,line,s,halo=state(i); P=cv2.copyMakeBorder(P,PAD,PAD,PAD,PAD,cv2.BORDER_CONSTANT,value=(0,0,0,0)).astype(np.float32); al=P[...,3]/255; C=P[...,:3]; h,w=al.shape
    L=(C@np.float32((.3,.59,.11)))/255; big=cv2.GaussianBlur(L,(0,0),5); solid=(al>.5).astype(np.uint8); din=cv2.distanceTransform(solid,cv2.DIST_L2,5); dout=cv2.distanceTransform(1-solid,cv2.DIST_L2,5)
    y,x=np.mgrid[:h,:w].astype(np.float32); wave=.5+.25*np.sin(x*.045+i*.9)+.25*np.sin(y*.09-x*.02-i*.6) # it wanders through her
    q=inner*(.30+.85*np.clip(L*.6+big*.9,0,1.2)+.35*wave)[...,None]; q+=np.clip(din[...,None]/26,0,1)*(1-L[...,None])*0; ink=np.clip((.16-L)/.12,0,1)[...,None]; q=q*(1-.55*ink)
    e=np.exp(-np.maximum(din-1,0)/4.2)[...,None]; q=q*(1-.85*e)+line*.85*e; q=np.clip(q,0,255)
    c=C*(1-s)+q*s; g=halo*np.exp(-dout/9.)*(.75+.25*wave); g*=np.clip((PAD-dout)/6,0,1); a=np.maximum(al,g*.62); k=(al/np.maximum(a,1e-4))[...,None]; c=c*k+line*(1-k)
    return np.dstack([np.clip(c,0,255),a*255]).round().astype(np.uint8)
def main():
    from acts import load,art
    A,_=load(); P=art(A,601); T=[]
    for i in range(50,85,2):
        q=paint(P,i).astype(np.float32); a=q[...,3:]/255; T.append((q[...,:3]*a+np.float32((92,46,30))*(1-a)).astype(np.uint8))
    im=np.vstack([np.hstack(T[r:r+6]) for r in range(0,18,6)]); cv2.imwrite('/tmp/glow.jpg',im[...,::-1],[1,92]); print(im.shape,P.shape)
if __name__=='__main__': main()
