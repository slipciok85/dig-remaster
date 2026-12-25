# every picture of the arm as the game puts it together: costume -> list of (x, y, w, h, px, on, hash), without doubles
import numpy as np,struct
def load(f='/tmp/rm_all'):
    d=open(f,'rb').read(); p=0; R={4:[],5:[]}; seen=set()
    while p<len(d):
        h=struct.unpack('<9i',d[p:p+36]); p+=36; assert h[0]==0x4D415246; p+=h[6]*76; n=h[4]*h[5]
        px=np.frombuffer(d[p:p+n],np.uint8).reshape(h[5],h[4]); on=np.frombuffer(d[p+n:p+2*n],np.uint8).reshape(h[5],h[4])>0; p+=2*n
        x,y=h[2]-500,h[3]-340; k=(h[1],x,y,(px*on).tobytes(),h[4])
        if k in seen: continue
        seen.add(k); R[h[1]].append((x,y,px,on))
    return R
if __name__=='__main__':
    import cv2; from frames import roompal; P=roompal(2); R=load()
    for c in R:
        L=R[c]; print(c,len(L),[(a[0],a[1],a[2].shape) for a in L[::15]])
        T=[]
        for i in range(0,len(L),max(1,len(L)//24)):
            x,y,px,on=L[i]; im=np.full((200,448,3),(70,40,60),np.uint8)
            H=min(200,y+px.shape[0]); W=min(448,x+px.shape[1]); s=im[max(y,0):H,max(x,0):W]; q=px[max(-y,0):H-y,max(-x,0):W-x]; o=on[max(-y,0):H-y,max(-x,0):W-x]; s[o]=P[q][o]
            im=im[:150,60:330].copy(); cv2.putText(im,str(i),(4,12),0,.4,(255,255,0),1); T.append(im)
        while len(T)%6: T.append(np.zeros_like(T[0]))
        cv2.imwrite(f'/tmp/cc{c}.png',np.vstack([np.hstack(T[k:k+6]) for k in range(0,len(T),6)])[...,::-1])
