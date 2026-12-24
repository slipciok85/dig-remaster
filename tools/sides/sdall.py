import sys; sys.path.insert(0,'/tmp'); sys.path.insert(0,'/home/claude/work/depth')
from sd import *; import struct
def pals():
    d=open('/home/claude/work/depth/rooms.bin','rb').read(); i=0; P={}
    while i+40<=len(d):
        h=struct.unpack('<10i',d[i:i+40]); i+=40; pal=np.frombuffer(d[i:i+768],np.uint8).reshape(256,3); i+=768; w=h[5]; P.setdefault(h[1],pal); i+=400*w+h[7]*44
    return P
def picture(r,R,P):
    k,w,h,re,_=r; seen=h>>16; h&=0xffff; v=planes(r); kind=v[1]>>1; sx=v[0].astype(int)|((v[1]&1).astype(int)<<8); sy=np.mgrid[0:h,0:re*2][0]+v[2].astype(int)-128
    kk=k if k<1000 else k-1000
    if kk not in R: return None
    im=R[kk]['img']; H=im.shape[0]; W=im.shape[1]; o=np.zeros((h,re*2,3),np.uint8); o[kind==1]=P[kk][v[0][kind==1]]; ok=(kind==0)&(sy>=0)&(sy<H)&(sx<W); o[ok]=im[sy[ok],sx[ok]]; o[(kind==2)|(kind==3)]=(255,0,255)
    return o,im
if __name__=='__main__':
    R=load(); P=pals(); T=[]
    for r in read():
        q=picture(r,R,P)
        if q is None: print('no',r[:3]); continue
        o,im=q; h=min(200,o.shape[0]); re=r[3]; s=np.zeros((200,2*re+100,3),np.uint8); s[:h,:re]=o[:h,:re]; s[:h,re:re+48]=im[:h,2:50]; s[:h,re+52:re+100]=im[:h,-50:-2]; s[:h,re+100:]=o[:h,re:]
        s=cv2.resize(s,None,fx=1.6,fy=1.6,interpolation=0).copy(); cv2.putText(s,str(r[0])+('s' if r[2]>>16 else ''),(4,14),0,.5,(255,255,0),1); T.append(s)
    print(len(T)); T+=[T[0]*0]*(-len(T)%5)
    for p in range(0,len(T),30): cv2.imwrite(f'/tmp/sp/sdall{p//30}.jpg',np.vstack([np.hstack(T[i:i+5]) for i in range(p,min(p+30,len(T)),5)])[...,::-1],[1,90])
