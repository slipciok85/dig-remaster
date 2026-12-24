import numpy as np,struct,cv2
def load():
    d=open('/home/claude/work/depth/rooms.bin','rb').read(); i=0; R={}
    while i+40<=len(d):
        h=struct.unpack('<10i',d[i:i+40]); i+=40; pal=np.frombuffer(d[i:i+768],np.uint8).reshape(256,3); i+=768; w=h[5]
        a=np.frombuffer(d[i:i+200*w],np.uint8).reshape(200,w); i+=200*w; z=np.frombuffer(d[i:i+200*w],np.uint8).reshape(200,w); i+=200*w
        b=np.frombuffer(d[i:i+h[7]*44],'<i4').reshape(-1,11); i+=h[7]*44
        W=max(h[2],w); r=R.setdefault(h[1],dict(w=W,h=h[3],img=np.zeros((200,W,3),np.uint8),z=np.zeros((200,W),np.uint8),got=np.zeros(W,bool),boxes=b,top=h[8]))
        x=max(0,h[4]); n=min(w,W-x); r['img'][:,x:x+n]=pal[a[:,:n]]; r['z'][:,x:x+n]=z[:,:n]; r['got'][x:x+n]=1
    for k in(15,27,52,55,73,85,88,105): R[k]=tall(k)
    return R
def tall(k): # higher than the screen: the whole of it
    import glob; p='/home/claude/work/depth/tall/%d_'%k; d=open(p+'0.raw','rb').read(); img=z=boxes=None; got=None
    for f in sorted(glob.glob(p+'z*.raw')):
        b=open(f,'rb').read(); w,h,top,x0,W,H,n,_=struct.unpack('<8i',b[:32]); m=np.frombuffer(b[32:32+w*h],np.uint8).reshape(h,w)
        if z is None: z=np.zeros((H,W),np.uint8); got=np.zeros(W,bool); boxes=np.frombuffer(b[32+w*h:32+w*h+n*44],'<i4').reshape(-1,11)
        q=min(w,W-x0); z[:,x0:x0+q]=m[:H,:q]; got[x0:x0+q]=1
    hd=len(d)-W*H; pal=np.frombuffer(d[hd-768:hd],np.uint8).reshape(256,3); return dict(w=W,h=H,img=pal[np.frombuffer(d[hd:],np.uint8).reshape(H,W)].copy(),z=z,got=got,boxes=boxes,top=0)
