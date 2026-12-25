import sys; from scene import *
def bay(o,c=(114.,131.5,64.,24.5,20,-15,-3)):
    'the carrier in its place: in the dark, light only comes over the edge from the left'
    X,Y,w,h=c[:4]; m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.int32([u(p)*16 for p in ((113,115),(124,107),(163,106),(178,111),(181,119),(178,125),(163,130),(116,131))])],255,cv2.LINE_AA,4); m=cv2.GaussianBlur(m,(0,0),2.5).astype(np.float32)[...,None]/255; o[:]=o*(1-m)+np.float32([40,36,33])*m
    m=np.zeros((H,W),np.uint8)
    for a,b in ((122,133),(151,162)): cv2.fillPoly(m,[np.int32([u(p)*16 for p in ((a,122),(b,122),(b,132),(a,132))])],255,cv2.LINE_AA,4)
    m=cv2.GaussianBlur(m,(0,0),1.5).astype(np.float32)[...,None]/255; o[:]=o*(1-m)+np.float32([14,11,10])*m
    v=pig3.view(*c[4:],900,700,.62,450,350,ss=2); a=v[...,3]>90; ys,xs=np.where(a); v=v[ys.min():ys.max()+1,xs.min():xs.max()+1]; v=cv2.resize(v,(int(w*KX),int(h*KY)),interpolation=cv2.INTER_AREA); vh,vw=v.shape[:2]
    yy,xx=np.mgrid[0:vh,0:vw].astype(np.float32); f=yy/vh+.28*xx/vw; g=np.interp(f,[0,.30,.38,.52,1.2],[1.1,1.0,.66,.36,.2]).astype(np.float32); g=np.floor(g*7+.5)/7*.5+g*.5
    x=int(X*KX); y=int(Y*KY)-vh; p=o[y:y+vh,x:x+vw]; p[:]=v[...,:3]*g[...,None]*1.12*np.float32([1.05,1.,.95])+p*(1-v[...,3:]/255)
if __name__=='__main__':
    from room import room as board
    b=P[np.asarray(board(2)).clip(0,255)][:200,:448,::-1].astype(np.uint8); bg=cv2.resize(b,(W,H),interpolation=cv2.INTER_CUBIC).astype(np.float32); o=bg.copy(); bay(o)
    c=np.s_[380:760,360:960]; org=cv2.resize(b,(W,H),interpolation=cv2.INTER_NEAREST); cv2.imwrite('/tmp/v.png',cv2.resize(np.hstack([org[c],o[c].clip(0,255).astype(np.uint8)]),None,fx=1.6,fy=1.6,interpolation=cv2.INTER_CUBIC))
