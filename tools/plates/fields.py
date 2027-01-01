"the numbers of the fields of 8 x 8 pixels that a place shows, out of the dumps of the test game (command X): /tmp/dump/<room>_live.raw and <room>_0.raw"
import struct,numpy as np
def read(f):
    b=open(f,'rb').read(); w,h,top,x0=struct.unpack_from('<4i',b); pal=np.frombuffer(b,np.uint8,768,16).reshape(256,3); return np.frombuffer(b,np.uint8,w*h,16+768).reshape(h,w),x0,top,pal
def number(p,cx,cy):
    n=2166136261^((cy<<16|cx)&0xffffffff)
    for v in p.ravel().tolist(): n=((n^v)*16777619)&0xffffffff
    return n or 1
def changed(live,empty,x0,y0):
    "fields that differ from the empty place: {(cx,cy): number}; x0, y0: what the live picture begins with in the room"
    R={}
    for cy in range(-(-y0//8),(y0+live.shape[0])//8):
        for cx in range(-(-x0//8),(x0+live.shape[1])//8):
            a=live[cy*8-y0:cy*8-y0+8,cx*8-x0:cx*8-x0+8]; b=empty[cy*8:cy*8+8,cx*8:cx*8+8]
            if a.shape==(8,8) and b.shape==(8,8) and (a!=b).any(): R[cx,cy]=number(a,cx,cy)
    return R
