"""The composed pictures of a costume, as the game itself has put them together (written by a test build: `F costume 0`), and the key under which the game finds the painting of one."""
import struct,numpy as np
def safe(f):
    "costume -> list of (animation, x, y, colours, where there is something); a file that was cut off in the middle does no harm"
    d=open(f,'rb').read(); a=0; R={}
    while a+36<=len(d):
        m,c,x,y,w,h,heads,an,_=struct.unpack_from('<9i',d,a)
        if a+36+heads*76+2*w*h>len(d): break
        a+=36+heads*76; px=np.frombuffer(d,np.uint8,w*h,a).reshape(h,w); a+=w*h; on=np.frombuffer(d,np.uint8,w*h,a).reshape(h,w)>0; a+=w*h; R.setdefault(c,[]).append((an,x-500,y-340,px,on))
    return R
def key32(c,px,on,x,y):
    m=0xffffffff; k=2166136261^c
    for v in (on.shape[1],on.shape[0],x+999,y+999): k=((k*16777619)&m)^v
    for v in np.where(on,px,0).ravel().tolist(): k=((k^v)*16777619)&m
    return k
