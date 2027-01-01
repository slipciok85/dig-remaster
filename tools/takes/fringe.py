"""A thing that flies is drawn as a smear, and what the green left at its rim is pink: it gets the colour of the thing itself.
python3 fringe.py   (once, after actfilm.py act_low_back39)"""
import numpy as np,sys
WHAT={'act_low_back39.0':({34:(466,200,648,360),35:(205,0,352,142),36:(60,130,186,200)},(214,198,146))} # clip -> its smears and where they are, the colour of the bone
def clean(clip,I,c):
    f='/home/claude/work/drawn/out/%s.npz'%clip; z=dict(np.load(f)); D=z['D'].copy(); c=np.float32(c); n=0
    for i in I:
        d=D[i].astype(np.float32); r,g,b=d[...,0],d[...,1],d[...,2]; a=np.maximum(d[...,3],1.)
        light=(.3*r+.59*g+.11*b); x0,y0,x1,y1=I[i]; there=np.zeros(r.shape,bool); there[y0:y1,x0:x1]=True; pink=(d[...,3]>0)&there&((b>g*.80)|(g>r*.95))&(light/a*255>90)
        o=light[...,None]*(c/(.3*c[0]+.59*c[1]+.11*c[2])); D[i][pink,:3]=np.minimum(o,d[...,3:4])[pink].round().astype(np.uint8); n+=int(pink.sum())
    z['D']=D; np.savez_compressed(f,**z); print(clip,n,'points')
if __name__=='__main__':
    for c,(I,k) in WHAT.items(): clean(c,I,k)
