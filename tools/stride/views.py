"every direction a person walks in: the figure, how its moments fit the pictures of the game, and where its hips are on them"
from slant import *
import side,slant_cfg,rig,front,front_cfg,run_cfg
class V: pass
STEP={'1':.24,'2':.5}
def shorter(v,a):
    "the same figure with steps of a times the length"
    g=v.S.g
    if hasattr(g,'fit'): g.stride*=a; g.arm*=a; g.small=a; g.fit(); v.S.cfg=dict(v.S.cfg,ease=v.S.cfg.get('ease',1.)*a); return v
    g.stride*=a; g.arm*=a; g.bob*=a; g.lift*=.45+.55*a; g.pitch=[(p,q*a) for p,q in g.pitch]; v.S.cfg=dict(v.S.cfg,ease=v.S.cfg.get('ease',1.)*a); return v
def make(name):
    if name[-1] in STEP: return shorter(make(name[:-1]),STEP[name[-1]])
    v=V(); v.name=name
    c=slant_cfg.CFG.get(name) or front_cfg.CFG.get(name) or run_cfg.CFG[name]; v.S=front.Front(c) if 'body' in c and 'soft' in c['body'] else Slant(c); v.base=c.get('made',c.get('base'))
    v.c=c; v.states=len(arts_states(v.base)); return v
def arts_states(i): return rig.states(i)
def frames(v,phases,state=0):
    "drawings of these phases: (RGBA uint8 premultiplied, left, top) in pixels of the base painting"
    S=v.S; o=[]
    if state:
        t=S.B; keep=(t.C,t.A); d=rig.swapped(v.base,state); b=rig.swapped(v.base,0); m=np.pad(np.abs(d-b).max(2)>0,PAD)[:S.h,:S.w]; D=np.pad(d,((PAD,PAD),(PAD,PAD),(0,0)))[:S.h,:S.w]; m=np.pad(m,((0,S.h-m.shape[0]),(0,S.w-m.shape[1]))); D=np.pad(D,((0,S.h-D.shape[0]),(0,S.w-D.shape[1]),(0,0))); t.C=np.where(m[...,None],plain(D),t.C)
    big=(S.h+60,S.w+260)
    for p in phases:
        q=S.draw(p%1,shape=big,shift=(-130,-30)); q=np.clip(np.round(q),0,255).astype(np.uint8); q[q[...,3]<3]=0; q[...,:3]=np.minimum(q[...,:3],q[...,3:]); o.append((q,-130-PAD,-30-PAD))
    if state: t.C,t.A=keep
    return o
def trim(q,x,y): on=q[...,3]>0; ys=np.where(on.any(1))[0]; xs=np.where(on.any(0))[0]; a,b,c,d=ys[0],ys[-1]+1,xs[0],xs[-1]+1; return q[a:b,c:d],x+int(c),y+int(a)
