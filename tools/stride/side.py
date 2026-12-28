"the side view of a man made of one painting of a stride: near leg and near arm are used twice, the far ones without the pocket and darker"
from rig import *
from gait import gait_
sys.path.insert(0,'/home/claude/work/gait')
import layers
def P0(p): return np.array(p,np.float64)+PAD
def GB(m,s): return cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),s)[...,None]
class Side:
    def __init__(s,i,cfg):
        s.cfg=cfg; q=np.pad(art(i),((PAD,PAD),(PAD,PAD),(0,0))); s.q=q; L,J,lab=layers.split(i,PAD); s.h,s.w=lab.shape; J={k:v.astype(np.float64) for k,v in J.items()}; s.J=J; s.src=L; P=lambda k:np.array(cfg[k],np.float64)+PAD
        L['near_leg']=s.clean(L['near_leg'],'near_leg')
        # the leg: pocket off for the other one
        near=L['near_leg']
        if 'pelvis' in cfg: # the hips, also where a hand or the shirt lies over them
            own=(lab==3)&(q[...,3]>250); own=nd.binary_erosion(own,iterations=5)&~(plain(q)[...,2]>70); low=GBl(poly([(-90,cfg['hem']),(500,cfg['hem']),(500,900),(-90,900)],near.shape[:2]) if 0 else mask(np.array([(-90,cfg['hem']),(500,cfg['hem']),(500,900),(-90,900)],np.float64)+PAD,near.shape[:2]),1.); near=over(near*low[...,None],cloth(q,spline(P('pelvis'),closed=True),cfg['trousers'],cfg.get('line',3.2),own=own,lineless=P('nopelvisline')))
        leg=near.copy()
        if 'pocket' in cfg:
            m=poly(P('pocket'),leg.shape[:2])>0; leg=smoothfill(leg,m); leg=outlined(leg,cfg.get('line',3.2),where=cv2.dilate(m.astype(np.uint8),np.ones((9,9),np.uint8)))
        hip=J['nl'][0]; top=np.ones(leg.shape[:2],np.uint8)*255; Y,X=np.mgrid[:s.h,:s.w]; r=cfg.get('hipround',23); up=(Y<hip[1])&(np.hypot(X-hip[0],Y-hip[1])>r); top[up]=0; leg=cut(leg,cv2.GaussianBlur(top,(3,3),0))
        s.nl=np.vstack([J['nl'][:3],[P('ballat'),P('toe')]]); s.near=Limb(near,s.nl,fix=cfg.get('fix',40),soft=cfg.get('soft',(24,12,12))); s.far=Limb(leg,s.nl,soft=cfg.get('soft',(24,12,12)),tone=cfg['fartone'])
        s.narm=Limb(L['near_arm'],J['na'],fix=cfg.get('armfix',26),soft=(15,8))
        s.farm=Limb(outlined(L['near_arm'],cfg.get('line',3.2),where=(plain(L['near_arm']).max(2)<100)&(Y<J['na'][1][1])),J['na'],soft=(15,8),tone=cfg.get('farmtone',(.9,.88,.88)))
        t=L['torso'].copy(); P=lambda k:np.array(cfg[k],np.float64)+PAD
        if 'shirt' in cfg:
            sh=t.shape[:2]; o=cloth(s.q,spline(P('shirt'),closed=True),cfg['cloth'],cfg.get('line',3.2)); head=cut(s.q,mask(P('head'),sh)); t=over(o,head)
        s.root=np.array([hip[0],hip[1]]); s.torso=Rigid(t,s.root)
        Jn=J['nl']; T=np.hypot(*(Jn[1]-Jn[0])); S=np.hypot(*(Jn[2]-Jn[1])); up=cfg['sole']+PAD-Jn[2][1]; s.g=gait_(T,S,up,cfg.get('ball',46),cfg.get('heel',10),cfg.get('stride',400),**cfg.get('gait',{})); s.foot0=np.arctan2(Jn[3][1]-Jn[2][1],Jn[3][0]-Jn[2][0]); s.footL=0
    def clean(s,q,n):
        "no skin of the arm behind on the body: what is left of it goes, and the edge gets its line back"
        c=plain(q); a=q[...,3]; Y=np.mgrid[:s.h,:s.w][0]; skin=(c[...,0]>110)&(c[...,2]>48)&(c[...,0]-c[...,2]<150)&(a>0)&(Y>s.cfg.get('collar',108)+PAD)
        if skin.sum()<20: return q
        g=cv2.dilate(skin.astype(np.uint8),np.ones((5,5),np.uint8))>0; m=((a>127)&~g).astype(np.uint8); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))); k,l,st,_=cv2.connectedComponentsWithStats(m,connectivity=4); m=l==1+st[1:,4].argmax(); near=cv2.dilate(skin.astype(np.uint8),np.ones((21,21),np.uint8))>0; keep=np.where(near,m,a>0); o=q*keep[...,None]; o[...,3]=np.where(near&m,255,o[...,3]); o[...,:3]=plain(q)*(o[...,3:]/255); return outlined(o.astype(np.float32),s.cfg.get('line',3.2),where=near)
    def legJ(s,ph,at):
        H,K,A,p=s.g.leg(ph); f=lambda v:np.array([at[0]-v[0],at[1]+H[1]-v[1]]); M=rot(p); t=p if p>0 else min(0.,p+np.radians(40)) if ph%1<=s.g.off else p*min(1.,(ph%1-s.g.off)/.14+.25); ball=f(A)+M@(s.nl[3]-s.nl[2]); return np.array([f(H),f(K),f(A),ball,ball+rot(t)@(s.nl[4]-s.nl[3])])
    def armJ(s,ph,k,at):
        J=s.J[k]; a,e=s.g.swing(ph); l=[np.hypot(*(J[i+1]-J[i])) for i in range(3)]; d=lambda t:np.array([-np.sin(t),np.cos(t)]); T=[np.array(at,np.float64)]; T.append(T[-1]+l[0]*d(a)); T.append(T[-1]+l[1]*d(a+e)); T.append(T[-1]+l[2]*d(a+e+s.cfg.get('wrist',.06))); return np.array(T)
    def draw(s,near,shape=None,shift=(0,0),lean=None):
        "near: phase of the near leg. The hip rises and falls, the ground stays where it is in the painting"
        h,w=shape or (s.h,s.w); Y,X=np.mgrid[:h,:w].astype(np.float32); X=X+shift[0]; Y=Y+shift[1]; far=(near+.5)%1; g=s.g; sole=s.cfg['sole']+PAD; lean=np.radians(s.cfg.get('lean',2.)) if lean is None else lean
        hip=np.array([s.root[0],sole-g.hip(near)]); M=rot(-lean); tw=s.cfg.get('twist',5.); an=np.degrees(g.swing(near)[0])/g.arm; af=np.degrees(g.swing(far)[0])/g.arm
        na=hip+M@(s.J['na'][0]-s.root)+[-tw*an,0]; fa=hip+M@(P0(s.cfg['farshoulder'])-s.root)+[-tw*af,0]
        o=np.zeros((h,w,4),np.float32); o=over(o,s.farm.draw(s.armJ(far,'na',fa),X,Y)); o=over(o,s.far.draw(s.legJ(far,hip+np.array(s.cfg.get('farhip',(3,2)))),X,Y)); o=over(o,s.near.draw(s.legJ(near,hip),X,Y,body=0.)); o=over(o,s.torso.draw(hip,-lean,X,Y)); o=over(o,s.narm.draw(s.armJ(near,'na',na),X,Y,body=-lean)); return o
CFG={51:dict(sole=506,pocket=[(112,276),(152,276),(152,306),(140,350),(98,344),(98,330)],fartone=(.82,.78,.8),cloth=(23,23,58),shirt=[(104,101),(92,108),(82,120),(77,138),(78,158),(81,176),(85,196),(89,214),(124,216),(159,213),(165,196),(171,174),(176,150),(178,126),(173,106),(163,93),(150,82),(136,89),(120,97)],head=[(-60,-60),(320,-60),(320,66),(152,81),(147,86),(136,92),(120,99),(104,104),(98,103),(96,96),(60,84),(-60,84)],pelvis=[(94,196),(92,215),(91,235),(92,250),(95,264),(108,288),(140,288),(156,277),(163,263),(166,247),(165,230),(161,212),(158,196),(125,194)],nopelvisline=[(70,236),(110,236),(152,268),(152,310),(70,310)],hem=258,trousers=(203,84,8),farshoulder=(112,120),ballat=(56,497),toe=(24,500))}
def sheet(S,n=12,cols=6,z=.62,v=90,start=0.):
    T=[]
    for k in range(n):
        q=S.draw((start+k/n)%1); im=bg(q,v); cv2.putText(im,'%d'%k,(6,20),0,.6,(255,255,255),1); T.append(cv2.resize(im,None,fx=z,fy=z,interpolation=cv2.INTER_AREA))
    return np.vstack([np.hstack(T[i:i+cols]) for i in range(0,n,cols)])
if __name__=='__main__':
    import time; t=time.time(); S=Side(51,CFG[51]); print('made',round(time.time()-t,1)); t=time.time(); im=sheet(S); print('drawn',round(time.time()-t,1)); cv2.imwrite('/tmp/w.jpg',im[...,::-1],[1,92])
