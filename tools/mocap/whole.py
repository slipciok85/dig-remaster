"the mean step of a stretch, whole body. Halves of left and right are put together, so both sides move alike. phase 0: right heel furthest ahead"
from all import *
N=48
def cycle(f,W):
    t,J=load(f); fw,rt=frame(J); up=np.array([0,1.,0]); H=J['Hips']; X=lambda n:((J[n]-H)*fw).sum(1); Y=lambda n:J[n][:,1]; Z=lambda n:-((J[n]-H)*rt).sum(1)
    ang=lambda a,b:(lambda q:q-360*np.round(np.median(q)/360))(np.degrees(np.unwrap(np.arctan2(X(b)-X(a),-(Y(b)-Y(a))))))
    yaw=lambda l,r:np.degrees(np.arctan2(X(r)-X(l),Z(r)-Z(l)))   # right side ahead: positive
    roll=lambda l,r:np.degrees(np.arctan2(Y(r)-Y(l),Z(r)-Z(l)))
    A={}
    for S in('Right','Left'):
        A[S+'thigh']=ang(S+'Thigh',S+'Shin'); A[S+'knee']=A[S+'thigh']-ang(S+'Shin',S+'Foot'); A[S+'foot']=ang(S+'Foot',S+'Toe'); A[S+'toe']=ang(S+'Toe',S+'ToeTip')
        A[S+'upper']=ang(S+'Arm',S+'ForeArm'); u=J[S+'Arm']-J[S+'ForeArm']; w=J[S+'Hand']-J[S+'ForeArm']; q=J[S+'Finger3Proximal']-J[S+'Hand']; un=lambda v:v/np.linalg.norm(v,axis=1,keepdims=True); A[S+'elbow']=180-np.degrees(np.arccos((un(u)*un(w)).sum(1))); A[S+'wrist']=ang(S+'Hand',S+'Finger3Proximal')-ang(S+'ForeArm',S+'Hand'); A[S+'ankle']=Y(S+'Foot'); A[S+'ax']=X(S+'Foot')
    A['pelvis']=yaw('LeftThigh','RightThigh'); A['drop']=roll('LeftThigh','RightThigh'); A['chest']=yaw('LeftArm','RightArm'); A['tip']=roll('LeftArm','RightArm')
    lean=lambda a,b:np.degrees(np.arctan2(X(b)-X(a),Y(b)-Y(a))); A['belly']=lean('Hips','Spine2'); A['back']=lean('Spine2','Neck'); A['w']=np.stack([Z('RightArm')-Z('LeftArm'),Z('RightThigh')-Z('LeftThigh')],0).T.mean(1); A['neck']=lean('Neck','Head'); A['skull']=lean('Head','HeadTip'); A['hip']=(Y('RightThigh')+Y('LeftThigh'))/2; A['trunk']=lean('Hips','Neck'); A['head']=lean('Neck','HeadTip'); st=slice(int(1.*FPS),int(1.6*FPS)); A['trunk']=A['trunk']-A['trunk'][st].mean(); A['head']=A['head']-A['head'][st].mean(); s=gf(H,FPS*.8,axis=0); A['side']=-((H-s)*rt).sum(1)
    sp=np.linalg.norm(np.gradient(gf(H,FPS*.3,axis=0),axis=0)[:,[0,2]],axis=1)*FPS
    pk,_=find_peaks(X('RightFoot'),distance=int(.45*FPS),prominence=10); C={n:[] for n in A}; per=[]
    for i,j in zip(pk[:-1],pk[1:]):
        if not any(a<=i/FPS and j/FPS<=b for a,b in W): continue
        per.append((j-i)/FPS)
        for n in A: C[n].append(np.interp(np.linspace(i,j,N,endpoint=False),np.arange(len(A[n])),A[n]))
    sel=lambda v:np.concatenate([v[int(a*FPS):int(b*FPS)] for a,b in W]); print('width shoulders %.0f hips %.0f'%(np.median(Z('RightArm')-Z('LeftArm')),np.median(Z('RightThigh')-Z('LeftThigh')))); L={n:float(np.median(np.linalg.norm(J[b]-J[a],axis=1))) for n,a,b in(('thigh','RightThigh','RightShin'),('shin','RightShin','RightFoot'),('upper','RightArm','RightForeArm'),('fore','RightForeArm','RightHand'))}
    C={n:np.mean(v,0) for n,v in C.items()}; sm=lambda v:np.fft.irfft(np.fft.rfft(v)*(np.arange(N//2+1)<=7),N); half=lambda v:np.roll(v,N//2); D={}
    for n in('thigh','knee','foot','toe','upper','elbow','wrist','ankle','ax'): D[n]=sm((C['Right'+n]+half(C['Left'+n]))/2); 
    for n in('pelvis','drop','chest','tip','side'): D[n]=sm((C[n]-half(C[n]))/2)
    for n in('belly','back','neck','skull','hip','trunk','head'): D[n]=sm((C[n]+half(C[n]))/2)
    print(f,'steps',len(per),'time',np.mean(per).round(3),'speed',sel(sp).mean().round(0)); return D,L,float(np.mean(per)),float(sel(sp).mean())
if __name__=='__main__':
    R=dict(brisk=cycle('in/01walkforward_walkspline.fbx',((16.4,19.0),)),calm=cycle('in/01walkforward_walkspline.fbx',((2.6,6.),(8.6,10.3),(11.4,14.4))),spot=cycle('in/02-walkforward.fbx',((5,9),(12.2,15.3))),run=cycle('in/04-running-out-of-frame.fbx',((5.,8.1),)),jog=cycle('in/04-running-out-of-frame.fbx',((10.2,13.6),)),mill=cycle('in/05-running-treadmill.fbx',((5.,8.1),(10.4,13.6)))); pickle.dump(R,open('whole.pkl','wb'))
    for k,(D,L,T,V) in R.items():
        print('==',k,'leg',round(L['thigh']+L['shin'],1))
        for n,v in D.items(): print('  %-7s'%n,' '.join('%5.0f'%x if n not in('hip','side','drop','tip','pelvis','chest','ankle') else '%5.1f'%x for x in v[::4]))
