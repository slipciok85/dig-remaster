"""a film on plain green -> cut out frames. key.frames(mp4) -> rgb; key.cut(rgb) -> straight rgba, at the size of the film
python3 key.py film.mp4 outdir : all frames as png, and a sheet"""
import cv2,numpy as np,subprocess,os,sys,glob
INK=np.float32((14,13,18))
def frames(f):
    p=subprocess.run(['ffprobe','-v','error','-select_streams','v','-show_entries','stream=width,height','-of','csv=p=0',f],capture_output=True,text=True).stdout.strip().split(','); w,h=int(p[0]),int(p[1]); b=subprocess.run(['ffmpeg','-v','error','-i',f,'-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True).stdout; return np.frombuffer(b,np.uint8).reshape(-1,h,w,3)
def green(a):
    "the plain colour behind, as it is in this frame"
    r=np.concatenate([a[:12].reshape(-1,3),a[:, :10].reshape(-1,3),a[:, -10:].reshape(-1,3)]); return np.median(r,0).astype(np.float32)
def cut(a,bg=None):
    a=a.astype(np.float32); bg=green(a) if bg is None else bg; r,g,b=a[...,0],a[...,1],a[...,2]
    # how much greener than anything on him: 1 for the plain colour, 0 for him. Dark ink lies between: alpha from how much of the green is there
    k=(g-np.maximum(r,b))/max(1.,bg[1]-max(bg[0],bg[2])); al=1-np.clip((k-.04)/.86,0,1)
    # noise of the film in the plain colour goes, and pinholes in him
    solid=(al>.5).astype(np.uint8); n,l,s,_=cv2.connectedComponentsWithStats(solid,connectivity=8); keep=np.zeros(n,bool); keep[1:]=s[1:,4]>60; al=np.where(keep[l]|(cv2.dilate((keep[l]).astype(np.uint8),np.ones((5,5),np.uint8))>0),al,0); n,l,s,_=cv2.connectedComponentsWithStats((al<.5).astype(np.uint8),connectivity=4); small=np.zeros(n,bool); small[1:]=s[1:,4]<10; al=np.where(small[l],1,al); al=np.where(al<.06,0,np.where(al>.94,1,al))
    # take the green out of what is half through
    A=al[...,None]; c=np.where(A>.02,(a-bg*(1-A))/np.maximum(A,.02),INK).clip(0,255); lim=np.maximum(c[...,0],c[...,2])+6; edge=cv2.dilate(((al<.98)).astype(np.uint8),np.ones((5,5),np.uint8))>0; c[...,1]=np.where(edge,np.minimum(c[...,1],lim),c[...,1]); c[...,1]=np.minimum(c[...,1],np.maximum(c[...,0],c[...,2])+2); return np.dstack([c,al*255])
def on(o,bg=(150,120,100)): A=o[...,3:]/255; return o[...,:3]*A+np.float32(bg)*(1-A)
def sheet(P,every=1,k=.3,cols=12,box=None,bg=(150,120,100)):
    R=[]
    for i in range(0,len(P),every):
        o=on(P[i],bg); o=o[box[1]:box[3],box[0]:box[2]] if box else o; o=cv2.resize(o,None,fx=k,fy=k,interpolation=cv2.INTER_AREA).clip(0,255).astype(np.uint8)[...,::-1].copy(); cv2.putText(o,str(i),(4,14),0,.45,(255,255,255),1); R.append(o)
    R+=[np.zeros_like(R[0])]*((-len(R))%cols); return np.vstack([np.hstack(R[i:i+cols]) for i in range(0,len(R),cols)])
ALIAS={"act_brink_slant55":"act_mix_turn55","act_low_side54":"act_mix_land54","act_low_slant54":"act_mix_land54","act_low_back54":"act_mix_land54","act_low_slant53":"act_mix_hole53","act_mag_slant53":"act_mix_hole53","act_low_slant52":"act_mix_com52","act_brink_slant40":"act_mix_back40","act_low_back40":"act_mix_back40","act_mag_slant40":"act_mix_back40","act_brink_slant37":"act_mix_pick37","act_mag_slant37":"act_mix_pick37","act_low_slant37":"act_mix_pick37","act_low_back19":"act_low_bone19","act_low_back20":"act_low_tool20","act_low_back24":"act_low_lever24","act_brink_back8":"act_brink_stuck8","act_brink_slant7":"act_brink_stuck7","act_low_back42":"act_low_clean42","act_mag_slant43":"act_mix_turn43","act_low_slant43":"act_mix_turn43"} # tool.py has worked on them
def film(name):
    "all frames of a film, cut out: n x h x w x 4, uint8"
    F=frames(f'/home/claude/work/drawn/eleven/{ALIAS.get(name,name)}.mp4'); C=np.stack([np.round(cut(f)).astype(np.uint8) for f in F]); C=AFTER[name](C) if name in AFTER else C; return C[::-1] if name in BACK else C
def digs(C):
    "35: the start picture held a second tip of the blade of the one in the middle, at the right of it, and of that of the one at the right, at the left of it; and the heap of the one at the left has a straight end, where the picture ends"
    for i,c in enumerate(C):
        n,l,st,_=cv2.connectedComponentsWithStats((c[...,3]>0).astype(np.uint8),connectivity=8)
        for k in range(1,n):
            x,y,w,h,a=st[k]
            grey=a<3000 and np.ptp(np.median(c[l==k][:,:3],0))<26
            if (x>=1070 and x+w<=1130 and a<6000) or (x>=1000 and 1044<=x+w<=1056 and grey) or (a<2500 and (x<3 or y<3)): c[l==k]=0
        r,g,b=c[...,0].astype(int),c[...,1].astype(int),c[...,2].astype(int); e=(c[...,3]>0)&(r<105)&(g<r*.5+6)&(b<r*.5+6); e[:,130:]=False; low=e.copy(); low[:470]=False; ys,xs=np.nonzero(low)
        if len(ys)>400:
            x0=xs.min(); left=low[:,x0:x0+3].any(1).sum()
            if x0<30 and left>14: # it goes down to the ground in a curve
                R=34; end=ys.max()+1; col=low[:,x0+R]; top=np.nonzero(col)[0].min() if col.any() else ys.min(); H=end-top; X=np.arange(R); lim=end-H*np.sqrt(np.clip(1-(1-(X+.5)/R)**2,0,1))
                for q in X: c[470:max(470,int(round(lim[q]))),x0+q]=0
                c[470:,:x0]=0
        high=e.copy(); high[470:]=False; ys,xs=np.nonzero(high) # what flies away crumbles there
        if len(ys)>60 and xs.min()<22:
            x0=xs.min(); rows=np.nonzero(high[:,x0:x0+2].any(1))[0]
            if len(rows)>13: # a straight edge: there the film ended
                n_=np.arange(rows.min()-14,rows.max()+15); f=x0+4+4.5*(1+np.sin(n_*.15+i))+1.8*(1+np.sin(n_*.34+2.3*i))
                for y_,l_ in zip(n_,f):
                    if 0<=y_<470: v=int(l_); m=(high[y_,:v]|(np.max(c[y_,:v,:3],-1)<60)); c[y_,:v][m]=0
    return C
AFTER={'act_low_slant35':digs,'act_brink_slant38':digs}
BACK={'act_low_slant52','act_low_slant35','act_low_slant28','act_low_slant30','act_low_slant31','act_low_slant32','act_brink_slant9','act_low_back34','act_low_back39'} # he has something in his hands in the first picture, and stands there with empty hands in the last one: they run backwards
if __name__=='__main__':
    F=frames(sys.argv[1]); print(F.shape); bg=np.median([green(f) for f in F[::10]],0); print('green',bg); o=sys.argv[2]; os.makedirs(o,exist_ok=True); print('ok')
