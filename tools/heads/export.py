from helm import *; import struct,zlib,sys
BASE={w:np.array(Image.open(w+'.png').convert('RGBA')).astype(np.float32) for w in PEOPLE}
EY=.40   # where the eyes are, from the hair to the end of the neck
def render(who,r,c,mir,cx,top,tall,fade=True,longer=False):
    'the head in the window at 4 x 4 pixels a cell, premultiplied'
    a=BASE[who][r*512:r*512+512,c*512:c*512+512].copy(); _,x0,y0,x1,y1=cell(who,r,c)
    if longer: # the neck goes on, down to whatever is worn
        q=int(y1-34); row=a[q-6:q].mean(0); al=(row[:,3]>200)
        if al.any():
            w_=al.astype(np.float32); bl=cv2.GaussianBlur((row[:,:3]*w_[:,None])[None],(0,0),26)[0]/np.maximum(cv2.GaussianBlur(w_[None],(0,0),26)[0],.01)[:,None]; lum=bl.mean(1); m_=np.percentile(lum[al],80); col=bl*np.maximum(1,.86*m_/np.maximum(lum,1))[:,None]; sk=tint(who); col=.25*col+.75*col.mean(1,keepdims=True)*sk/sk.mean()
            for y in range(q,min(512,q+118)):
                t=min(1,(y-q)/14); old=a[y].copy(); a[y,:,:3]=np.where(al[:,None],old[:,:3]*(1-t)*(old[:,3:]>200)+col*(1-(1-t)*(old[:,3:]>200)),old[:,:3]); a[y,:,3]=np.where(al,255*np.clip((q+118-y)/46,0,1),0 if y>q+4 else old[:,3])
    elif fade: # the neck runs out into the neck of the body, its own lower contour is cut off
        t=np.clip((y1-26-np.arange(512))/30,0,1)[:,None]; a[...,3]*=t
    a[...,:3]*=a[...,3:]/255; h0=439. ; sy=tall/h0*4; sx=tall/h0*ASP*4; bx=(x0+x1)/2
    a=cv2.GaussianBlur(a,(0,0),max(.1,.42/sy)); M=np.float32([[-sx if mir else sx,0,cx*4+(bx*sx if mir else -bx*sx)-.5],[0,sy,top*4-y0*sy-.5]])
    return cv2.warpAffine(a,M,(BW*4,BH*4),flags=cv2.INTER_LINEAR)
def lowres(im,pal,allowed,skin,cut=118):
    b=cv2.resize(im,(BW,BH),interpolation=cv2.INTER_AREA); al=b[...,3]; q=b[...,:3]/np.maximum(al,1)[...,None]*255; o=np.zeros((BH,BW),np.uint8); al2=sorted(allowed); T=pal[al2].astype(float)
    # the skin of the new head is brought to the skin of the old one
    ys,xs=np.where(al>cut)
    for y,x in zip(ys,xs): o[y,x]=al2[int((((T-q[y,x])*[.6,1,.5])**2).sum(1).argmin())]
    return o
MOS={}; IM={}; IL=[]; EN=[]
def image(key,make,mouths=1):
    if key not in IM:
        IM[key]=len(IL); first=make(0)
        for m in range(mouths): im=make(m); IL.append((im[0],)+first[1:]+(mouths if m==0 else 1,))
    return IM[key]
MO=dict(low={194},brink={208,209},old={208,209,210})
def mouth(who,p):
    z=12 if who=='mag' else 11; q=p[8:z]; h,s_,e=WHO[who]; m=clean(who,p)[8:z]
    if who=='mag':
        f=cv2.morphologyEx(isin(q,s_).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,5),np.uint8))>0; return int((f&(q>0)&~isin(q,s_|h)).sum())
    return int((isin(q,MO[who])&m).sum())
SKT={'low':np.array([227,135,115.]),'brink':np.array([227,135,107.]),'mag':np.array([215,135,107.]),'old':np.array([227,135,107.])}
def tint(who):
    a=BASE[who][512:1024,:512]; m=(a[...,3]>250)&(a[...,0]>170)&(a[...,0]-a[...,2]>60); return np.median(a[m][:,:3],0)
TINT={w:np.clip((SKT[w]*.55+tint(w)*.45)/tint(w),.6,1.6) for w in PEOPLE}; print({w:t.round(2) for w,t in TINT.items()})
def colour(who,im): im=im.copy(); im[...,:3]=np.minimum(im[...,:3]*TINT[who],im[...,3:]); return im
def main():
    U,R=pickle.load(open('p.pkl','rb')); small=pickle.load(open('small.pkl','rb'))
    import extra; U2,R2=extra.extra(); U=dict(U); U.update(U2); R=dict(R); R.update(R2)
    # the usual look of a closed mouth, for every person and view
    from collections import defaultdict
    base=defaultdict(lambda:defaultdict(int))
    for k,((r,c,mir,cx,top),_,_v) in R.items():
        if r<3:
            for t in U[k]:
                if C[(t[0],t[1])].shape[0]<16: base[k[0],r,t[0]][mouth(k[0],patch(*U[k][0]))]+=1
    for k,v in base.items():
        if sum(v.values())>12: print(k,dict(sorted(v.items())))
    base={k:sorted(q for q,n in v.items() for _ in range(n))[int(sum(v.values())*.3)] for k,v in base.items()}
    for k,((r,c,mir,cx,top),d,_v) in R.items():
        who=k[0]; p=patch(*U[k][0]); talk=[t for t in U[k] if C[(t[0],t[1])].shape[0]<16]
        mo=0
        if r<3 and len(talk)*2>=len(U[k]):
            n=mouth(who,p)-base[who,r,talk[0][0]]; mo=0 if n<=1 else 1 if n<=3 else 2
        MOS[who,r,mo]=MOS.get((who,r,mo),0)+len(U[k])
        cx2=round(cx*2)/2; sm=small.get((who,U[k][0][0]),1.); hair,skin,ex=WHO[who]
        def make(m,r=r,c0=c,mir=mir,cx2=cx2,who=who,top=top,sm=sm):
            c=m if r<3 else c0; im=colour(who,render(who,r,c,mir,cx2,top,TALL[who]*sm)); full=colour(who,render(who,r,c,mir,cx2,top,TALL[who]*sm,True,r<3 or c0<2)); lo=lowres(im,P[15],hair|skin|(ex if who=='low' else set())|({201} if who=='low' else {216} if who=='brink' else set()),skin,80); al=cv2.resize(full[...,3],(BW,BH),interpolation=cv2.INTER_AREA); nk=(al>50)&(lo==0); nk[:2+int(CHIN[who]*sm)-1]=False; rf=P[15][lo]; lo[nk]=255; return full,lo,rf,who
        i=image((who,r,0 if r<3 else c,mir,cx2,sm),make,4 if r<3 else 1)
        m=clean(who,p); b=boxof(who,p); er=m.copy(); er[2+int(round(CHIN[who]*sm)):]=False; er[:,:max(0,b[0]-1)]=False; er[:,b[1]+1:]=False
        cn,_=cv2.findContours(er.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); f_=np.zeros(er.shape,np.uint8); cv2.drawContours(f_,cn,-1,1,-1); er=er|((f_>0)&(p>0))
        ch=2+int(round(CHIN[who]*sm)); dn=0
        if who=='mag' and r!=3: # her hair can hang a line lower
            lowr=isin(p,hair); lowr[:ch-1]=False; lowr[ch+2:]=False; lowr[:,:max(0,b[0]-2)]=False; lowr[:,b[1]+2:]=False
            if lowr.sum()>=3: er=er|lowr; dn=1; er=np.vstack([er[1:],er[:1]*0]) # so the head stands a line lower
        if er.sum()<46 and k[0]=='low' and any(t[0]==204 for t in U[k]): # strange light on his face
            q=(p>0); q[:2]=False; q[ch-1:]=False; q[:,:max(0,b[0]-1)]=False; q[:,b[1]+1:]=False; er=er|q
        for (c0,m0,x,y) in U[k]: EN.append((c0,m0,x-4,y-2+dn,i,er))
    n0=len(EN)
    z=pickle.load(open('helm.pkl','rb')); views=[]
    for k,v in z:
        who=k[0]
        for (c0,m0,x,y) in v:
            r_=opening(c0,m0); O,(fx,fy,fw,fh),face=r_; W=C[(c0,m0)].shape[1]; q,o=rgb(c0,m0); q,o=q[:24],o[:24]
            X0,Y0=fx+fw//2-9,fy-4  # window
            win=np.zeros((BH,BW),bool); src=np.zeros((BH,BW),bool)
            for j in range(BH):
                for i in range(BW):
                    if 0<=Y0+j<24 and 0<=X0+i<W: win[j,i]=O[Y0+j,X0+i]; src[j,i]=o[Y0+j,X0+i]
            f=win.astype(np.uint8); f=cv2.morphologyEx(f,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); cn,_=cv2.findContours(f,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); f2=np.zeros_like(f); cv2.drawContours(f2,cn,-1,1,-1); fill=(f2>0)&src
            ys,xs=np.where(face); cols=np.where(o.any(0))[0]; mid=(cols[0]+cols[-1]+1)/2; ocx=np.where(O.any(0))[0].mean()+.5; rel=(ocx-mid)/max(8,cols[-1]-cols[0]+1); small=fh<=7 and fw<=7
            eyes=darkof(q,o)&O; er_=[ (eyes[yy,fx:fx+fw].sum(),-abs(yy-(fy+2.5)),yy) for yy in range(fy+1,min(24,fy+4))]; ey=max(er_)[2]
            if c0==8: view=(1,0); t=9.4; mir=0
            elif small: view=(0,0); t=11.2; mir=int(rel<0)
            elif abs(rel)<.035: view=(2,0); t=12.2; mir=0
            else: view=(1,0); t=12.2; mir=int(rel<0)
            low=q[fy+fh-4:fy+fh-1,fx:fx+fw]; dk=(low.sum(-1)<300)&skinof(low,np.ones(low.shape[:2],bool)); mo=0 if dk.sum()<5 else 1 if dk.sum()<8 else 2
            back=(2.4 if view[0]==0 else .9 if view[0]==1 else 0)*(1 if mir else -1); cx=round(((xs.mean()+.5)-X0+back)*2)/2; top=round((ey+.5-Y0-EY*t)*2)/2
            key=('suit',who,c0,view,mir,cx,top,fill.tobytes())
            def make(m):
                im=colour(who,render(who,view[0],m,mir,cx,top,t,False)); O4=cv2.GaussianBlur(cv2.resize(fill.astype(np.float32),(BW*4,BH*4),interpolation=cv2.INTER_NEAREST),(0,0),2.2); O4=np.clip((O4-.5)*3+.5,0,1)[...,None]
                hood=np.dstack([np.full((BH*4,BW*4),v,np.float32) for v in (17,16,18,255)]); full=hood*(1-im[...,3:]/255)+im; full*=O4
                pl=np.frombuffer(I[c0][4],np.uint8) if I[c0][2]==1 else np.arange(256); pal=P[I[c0][0]]; al=[int(v) for v in set(pl.tolist()) if v and (pal[v].max()<50 or (int(pal[v][0])-int(pal[v][2])>45 and 45<pal[v][2] and pal[v][0]>85))]
                lo=lowres(full,pal,al,None,cut=126); lo[~fill]=0; return full,lo,pal[lo],who
            i=image(key,make,4); EN.append((c0,m0,X0,Y0,i,fill)); views.append((c0,m0))
    # who can turn his head a little: the same head one step on, from the side to the front and back
    look={}; turn={}; BAD=[]
    for k,i in IM.items():
        if k[0]=='suit': who,v,mir,cx,sm=(k[1],k[2]),k[3][0],k[4],k[5],k[6]
        else: who,v,mir,cx,sm=k[0],k[1],k[3],k[4],k[5]
        look[i]=(who,v,mir,cx,sm)
    def near(who,v,mir,cx,sm):
        b=[(abs(q[3]-cx)+(q[2]!=mir)*(.0 if v==2 else 9),j) for j,q in look.items() if q[0]==who and q[1]==v and q[4]==sm]; b=[z for z in b if z[0]<=.75]; return min(b)[1] if b else -1
    for i,(who,v,mir,cx,sm) in look.items():
        if v>2 or who[0]=='suit': turn[i]=(99,-1,-1); continue
        L=[2,1,0][v]*(-1 if mir else 1); t=[-1,-1] # to the left, to the right
        if v==2: t=[near(who,1,1,cx,sm),near(who,1,0,cx,sm)]
        else: t[0 if L>0 else 1]=near(who,v+1,mir,cx,sm)
        for q_ in (0,1): # what is below must be hidden by the other one as well
            if t[q_]>=0:
                lo=IL[i][1].reshape(BH,BW) if hasattr(IL[i][1],'reshape') else np.frombuffer(bytes(IL[i][1]),np.uint8).reshape(BH,BW)
                al=cv2.resize(IL[t[q_]][0][...,3],(BW,BH),interpolation=cv2.INTER_AREA); bad=int(((lo>0)&(lo<255)&(al<130)).sum()); BAD.append((who,v,bad))
                if bad>13: t[q_]=-1
        turn[i]=(L,t[0],t[1])
    from collections import Counter; print(sorted(Counter(BAD).items(),key=str)); print('can turn',sum(max(t[1:])>=0 for t in turn.values()),'of',sum(t[0]<9 for t in turn.values()))
    print(MOS); print('images',len(IL),'entries',n0,len(EN)-n0)
    bent={q for k_,q in IM.items() if k_[0]!='suit' and k_[1]==3 and k_[2]>=2}; pickle.dump(bent,open('bent.pkl','wb'))
    pickle.dump(dict(IM),open('im_keys.pkl','wb'))
    import repair; EN[:],stat_,dbl_,ch_=repair.fix(EN,IL,g,WHO,SUIT,BH,BW,isin); print('repaired',dict(stat_),len(ch_))
    out=[struct.pack('<4siiii',b'DIH2',len(IL),len(EN),BW,BH)]; raw=bytearray()
    for n_,(im,lo,sk,who,mouths) in enumerate(IL):
        a=np.clip(im+.5,0,255).astype(np.uint8); a[...,:3]=np.minimum(a[...,:3],a[...,3:]); d=a.astype(np.int16); d[:,1:]-=a[:,:-1]; raw+=struct.pack('<hhhh',mouths,*turn.get(n_,(99,-1,-1)))+lo.tobytes()+sk.astype(np.uint8).tobytes()+(d&255).astype(np.uint8).transpose(2,0,1).tobytes()
    EN.sort(key=lambda e:(e[0],e[1])); seen=set(); 
    SUITS_=set(i for k,i in IM.items() if k[0]=='suit')
    for c0,m0,x,y,i,er in EN: raw+=struct.pack('<HHhhhBB',c0,m0,x,y,i,({'low':1,'mag':2,'brink':3,'old':4}.get(IL[i][3],0) if isinstance(IL[i][3],str) else 0)|(16 if i in SUITS_ else 0),0)+np.packbits(er,bitorder='little').tobytes()
    zz=zlib.compress(bytes(raw),9); out.append(struct.pack('<ii',len(raw),len(zz))); open(sys.argv[1],'wb').write(b''.join(out)+zz); print(len(raw)//1024,len(zz)//1024,'KB')
    pickle.dump((IL,EN),open('ex.pkl','wb'))
if __name__=='__main__':
    main()
    import extra; EXTRA={(q[0],q[1]) for v in extra.extra()[0].values() for q in v}; print(len(EXTRA),'extra')
    # check: whole figures with the low picture and the fine head
    IL,EN=pickle.load(open('ex.pkl','rb')); rng=np.random.RandomState(4); pick=[e for e in EN if e[5].shape and (e[0],e[1]) in EXTRA][int(sys.argv[2]):][:100] if len(sys.argv)>2 else [EN[i] for i in rng.permutation([i for i,e in enumerate(EN) if e[0] not in SUIT])[:60]]+[EN[i] for i in rng.permutation([i for i,e in enumerate(EN) if e[0] in SUIT])[:40]]
    S=Image.new('RGB',(20*110,5*150),(95,95,115)); D=ImageDraw.Draw(S)
    for n,(c0,m0,x,y,i,er) in enumerate(pick):
        a=g(c0,m0); pal=P[I[c0][0]] if c0 in SUIT else P[15]; H,W=a.shape; B=np.zeros((BH+10,BW),np.uint8)
        for j in range(BH+10):
            for k in range(BW):
                if 0<=y+j<H and 0<=x+k<W: B[j,k]=a[y+j,x+k]
        im,lo,sk,who,_m=IL[i]; B2=B.copy(); B2[:BH][er]=0; free=(B2[:BH]==0)&(lo>0)&(lo<255); B2[:BH][free]=lo[free]
        def big(b): return cv2.resize(np.where((b>0)[...,None],pal[b],[95,95,115]).astype(np.float32),(54,96),interpolation=cv2.INTER_CUBIC if 0 else cv2.INTER_NEAREST)
        A=big(B); E=big(B2); occ=((lo>0)&~free&~((lo==255)&(B[:BH]>0))).astype(np.float32); v=1-cv2.resize(occ,(54,57),interpolation=cv2.INTER_LINEAR)[...,None]; hd=cv2.resize(im,(54,57),interpolation=cv2.INTER_AREA)*v; E[:57]=E[:57]*(1-hd[...,3:]/255)+hd[...,:3]
        X,Y=n%20*110,n//20*150; S.paste(Image.fromarray(np.hstack([A,E]).clip(0,255).astype(np.uint8)),(X,Y+14)); D.text((X,Y),f'{c0}/{m0}',fill='white')
    S.save('/tmp/sp/ex.png')
