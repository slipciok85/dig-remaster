"""python3 eyes2.py : the eyes that were drawn into every face (sheets/eyes_*.png: open, half shut, shut; from the front, aslant, from the side) -> eyes.pkl, and a sheet to look at"""
from eyes import *
K0=5.9; OX,OY=10.,16.
def starts(a): # where the cells begin, between the white gaps
    w=a>.97; z=[0]; i=1
    while i<len(a):
        if w[i] and not w[i-1]:
            j=i
            while j<len(a) and w[j]: j+=1
            if 4<j-i<14: z.append(j)
            i=j
        i+=1
    return z
def cells_of(n):
    I=cv2.imread('sheets/eyes_%s.png'%n)[...,::-1]; w=(I.min(2)>235); X=starts(w[100:330].mean(0)); Y=starts(w[:,40:600].mean(1)); return I,X,Y
g2=lambda c:cv2.GaussianBlur((c[...,:3].astype(np.float32)@np.float32((.3,.55,.15))),(0,0),2.)
if __name__=='__main__':
    C=crops(); T=Takes(); O={}; SH=[]
    for p,n in enumerate(PEOPLE):
        I,XS,YS=cells_of(n); print(n,XS,YS)
        XS=[0,653,1306] if len(XS)!=3 else XS; YS=[0,435,870] if len(YS)!=3 else YS
        for s in range(3):
            v=SIGHT[s]; t=T.find(p,0,s)[0]; stand=np.float32(face_of(T,t,0)); base=big(C[n,s],np.array(W6[n+' '+v])).astype(np.float32); B=BOX[n,v]; yy,xx=np.mgrid[0:FH*K,0:FW*K].astype(np.float32); fx=(xx+.5)/K-.5; fy=(yy+.5)/K-.5
            st=[];cc_=[]
            for k in range(3):
                c=I[YS[s]:YS[s]+426,XS[k]:XS[k]+645]; N=np.float32([[K0/K,0,((.5/K-.5)-OX)*K0],[0,K0/K,((.5/K-.5)-OY)*K0]]) # pixel of the large face -> pixel of the cell
                a=g2(base); M0=N.copy(); mask=np.zeros((FH*K,FW*K),np.uint8); mask[int((OY+3)*K):int((OY+69)*K),int((OX+4)*K):int((OX+104)*K)]=255
                for b in B: mask[int(b[1]*K):int(b[3]*K),int(b[0]*K):int(b[2]*K)]=0
                G=g2(c); G1=cv2.warpAffine(G,M0,(FW*K,FH*K),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE); w=np.eye(2,3,dtype=np.float32)
                cc,w=cv2.findTransformECC(a,G1,w,cv2.MOTION_AFFINE,(3,120,1e-6),mask,5); M=(np.vstack([M0,[0,0,1]])@np.vstack([w,[0,0,1]]))[:2].astype(np.float32); cc_.append((round(float(cc),3),tuple(np.round(w[:,2]/K,2)))); st.append(cv2.warpAffine(c,M,(FW*K,FH*K),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE).astype(np.float32))
            if (n,v)==('low','slant'): # his far eye was left open there: the shut lid, a third higher, over the open eye
                o,q=st[1],st[2]; e=EYE[n,v][1]; up=1.5; sh=cv2.warpAffine(q,np.float32([[1,0,0],[0,1,-up*K]]),(FW*K,FH*K),borderMode=cv2.BORDER_REPLICATE); xl,yl,xr,yr,yt,yb=e
                u=np.clip((fx-xl)/(xr-xl),0,1); edge=yb-up+.75-(1-(4*u*(1-u))**.75)*1.6; k=np.clip((edge-fy)/.3+.5,0,1)*np.clip((fy-(yt-2.0))/.6,0,1)*np.clip((fx-xl+.9)/.5,0,1)*np.clip((xr+.9-fx)/.5,0,1); st[1]=o*(1-k[...,None])+sh*k[...,None]
            A=[]
            for b in B:
                x0,y0,x1,y1=b[:4]; m=(x0+x1)/2; A+=[(m,y0-2.5),(x0+3,y1+2.5),(x1-3,y1+2.5)] if len(B)==2 else [(x0+4,y0-2),(m,y0-2.5),(x1-4,y0-2),(x0+4,y1+2.5),(m,y1+2.5),(x1-4,y1+2.5)]
            A=np.array(A); Tg,og=field((stand,1,0,0),A); oks=[]; P=[]
            M=np.zeros((FH*K,FW*K),np.float32)
            for b in B:
                x0,y0,x1,y1=b[:4]; l=b[4] if len(b)>4 else 3.; w=np.clip((fx-x0)/l,0,1)*np.clip((x1-fx)/3,0,1)*np.clip((fy-y0)/2.4,0,1)*np.clip((y1-fy)/2.4,0,1); M=np.maximum(M,w)
            # and farther around them, where nothing but skin is: for drawings in which he makes another face
            far=[]; S_=sorted(B,key=lambda q:q[0])
            for k,b in enumerate(S_):
                l=b[0]-(0 if len(b)>4 else 3); r=b[2]+3
                if k: l=max(l,(S_[k-1][2]+b[0])/2)
                if k<len(S_)-1: r=min(r,(b[2]+S_[k+1][0])/2)
                far.append((l,b[1]-6.5,r,b[3]+4))
            X0=int(min(b[0] for b in far)-2); X1=int(max(b[2] for b in far)+3); Y0=int(min(b[1] for b in far)-2); Y1=int(max(b[3] for b in far)+3); w,h=(X1-X0)*R,(Y1-Y0)*R; M2=np.zeros((FH*K,FW*K),np.float32)
            for x0,y0,x1,y1 in far: M2=np.maximum(M2,np.clip((fx-x0)/2,0,1)*np.clip((x1-fx)/2,0,1)*np.clip((fy-y0)/2.4,0,1)*np.clip((y1-fy)/2.4,0,1))
            X,Y=np.meshgrid(X0+(np.arange(w)+.5)/R-.5,Y0+(np.arange(h)+.5)/R-.5)
            for c in st:
                Ts,os_=field((c,K,0,0),A); ok=og&os_; ok=ok if ok.any() else og|True; oks.append(ok); Sg=spread(Ts,ok,A,fx,fy); Sl=spread(Tg,ok,A,fx,fy); G=Sl/np.maximum(Sg,1)
                sat=(c.max(2)-c.min(2))/np.maximum(c.max(2),1); blue=np.clip((c[...,2]-c[...,0])/30,0,1); k=(np.clip((sat-.18)/.25,0,1)*(1-blue))[...,None]; z=(c*(G*k+np.minimum(G.mean(2,keepdims=True),1.08)*(1-k))).clip(0,255); plain=np.clip((40-np.abs(c-Sg).max(2))/14,0,1); plain=cv2.erode(plain,np.ones((5,5))); own=np.clip((40-np.abs(cv2.resize(stand[...,:3],(FW*K,FH*K),interpolation=cv2.INTER_LINEAR)-Sl).max(2))/14,0,1); own=cv2.erode(own,np.ones((5,5))); F=np.dstack([z,np.maximum(M,M2*np.minimum(plain,own))*255,M*255]).astype(np.float32); F=cv2.GaussianBlur(F,(0,0),.42*K/R); F=cv2.remap(F,((X+.5)*K-.5).astype(np.float32),((Y+.5)*K-.5).astype(np.float32),cv2.INTER_LINEAR); P.append(F.clip(0,255).round().astype(np.uint8))
            ok=oks[0]; O[n,v]=dict(x=X0,y=Y0,px=P,skin=A,tone=np.where(ok[:,None],Tg,0)); print(n,v,'laid on',cc_,'places of use',int(ok.sum()),(X0,Y0,w,h))
            f=cv2.resize(stand,None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC); r=[on(f,(84,92,104))]
            for q in P:
                u=cv2.warpAffine(q.astype(np.float32),np.float32([[2.5,0,X0*5+.75],[0,2.5,Y0*5+.75]]),(FW*5,FH*5),flags=cv2.INTER_LINEAR); a=u[...,4:]/255; z=f.copy(); z[...,:3]=z[...,:3]*(1-a)+u[...,:3]*a; z[...,3:]=z[...,3:]*(1-a)+255*a; r.append(on(z.clip(0,255),(84,92,104)))
            SH.append(np.hstack([q[34*5:72*5,34*5:100*5] for q in r]))
    pickle.dump(O,open('eyes.pkl','wb')); I=np.hstack([np.vstack(SH[:9]),np.vstack(SH[9:])]); cv2.imwrite('/dev/shm/m/e2.png',I[...,::-1]); print(I.shape)
