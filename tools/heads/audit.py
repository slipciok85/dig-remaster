# Looks at every picture of a costume with a new head for what is left of the old one: skin or hair in the window of the
# head, or just around it, that neither the new head covers nor the body holds up from below.
from export import *
def leftover(e,IL):
    c0,m0,x,y,i,er=e; im,lo,sk,who,_m=IL[i]; w=who if isinstance(who,str) else who[0]
    a=g(c0,m0); H,W=a.shape; M=3; BH2,BW2=BH+8,BW+2*M; B=np.zeros((BH2,BW2),np.uint8)
    for j in range(BH2):
        for k in range(BW2):
            if 0<=y+j<H and 0<=x+k-M<W: B[j,k]=a[y+j,x+k-M]
    E=np.zeros((BH2,BW2),bool); E[:BH,M:M+BW]=er; al=np.zeros((BH2,BW2)); al[:BH,M:M+BW]=cv2.resize(im[...,3].astype(np.float32),(BW,BH),interpolation=cv2.INTER_AREA)
    hair,skin,ex=WHO[w]; rest=(B>0)&~E; flesh=isin(B,skin|hair|ex)|isin(B,{224,201,216})
    # what stands: from the bottom of the window upwards, straight below or beside
    held=np.zeros_like(rest); held[-1]=rest[-1]
    for j in range(BH2-2,-1,-1):
        h=held[j+1]; row=rest[j]&h
        for _ in range(BW2):
            n=rest[j]&(row|np.r_[False,row[:-1]]|np.r_[row[1:],False])
            if (n==row).all(): break
            row=n
        held[j]=row
    # an overhang: rest pixels with nothing but air or something erased below them
    air=np.zeros_like(rest); air[:-1]=~rest[1:]|False
    over=rest&flesh&(al<150)&air; over[:4]=False; over[BH:]=False
    return B,E,al,rest,over,w
if __name__=='__main__':
    IL,EN=pickle.load(open('ex.pkl','rb')); out=[]; from collections import Counter
    for e in EN:
        if e[0] in SUIT: continue
        B,E,al,rest,over,w=leftover(e,IL)
        if over.sum()>=1: out.append((int(over.sum()),w,e))
    print(len(out),'of',len(EN)); print(Counter((o[1],o[0]) for o in out).most_common(20)); print(Counter(o[2][0] for o in out).most_common(20))
    seen={}; 
    for o in out:
        B,E,al,rest,over,w=leftover(o[2],IL); k=(w,B[:BH].tobytes()); seen.setdefault(k,[0,o])[0]+=1
    print('different',len(seen)); pickle.dump(out,open('audit.pkl','wb'))
    L=sorted(seen.values(),key=lambda v:(-v[1][0],-v[0])); N=int(sys.argv[1]) if len(sys.argv)>1 else 0; Q=7
    S=Image.new('RGB',(12*150,6*190),(95,95,115)); D=ImageDraw.Draw(S)
    for n,(cnt,o) in enumerate(L[N:N+72]):
        c0,m0,x,y,i,er=o[2]; B,E,al,rest,over,w=leftover(o[2],IL); im,lo=IL[i][0],np.asarray(IL[i][1]).reshape(BH,BW); pal=P[15]
        T=B.copy(); T[E]=0; ref=pal[T].astype(np.float32); ref[T==0]=(95,95,115); big=cv2.resize(ref,(B.shape[1]*4,B.shape[0]*4),interpolation=cv2.INTER_NEAREST)
        occ=(rest[:BH,3:3+BW]&(lo==0)|((lo==255)&rest[:BH,3:3+BW])).astype(np.float32); v=1-cv2.resize(occ,(BW*4,BH*4),interpolation=cv2.INTER_LINEAR)[...,None]; h=im*v
        big[:BH*4,12:12+BW*4]=big[:BH*4,12:12+BW*4]*(1-h[...,3:]/255)+h[...,:3]
        old=pal[B].astype(np.float32); old[B==0]=(95,95,115); old[over]=(0,255,0); old=cv2.resize(old,(B.shape[1]*3,B.shape[0]*3),interpolation=cv2.INTER_NEAREST)
        X,Y=n%12*150,n//12*190; S.paste(Image.fromarray(big.clip(0,255).astype(np.uint8)),(X,Y+14)); S.paste(Image.fromarray(old.astype(np.uint8)),(X+98,Y+14)) if 0 else S.paste(Image.fromarray(old.astype(np.uint8)).resize((48,46),0),(X+100,Y+14)); D.text((X,Y),f'{c0}/{m0} {w} {o[0]}x{cnt}',fill='white')
    S.save('/tmp/sp/audit.png')
