import pickle; from us import *; import cv2
PEOPLE=('low','brink','mag','old'); SC=10.4/439; ASP=1.2*.9; BW,BH=18,15   # window: columns, rows; hair corner at 4,2
VIEWS=[(0,0),(1,0),(2,0),(3,0),(3,1),(3,2),(3,3)]
SRC={w:np.array(Image.open(w+'_n.png').convert('RGBA')).astype(np.float32) for w in PEOPLE}
def classes(who,a):
    r,gg,b,al=a[...,0],a[...,1],a[...,2],a[...,3]/255; lum=.3*r+.59*gg+.11*b
    if who in('low','mag'): sk=(r-b>50)&(r>120); ha=~sk
    elif who=='brink': dark=lum<80; ha=(b/np.maximum(r,1)<.475)&~dark; sk=~ha&~dark
    else: dark=lum<80; ha=(r-b<48)&~dark; sk=~ha&~dark
    return np.dstack([ha*al,sk*al,al]).astype(np.float32)
def cell(who,r,c): 
    a=SRC[who][r*512:r*512+512,c*512:c*512+512]; ys,xs=np.where(a[...,3]>60); return a,xs.min(),ys.min(),xs.max()+1,ys.max()+1
def view_window(who,r,c,mir,x,y,layers):
    'layers of the head drawn with its box centre at column x and top at row y'
    a,x0,y0,x1,y1=cell(who,r,c); sx=SC*ASP; sy=SC; cx=(x0+x1)/2
    k=4; M=np.float32([[ (-sx if mir else sx)*k,0,(x+(cx*sx if mir else -cx*sx))*k],[0,sy*k,(y-y0*sy)*k]])
    b=cv2.GaussianBlur(layers,(0,0),1/(SC*k)*.4); q=cv2.warpAffine(b,M,(BW*k,BH*k),flags=cv2.INTER_LINEAR); return cv2.resize(q,(BW,BH),interpolation=cv2.INTER_AREA)
L={(w,r,c):classes(w,SRC[w][r*512:r*512+512,c*512:c*512+512]) for w in PEOPLE for r,c in VIEWS}
def patch(c,m,x,y):
    a=g(c,m); H,W=a.shape; p=np.zeros((BH,BW),np.uint8); X0,Y0=x-4,y-2; ys,ye=max(0,Y0),min(H,Y0+BH); xs,xe=max(0,X0),min(W,X0+BW); p[ys-Y0:ye-Y0,xs-X0:xe-X0]=a[ys:ye,xs:xe]; return p
def main():
    U=pickle.load(open('u.pkl','rb')); U={k:[t for t in v if t[0] in HUM] for k,v in U.items()}; U={k:v for k,v in U.items() if v}
    keys=sorted(U,key=lambda k:-len(U[k])); T={}
    for w in PEOPLE:
        t=[]; nm=[]
        for (r,c) in VIEWS:
            for mir in (0,1):
                for y in np.arange(1,4.1,.5):
                    for x in np.arange(5,14.1,.5): t.append(view_window(w,r,c,mir,x,y,L[(w,r,c)])); nm.append((r,c,mir,x,y))
        T[w]=(np.array(t).reshape(len(t),-1,3),nm)
    R={}
    for k in keys:
        who=k[0]; hair,skin,ex=WHO[who]; p=patch(*U[k][0]); ha=isin(p,hair|(ex if who=='low' else set())); sk=isin(p,skin); bg=p==0
        weight=np.ones((BH,BW)); weight[~(ha|sk|bg)]=0; weight[13:]=0; weight[11:13]*=.4   # what is worn does not count
        t,nm=T[who]; w=weight.ravel(); h,s,al=t[...,0],t[...,1],t[...,2]
        e=(np.abs(h-ha.ravel())*w).sum(1)+(np.abs(s-sk.ravel())*w).sum(1)+(np.where(bg.ravel(),al*.6,0)*w).sum(1); i=e.argmin(); R[k]=(nm[i],float(e[i]))
    pickle.dump((U,R),open('r.pkl','wb')); return U,R
def show(U,R,who,n=175,off=0):
    keys=sorted([k for k in R if k[0]==who],key=lambda k:-len(U[k]))[off:off+n]; S=Image.new('RGB',(25*96,((len(keys)-1)//25+1)*76),(95,95,115)); D=ImageDraw.Draw(S)
    for i,k in enumerate(keys):
        c,m,x,y=U[k][0]; p=patch(c,m,x,y); im=np.dstack([P[15][p],np.where(p>0,255,0).astype(np.uint8)]); I2=Image.fromarray(im).resize((BW*4//2*1+9,BH*4),0).resize((45,60)); (r,cc,mir,hx,hy),e=R[k][:2]
        a=np.array(Image.open(who+'.png').convert('RGBA')) if who not in show.c else show.c[who]; show.c[who]=a
        b=a[r*512:r*512+512,cc*512:cc*512+512].astype(np.float32); b[...,:3]*=b[...,3:]/255; _,x0,y0,x1,y1=cell(who,r,cc); kx,ky=45/BW,60/BH; z=TALL.get(who,10.4)/439; sx=z*ASP*kx; sy=z*ky; cx=(x0+x1)/2
        M=np.float32([[-sx if mir else sx,0,hx*kx+(cx*sx if mir else -cx*sx)],[0,sy,(hy-y0*z)*ky]]); q=cv2.warpAffine(cv2.GaussianBlur(b,(0,0),4),M,(45,60)); base=np.full((60,45,3),(95,95,115),np.float32)
        body=np.array(I2).astype(np.float32); hair,skin,ex=WHO[who]; keep=~isin(p,hair|skin|ex|{201,216}); keep=np.array(Image.fromarray((keep*255).astype(np.uint8)).resize((45,60),0))[...,None]/255; al=body[...,3:]/255*keep; base=base*(1-al)+body[...,:3]*al; base=base*(1-q[...,3:]/255)+q[...,:3]
        X,Y=i%25*96,i//25*76; S.paste(I2,(X,Y+12),I2); S.paste(Image.fromarray(base.clip(0,255).astype(np.uint8)),(X+46,Y+12)); D.text((X,Y),f'{off+i}:{e:.0f}',fill='white')
    S.save(f'/tmp/sp/r_{who}.png')
show.c={}
TALL={}
if __name__=='__main__':
    U,R=main()
    for w in PEOPLE: show(U,R,w)
