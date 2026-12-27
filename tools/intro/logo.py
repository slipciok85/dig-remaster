"""the first seconds: sky, lightning in the cloud, and the sign of the company, taken apart into bar, letters, figure and shadow and put together at full size"""
from render import *
from PIL import Image,ImageDraw,ImageFont
M=movie('sq1'); raw=lambda i:pic(M,i).astype(np.float32); K=4.5; KY_=1080/200
L=np.mean([raw(i) for i in (54,56,58,60,62,64,66)],0); B=np.median([raw(i) for i in (0,1,2,3,97,98,99,100,101)],0).astype(np.float32)
up=lambda a,i=cv2.INTER_CUBIC:cv2.resize(a.astype(np.float32),(W,H),interpolation=i)
st=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def bars():
    b,g,r=cv2.split(L); m=(b>75)&(g<45)&(r>50)&(r<105)&(b-r>20); return m
def parts():
    b,g,r=cv2.split(L); bar=bars(); 
    ys,xs=np.where(bar); 
    c=bar[:, :].sum(0); q=bar.sum(1); x0=int(np.where(c>50)[0].min()); x1=int(np.where(c>50)[0].max())+1; y0=int(ys.min()); y1=int(np.where(q>30)[0].max())+1; ya=int(np.where(q>30)[0].min()); x2=int(np.where(bar[ya+2:y1-2].sum(0)>3)[0].max())+1
    return bar,(x0,x1,y0,ya,y1,x2)

def shape(c,n=60,blur=1.7,hard=2.6):
    "the clean shape at full size whose light in the old large pixels is exactly the one that is there"
    x=up(c)
    for k in range(n):
        x=np.clip((bl(x,blur)-.5)*hard+.5,0,1); x=x+up(c-cv2.resize(x,(320,200),interpolation=cv2.INTER_AREA),cv2.INTER_LINEAR)*.9
    return np.clip((bl(np.clip(x,0,1),1.1)-.5)*2.0+.5,0,1)
def thread(c,reach=15,wide=7.,half=.5,floor=.30):
    "thin lines: smoothed along the way they run and as strong all the way, so that they do not break"
    x=bl(up(c),1.6); g=bl(up(c),2.6); gx,gy=cv2.Sobel(g,cv2.CV_32F,1,0),cv2.Sobel(g,cv2.CV_32F,0,1); a,b,d=bl(gx*gx,wide),bl(gx*gy,wide),bl(gy*gy,wide); t=.5*np.arctan2(2*b,a-d)+np.pi/2; vx,vy=np.cos(t).astype(np.float32),np.sin(t).astype(np.float32)
    Y,X=np.mgrid[0:H,0:W].astype(np.float32); o=x.copy(); n=1.
    for sg in (1,-1):
        px,py=X.copy(),Y.copy(); dx,dy=vx*sg,vy*sg
        for k in range(1,reach+1):
            px=px+dx; py=py+dy; u,v=[cv2.remap(q,px,py,cv2.INTER_LINEAR) for q in (vx,vy)]; f=np.where(u*dx+v*dy<0,-1,1).astype(np.float32); dx,dy=u*f,v*f; q=float(np.exp(-(k/(reach*.6))**2)); o+=q*cv2.remap(x,px,py,cv2.INTER_LINEAR); n+=q
    o/=n; big=bl(cv2.dilate(o,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(23,23))),5); y=o/np.maximum(big,floor); return st(y,half-.09,half+.09)*st(o,.07,.13)
def box(x0,y0,x1,y1): m=np.zeros((H,W),np.float32); cv2.rectangle(m,(round(x0*K*16),round(y0*KY_*16)),(round(x1*K*16)-16,round(y1*KY_*16)-16),1.,-1,cv2.LINE_AA,4); return m
def sign():
    b,g,r=cv2.split(L); _,(x0,x1,y0,ya,y1,x2)=parts(); ya+=1; low=np.zeros((200,320),bool); low[y0:y1,x0:x1]=True; low[ya:y1,x0:x2]=True
    bar=np.maximum(box(x0,y0,x1,y1),box(x0,ya,x2,y1))
    c=np.where(low,np.clip((g-14)/234,0,1),0).astype(np.float32); inn=np.zeros_like(low); inn[y0+3:y1-3,x0+3:x1-2]=True; inn[ya+2:y1-3,x0+3:x2-1]=True; luc=c*inn; arts=luc.copy(); luc[:,x1-1:]=0; arts[:,:x1-1]=0; letters=np.maximum(shape(luc),thread(arts,9,4.,.52,.42)); letters=bar_of_t(letters)
    bg=np.maximum(0,(B[...,2]-B[...,0])); a=np.clip((r-b-bg*.8)/(205-bg*.8),0,1); a[low]=0; a[:,:x1]=0; a[:35]=0; a[ya:,:]=0; a[:, x2+12:]=0; a[a<.07]=0
    n,lab,sc,_=cv2.connectedComponentsWithStats((a>0).astype(np.uint8),connectivity=8)
    for j in range(1,n):
        if sc[j,4]<7 or (sc[j,0]>x1+44 and 75<sc[j,1]<110): a[lab==j]=0
    ry,rx=slice(108,ya),slice(x2-8,x2+4); reg=a.copy(); reg[:]=0; reg[ry,rx]=a[ry,rx]; yy,xx=np.where(reg>.3); a=a-reg
    thick=cv2.dilate(cv2.erode((a>.45).astype(np.uint8),np.ones((3,3))),np.ones((3,3))).astype(np.float32); T=st(bl(up(thick,cv2.INTER_LINEAR),3),.35,.65)
    gold=np.maximum(shape(np.clip(a*1.12,0,1),blur=1.5,hard=2.4)*T,thread(a,floor=.17)*(1-T)); gold=np.clip((bl(gold,1.6)-.5)*2.6+.5,0,1)
    if len(xx): # the small sign beside the foot, too small in 1995 to be read
        cx,cy=(xx.mean()+.5)*K,(yy.mean()+.5)*KY_; f_=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',160); im=Image.new('L',(220,220)); ImageDraw.Draw(im).text((110,110),'\u00ae',font=f_,fill=255,anchor='mm'); bb=im.getbbox(); im=np.asarray(im.crop(bb).resize((31,31),Image.LANCZOS)).astype(np.float32)/255; x_,y_=int(cx-15),int(cy-15); gold[y_:y_+31,x_:x_+31]=np.maximum(gold[y_:y_+31,x_:x_+31],im)
    # the shadow it throws on the sky
    q=(bl(L,.8).mean(2)+3)/(bl(B,.8).mean(2)+3); ok=~cv2.dilate(((a>0)|low).astype(np.uint8),np.ones((3,3))).astype(bool); q=np.clip(q,.2,1.02); v=cv2.inpaint((q*200).astype(np.uint8),(~ok).astype(np.uint8),6,cv2.INPAINT_TELEA)/200.; v=np.where(v>.93,1,v); near=np.zeros((200,320),np.float32); near[48:150,110:205]=1; v=1-(1-v)*bl(near,3); shade=np.clip(up(bl(v.astype(np.float32),1.1)),.15,1)
    m=a>.9; mean=L[m].mean(0); w_=m.astype(np.float32); f=np.dstack([bl(L[...,j]*w_,2.2)/(bl(w_,2.2)+1e-3) for j in range(3)]); f=np.where((bl(w_,2.2)>.05)[...,None],f,mean); rng=np.random.default_rng(1); z=rng.normal(0,1,(H,W)).astype(np.float32); z=.55*bl(z,1.2)/.23+.45*bl(rng.normal(0,1,(H,W)).astype(np.float32),2.6)/.108; body=cv2.erode(gold,np.ones((5,5)))
    G=up(f)*(1+.085*z*body)[...,None]*(.90+.10*body)[...,None]
    P=np.zeros((H,W,3),np.float32); P[:]=np.median(L[low&(g<12)],0); P=P*(1+.05*(1-np.linspace(0,1,H))[:,None,None]); P=P*(1-letters[...,None])+np.float32((248,246,246))*letters[...,None]
    al=np.maximum(bar,gold); col=G*(1-bar[...,None])+P*bar[...,None]; return al,col,shade
def bar_of_t(letters):
    "the stroke through the t was lost in the few pixels of 1995"
    n,lab,sc,ce=cv2.connectedComponentsWithStats((letters>.5).astype(np.uint8)); L_=sorted([j for j in range(1,n) if ce[j][1]>121*KY_ and ce[j][0]>144*K and sc[j,4]>80],key=lambda j:ce[j][0]); t=L_[2]; r=L_[1]; y=sc[r,1]+5; row=np.where(lab[y+3]==t)[0]; m=np.zeros((H,W),np.float32)
    if len(row): cv2.line(m,(int(row[0]-9)*16,int(y+3)*16),(int(row[-1]+10)*16,int(y+1)*16),1.,7,cv2.LINE_AA,4)
    return np.maximum(letters,np.clip((bl(m,2.0)-.5)*1.4+.5,0,1))
def opacity(A):
    "how much of the sign is there in every picture: one number for all of it, going smoothly"
    m=bars(); d=(L-B)[m]; a=np.array([float(((raw(i)-B)[m]*d).sum()/(d*d).sum()) for i in range(0,112)]); a=np.where(a<.03,0,a); t=np.arange(-4,5); k=np.exp(-(t/1.6)**2); a=np.convolve(np.pad(a,4,'edge'),k/k.sum(),'valid'); a=np.clip((a-.02)/.96,0,1); return a*a*(3-2*a)*.35+a*.65
def sky():
    P=painted(0).astype(np.float32); o=smooth(B.astype(np.uint8)).astype(np.float32); return (P+cv2.resize(bl(o-cv2.resize(P,(w,h),interpolation=cv2.INTER_AREA),9.),(W,H),interpolation=cv2.INTER_CUBIC)).clip(0,255)
def flash(i,al):
    "the light in the cloud, without the steps of the few colours"
    s=lambda a:cv2.bilateralFilter(bl(a,.7),5,18,2); d=s(raw(i))-s(B); g=np.zeros((200,320),np.uint8); g[36:154,104:206]=1
    if al>0:
        e=raw(i)-(B*(1-al)+L*al); e=s(e.astype(np.float32)); d=np.where(g[...,None]>0,e,d)
        q=np.clip(d+128,0,255).astype(np.uint8); d=np.where(g[...,None]>0,cv2.medianBlur(q,5).astype(np.float32)-128,d)
    n=np.abs(bl(d,1.5)).max(2); d=d*st(n,5,12)[...,None]; return bl(d,.8)
def start(end=100,out='part2/00_0000',stills=None):
    A,C,S=sign(); P0=sky(); al=opacity(A); det=P0/(bl(P0,14)+6)*1.0; det=np.clip(det,.6,1.5); lows=[flash(i,al[i]) for i in range(end+1)]
    def one(t):
        i=int(t); u=t-i; a=al[i]*(1-u)+al[i+1]*u; d=lows[i]*(1-u)+lows[i+1]*u; o=P0
        if np.abs(d).max()>1: o=o+bl(up(d*1.1),2.5)*det
        if a>0: o=o*(1-(1-S)*a)[...,None]; q=(A*a)[...,None]; o=o*(1-q)+C*q
        return o.clip(0,255).astype(np.uint8)
    if stills: return [one(t) for t in stills],al
    os.makedirs('part2',exist_ok=True); p=writer(out)
    for n in range(2*end): p.stdin.write(one(n/2).tobytes())
    done(p,out)
if __name__=='__main__':
    if len(sys.argv)>1: start()
    else:
        T_=[4,12.5,15,20,24,30,36,56,74,78,84,90]; V,al=start(stills=T_); print(al.round(2)[20:102:2]); R=[]
        for t,o in zip(T_,V): R.append(np.vstack([cv2.resize(raw(int(t)).astype(np.uint8),(800,600),interpolation=0),cv2.resize(o,(800,600),interpolation=2)]))
        cv2.imwrite('/tmp/a.jpg',np.vstack([np.hstack(R[k:k+4]) for k in (0,4,8)])); cv2.imwrite('/tmp/b.jpg',V[7][230:790,470:950])
