"""a film drawing in which the hand got lost in a quick movement gets the whole arm of the drawing before it, turned about the edge of the sleeve: python3 hand.py [look out.jpg]
One case: act_low_slant36.1, drawing 2. The film had a forearm there that ends in a point, and the game can stay a third of a second on it"""
import sys,numpy as np,cv2
F='/home/claude/work/drawn/out/act_low_slant36.1.npz'
def warp(im,M,k=4):
    "premultiplied, four times as large and made small again: the lines stay even"
    h,w=im.shape[:2]; q=im.astype(np.float32); q[...,:3]*=q[...,3:]/255; S=np.float32([[k,0,(k-1)/2],[0,k,(k-1)/2],[0,0,1]]); A=S@np.vstack([M,[0,0,1]]).astype(np.float32)
    b=cv2.warpAffine(q,A[:2],(w*k,h*k),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT); b=cv2.resize(b.clip(0,255),(w,h),interpolation=cv2.INTER_AREA); return b # premultiplied
def side(h,w,p,q):
    "how far each pixel lies beyond the line from p to q, on its right hand side"
    yy,xx=np.mgrid[:h,:w].astype(np.float32); d=np.float32(q)-np.float32(p); n=np.float32([-d[1],d[0]])/np.hypot(*d); return (xx-p[0])*n[0]+(yy-p[1])*n[1]
def skin(d): r,g,b=[d[...,k].astype(int) for k in range(3)]; return (d[...,3]>100)&(r>140)&(r-b>45)&(r-g>20)&(r-g<115)&(b>55)
def arm_of(d,box):
    "the skin in this box with the line around it, and nothing of the shirt"
    h,w=d.shape[:2]; yy,xx=np.mgrid[:h,:w]; x0,x1,y0,y1=box; m=(skin(d)&(xx>=x0)&(xx<x1)&(yy>=y0)&(yy<y1)).astype(np.uint8); n,l,st,_=cv2.connectedComponentsWithStats(m,connectivity=4); m=(l==1+int(np.argmax(st[1:,4]))).astype(np.uint8)
    wide=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))>0; navy=(d[...,2].astype(int)>d[...,0].astype(int)+18)&(d[...,2]>40); return wide&~navy&(xx>=x0-5)
def whole(D):
    a,b=D[1],D[2]; p1,q1=(374,192),(324,213); p2,q2=(382,179),(347,213) # the edge of the sleeve: outside, inside
    arm=a.astype(np.float32).copy(); arm[~arm_of(a,(318,396,180,380))]=0
    c1=(np.float32(p1)+np.float32(q1))/2; c2=(np.float32(p2)+np.float32(q2))/2; e1=np.float32(p1)-np.float32(q1); e2=np.float32(p2)-np.float32(q2); t=np.degrees(np.arctan2(e2[1],e2[0])-np.arctan2(e1[1],e1[0]))+EXTRA; n=np.float32([-e2[1],e2[0]])/np.hypot(*e2)
    M=cv2.getRotationMatrix2D((float(c1[0]),float(c1[1])),-float(t),1.); M[:,2]+=c2-c1-n*UP; r=warp(arm,M)
    body=b.astype(np.float32).copy(); old=arm_of(b,(338,440,168,262)); body[...,3][old&(skin(b)|(side(*b.shape[:2],q2,p2)>5))]=0; u=body.copy(); u[...,:3]*=u[...,3:]/255 # the sleeve lies over the arm
    o=u+r*(1-u[...,3:]/255); al=o[...,3:]; out=np.where(al>0,o[...,:3]*255/np.maximum(al,1e-3),0); return np.dstack([out,al]).clip(0,255).round().astype(np.uint8)
UP=10. # so far it goes into the sleeve
EXTRA=-18.
if __name__=='__main__':
    z=dict(np.load(F)); D=z['D']; E=whole(D)
    if sys.argv[1:2]==['look']:
        c=[]
        for d in (D[1],E,D[2],D[3]):
            d=d[60:430,230:570].astype(np.float32); a=d[...,3:]/255; g=(d[...,:3]*a+np.array([98,84,92])*(1-a))[...,::-1].clip(0,255).astype(np.uint8); c.append(cv2.resize(g,None,fx=1.8,fy=1.8,interpolation=cv2.INTER_CUBIC))
        cv2.imwrite(sys.argv[2],np.hstack(c),[1,90])
    else: D[2]=E; np.savez_compressed(F[:-4]+'.tmp.npz',**{**z,'D':D}); import os; os.replace(F[:-4]+'.tmp.npz',F); print('drawing 2 has its hand')
