from fitsheet import *
def grid(q,x0,y0,x1,y1,sc):
    q=q[y0:y1,x0:x1]; q=cv2.resize(q,None,fx=sc,fy=sc,interpolation=cv2.INTER_CUBIC)
    for x in range((x0+19)//20*20,x1,20): X=int((x-x0)*sc); cv2.line(q,(X,0),(X,6),(0,255,255),1); cv2.putText(q,str(x),(X+2,10),0,.3,(0,255,255),1)
    for y in range((y0+19)//20*20,y1,20): Y=int((y-y0)*sc); cv2.line(q,(0,Y),(6,Y),(0,255,255),1); cv2.putText(q,str(y),(2,Y-2),0,.3,(0,255,255),1)
    return q
if __name__=='__main__':
    p=int(sys.argv[1]); D=np.load('/dev/shm/t/new_%d.npz'%p)['D'].astype(np.float32); t=s.find(p,9,0)[0]; C,A=s.draw(t); R=[]
    for j in map(int,sys.argv[2].split(',')):
        n=(D[j][...,:3]+BG*(1-D[j][...,3:]/255)).clip(0,255).astype(np.uint8)[...,::-1].copy(); o=flat(place(C[j],A[j],t)).copy(); R.append(np.vstack([grid(o,186,46,396,196,1.95),grid(n,186,46,396,196,1.95)])); cv2.putText(R[-1],str(j*4.5),(320,285),0,.5,(0,255,255),1)
    cv2.imwrite(sys.argv[3],np.vstack([np.hstack(R[:4]),np.hstack(R[4:])]))
