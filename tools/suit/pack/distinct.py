from film60 import *
def col(k,i,x0=80,x1=520):
    a=int(round((x0-106.15+432.2*k)/1.3785)); b=a+int(round((x1-x0)/1.3785)); f=F[i]; l,r=max(0,-a),max(0,b-1536); q=f[:,max(0,a):min(1536,b)]; return cv2.copyMakeBorder(q,0,0,l,r,cv2.BORDER_CONSTANT,value=[float(v) for v in BGR[i]])[20:660]
if __name__=='__main__':
    for k in range(5):
        P=[cv2.GaussianBlur(col(k,i).astype(np.float32),(0,0),1) for i in range(124)]; d=[0]+[float(np.abs(P[i]-P[i-1]).mean()) for i in range(1,124)]; print(k,' '.join('%.1f'%v for v in d))
