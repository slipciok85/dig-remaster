import sys; from shots import *
def strip(n,a,b,k,out,cols=6,z=1.0):
    M=movie(n); T=[]
    for i in np.linspace(a,b-1,k).round().astype(int):
        q=pic(M,i); cv2.putText(q,str(i),(4,12),0,.42,(0,255,255),1); T.append(q)
    T+=[T[0]*0]*(-len(T)%cols); cv2.imwrite(out,np.vstack([np.hstack(T[i:i+cols]) for i in range(0,len(T),cols)]),[1,88])
if __name__=='__main__': a=sys.argv; strip(a[1],int(a[2]),int(a[3]),int(a[4]),a[5])
