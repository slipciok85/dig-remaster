"key pictures of the intro and of the movie with the arm, seven on a sheet of 3840 x 2160: sheet/k<n>.jpg, keys.pkl"
from shots import *
import os
m1,mp=movie('sq1'),movie('pigout')
L=[([0,133,169,194],[121,157,182]),([254,278,303,327],[266,315,351]),([372,451,500,535],[1474,1498,1523]),([1105,1548,1572,1597],[1449,1621,1646]),
([1686,1795,2322,2870],[1936,2077,2924]),([2345,2488,2588,2474],[2431,2459,2502]),([2531,2631,2645,2845],[2516,2831,2802]),([2716,3228,3268,3307],[2774,3321,3241]),
([3334,3374,3400,3493],[3347,3387,3440]),([3519,3533,3599,3652],[3586,3625,3678]),([3692,3745,3771,'p0'],[3718,'p61','p68']),(['p7','p20','p41','p48'],['p34','p14','p55'])]
def raw(k):
    M,i=(mp,int(k[1:])) if isinstance(k,str) else (m1,k); r=np.asarray(M[i]); return r[772:].reshape(200,320),r[4:772].reshape(256,3)
def text(k):
    "where writing lies over the picture"
    return np.zeros((200,320),bool) # the movies are read without their writing now
    im,p=raw(k); q=p[im].astype(int)
    if isinstance(k,str): return np.zeros((200,320),bool)
    if k>=2345 and not 2846<=k<3228: return (im==1)&(np.abs(q-(0,0,169)).max(2)<12)
    if 195<=k<250: m=(q.min(2)>225); m[:160]=0; return m
    return np.zeros((200,320),bool)
def clean(k):
    im,p=raw(k); a=p[im][...,::-1].astype(np.uint8); m=text(k)
    if m.any(): a=cv2.inpaint(a,cv2.dilate(m.astype(np.uint8),np.ones((3,3))),3,cv2.INPAINT_TELEA)
    return a
G=14; BW,BH=1413,1060; SW,SH=947,710
def cells(n):
    b,s=L[n]; return [(k,(i%2)*(BW+G),(i//2)*(BH+G),BW,BH) for i,k in enumerate(b)]+[(k,2*(BW+G),i*(SH+G),SW,SH) for i,k in enumerate(s)]
if __name__=='__main__':
    os.makedirs('sheet',exist_ok=True); Q=[]
    for n in range(len(L)):
        a=np.zeros((2160,3840,3),np.uint8); c=cells(n); Q.append(c)
        for k,x,y,w,h in c: a[y:y+h,x:x+w]=cv2.resize(clean(k),(w,h),interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(f'sheet/k{n+1:02}.jpg',a,[1,90])
    pickle.dump(Q,open('keys.pkl','wb')); V=[cv2.resize(cv2.imread(f'sheet/k{n+1:02}.jpg'),(960,540),interpolation=3) for n in range(len(L))]
    cv2.imwrite('/tmp/keys.jpg',np.vstack([np.hstack(V[i:i+3]) for i in range(0,12,3)]),[1,85])
