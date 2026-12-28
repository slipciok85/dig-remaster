"the same for those that nobody painted: with their pictures of the game. calm3.py part parts"
from calm import *
from shown import R as ROOMS
def game(q,box,pal,f=F):
    px,on,x,y=q; x0,y0,x1,y1=box; o=np.zeros((y1-y0,x1-x0,4),np.float32); r=o[y-y0:y-y0+px.shape[0],x-x0:x-x0+px.shape[1]]; r[...,:3]=pal[px]*on[...,None]; r[...,3]=on*255.
    return np.clip(cv2.GaussianBlur(cv2.resize(o,None,fx=f,fy=f,interpolation=cv2.INTER_CUBIC),(0,0),1.1),0,255)
if __name__=='__main__':
    part,parts=int(sys.argv[1]),int(sys.argv[2]); R={}; fs=sorted(glob.glob('/home/claude/work/side/ways/*.npz'))
    for n,f in enumerate(fs):
        if n%parts!=part or pair(f) is not None: continue
        z,c,a,b=load(f); qa,qb=pic[c,short[c,a]],pic[c,short[c,b]]; gh,gw=z['on'].shape; x0,y0=int(z['ox']),int(z['oy']); box=(x0,y0,x0+gw*2,y0+gh*2); pal=np.asarray(ROOMS[room[c]].pal).astype(np.float32)
        A,C=game(qa,box,pal),game(qb,box,pal); base=(max(.3,float(np.abs(A-C).mean())),outline(A),outline(C)); L=[]
        for k,m,l in options(z): L.append((cost(A,C,m,l,base),k,m,l))
        i=min(range(len(L)),key=lambda i:L[i][0][0]+(0 if i else -.02)); R[f]=(L[i][1],L[i][2],L[i][3],[(x[1],x[0]) for x in L])
    pickle.dump(R,open(f'/tmp/calmg{part}.pkl','wb')); print(len(R))
