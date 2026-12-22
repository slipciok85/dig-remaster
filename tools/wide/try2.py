import importlib,sys,cv2,numpy as np,torch
sys.path.insert(0,'../depth'); t=importlib.import_module('try'); from rooms import load
R=load()
def lama(x,k):
    H,W=k.shape; ph,pw=(-H)%8,(-W)%8; x2=np.pad(x,((0,ph),(0,pw),(0,0)),'reflect'); k2=np.pad(k,((0,ph),(0,pw)),'edge')
    with torch.no_grad(): y=t.m(torch.from_numpy(x2.copy()).permute(2,0,1)[None].float()/255,torch.from_numpy(k2.copy())[None,None].float())[0].permute(1,2,0).numpy()[:H,:W]
    return (y*255).clip(0,255).astype(np.uint8)
def side(im,B,S,gap,C=160):
    # right side: picture | gap | mirrored picture, so that both ends of the gap are held
    big=cv2.resize(im[:,-C:],None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC); g=gap*S
    x=np.concatenate([big,np.zeros((big.shape[0],g,3),np.uint8),big[:,::-1]],1); k=np.zeros(x.shape[:2],np.uint8); k[:,C*S-1:C*S+g+1]=1
    y=lama(x,k); y=cv2.resize(y,(y.shape[1]//S,im.shape[0]),interpolation=cv2.INTER_AREA); return y[:,C:C+B]
def widen(im,B=64,S=2,gap=64):
    return np.concatenate([side(im[:,::-1].copy(),B,S,gap)[:,::-1],im,side(im,B,S,gap)],1)
def mirror(im,B=64): return cv2.copyMakeBorder(im,0,0,B,B,cv2.BORDER_REFLECT_101)
if __name__=='__main__':
    t.B=64; rows=[]
    for k in (52,53,70,43,91,57):
        im=(t.O[k]['img'] if k in t.O else R[k]['img']).astype(np.uint8)
        rows.append(np.hstack([cv2.resize(v,(480,200)) for v in(t.widen(im),widen(im),widen(im,S=1,gap=96),mirror(im))]))
    cv2.imwrite('/tmp/c.png',np.vstack(rows)[:,:,::-1])
