import pickle,cv2,numpy as np,torch,sys
O=pickle.load(open('../depth/final.pkl','rb')); m=torch.jit.load('big-lama.pt',map_location='cpu').eval()
B=54; S=2
def widen(im):
    h,w=im.shape[:2]; big=cv2.resize(im,None,fx=S,fy=S,interpolation=cv2.INTER_CUBIC); b=B*S; x=cv2.copyMakeBorder(big,0,0,b,b,cv2.BORDER_REFLECT_101); k=np.zeros(x.shape[:2],np.uint8); k[:,:b+2]=1; k[:,-b-2:]=1
    H,W=x.shape[:2]; ph,pw=(-H)%8,(-W)%8; x2=np.pad(x,((0,ph),(0,pw),(0,0)),'reflect'); k2=np.pad(k,((0,ph),(0,pw)),'edge')
    with torch.no_grad(): y=m(torch.from_numpy(x2.copy()).permute(2,0,1)[None].float()/255,torch.from_numpy(k2.copy())[None,None].float())[0].permute(1,2,0).numpy()[:H,:W]
    y=cv2.resize((y*255).clip(0,255).astype(np.uint8),(w+2*B,h),interpolation=cv2.INTER_AREA); y[:,B:B+w]=im; return y
if __name__=='__main__':
    T=[]
    for k in (23,20,21,19,58,55,54,32,31,65,70,74):
        im=O[k]['img'].astype(np.uint8); im=im[:,440:760] if k==23 else im; T.append(widen(im))
    cv2.imwrite('/tmp/wd.png',np.vstack([np.hstack(T[i:i+3]) for i in range(0,12,3)])[...,::-1])
