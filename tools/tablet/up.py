import torch,torch.nn as nn,cv2,numpy as np,sys
class V(nn.Module):
    def __init__(s,n=16):
        super().__init__(); b=[nn.Conv2d(3,64,3,1,1),nn.PReLU(64)]
        for _ in range(n): b+=[nn.Conv2d(64,64,3,1,1),nn.PReLU(64)]
        b+=[nn.Conv2d(64,48,3,1,1)]; s.body=nn.ModuleList(b); s.up=nn.PixelShuffle(4)
    def forward(s,x):
        o=x
        for l in s.body: o=l(o)
        return s.up(o)+nn.functional.interpolate(x,scale_factor=4,mode='nearest')
m=V(); m.load_state_dict(torch.load('/home/claude/work/dl/realesr-animevideov3.pth',map_location='cpu')['params']); m.eval()
def up(im):
    x=torch.from_numpy(im[...,::-1].copy()).permute(2,0,1)[None].float()/255; h=x.shape[2]; out=[]
    with torch.no_grad():
        for y in range(0,h,120):
            a=max(0,y-20); b=min(h,y+140); o=m(x[:,:,a:b])[0]; out.append(o[:,(y-a)*4:(min(h,y+120)-a)*4])
    return (torch.cat(out,1).clamp(0,1)*255+.5).byte().permute(1,2,0).numpy()[...,::-1]
if __name__=='__main__':
    for f in sys.argv[1:]: cv2.imwrite(f.replace('.png','_x4.png'),up(cv2.imread(f))); print(f,flush=True)
