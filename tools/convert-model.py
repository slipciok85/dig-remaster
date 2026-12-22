# pth -> ncnn (SRVGGNetCompact): conv/prelu chain, pixelshuffle 4, + nearest x4 of the input
import torch,struct,sys,numpy as np
src,out,name=sys.argv[1:4]
d=torch.load(src,map_location='cpu',weights_only=True); d=d.get('params_ema',d.get('params',d))
ids=sorted({int(k.split('.')[1]) for k in d})
L=[];b=open(f'{out}/{name}.bin','wb');blob='x1';bc=2
L.append(('Input','in0','0 1 data',''));L.append(('Split','sp','1 2 data x0 x1',''))
bc=3
for i in ids:
    w=d[f'body.{i}.weight'].numpy(); nb=f'b{i}'
    if w.ndim==4:
        bias=d[f'body.{i}.bias'].numpy()
        L.append(('Convolution',f'c{i}',f'1 1 {blob} {nb}',f'0={w.shape[0]} 1=3 4=1 5=1 6={w.size}'))
        b.write(struct.pack('<I',0x01306B47)); h=w.astype('<f2').tobytes(); h+=b'\0'*(-len(h)%4); b.write(h); b.write(bias.astype('<f4').tobytes())
    else:
        L.append(('PReLU',f'p{i}',f'1 1 {blob} {nb}',f'0={w.size}')); b.write(w.astype('<f4').tobytes())
    blob=nb;bc+=1
L.append(('PixelShuffle','ps',f'1 1 {blob} ps','0=4'));L.append(('Interp','up','1 1 x0 up','0=1 1=4.0 2=4.0'));L.append(('BinaryOp','add','2 1 ps up out','0=0'));bc+=3
open(f'{out}/{name}.param','w').write('7767517\n%d %d\n'%(len(L),bc)+''.join('%s %s %s %s\n'%l for l in L))
