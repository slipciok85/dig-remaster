# pictures of a costume in the colours of its room, for trying out how animals and things are redrawn (they stay here)
import sys,struct,numpy as np
sys.path.insert(0,'/home/claude/work/objs'); import dump; D=dump.D; ch=dump.ch; find=dump.find
I=open('/home/claude/work/game/dig.la0','rb').read(); p=0
while p+8<=len(I):
    n=struct.unpack('>I',I[p+4:p+8])[0]
    if I[p:p+4]==b'DCOS': cos=I[p+8:p+n]
    p+=n
n=struct.unpack('<H',cos[:2])[0]; rooms=cos[2:2+n]; offs=struct.unpack('<%dI'%n,cos[2+n:2+n+4*n])
a0,b0=[(x,y) for k,x,y in ch(0,len(D)) if k=='LECF'][0]; loff={}
for k,x,y in ch(a0,b0):
    if k=='LOFF':
        for i in range(D[x]): r,o=struct.unpack('<BI',D[x+1+i*5:x+6+i*5]); loff[r]=o
def palettes(r):
    o=[]; a=loff[r]; e=a+struct.unpack('>I',D[a+4:a+8])[0]
    for p0,p1 in find(a+8,e,'PALS'):
        for w0,w1 in find(p0,p1,'WRAP'): o+=[np.frombuffer(D[x:x+768],np.uint8).reshape(256,3) for x,y in find(w0,w1,'APAL')]
    return o
def frames(c):
    a=loff[rooms[c]]+offs[c]; e=a+struct.unpack('>I',D[a+4:a+8])[0]; B={k:(x,y) for k,x,y in ch(a+8,e)}
    codec=struct.unpack('<6H',D[B['AKHD'][0]:B['AKHD'][0]+12])[4]; pal=np.frombuffer(D[B['AKPL'][0]:B['AKPL'][1]],np.uint8); of=D[B['AKOF'][0]:B['AKOF'][1]]; out=[]
    for i in range(len(of)//6):
        cd,ci=struct.unpack('<IH',of[i*6:i*6+6]); w,h=struct.unpack('<HH',D[B['AKCI'][0]+ci:B['AKCI'][0]+ci+4]); q=B['AKCD'][0]+cd
        if codec==1:
            sh,m=(4,15) if len(pal)<=16 else (3,7) if len(pal)<=32 else (2,3); k=0; o=np.zeros(w*h,np.int32)
            while k<w*h:
                v=D[q]; q+=1; rep=v&m; v>>=sh
                if not rep: rep=D[q]; q+=1
                o[k:k+rep]=v; k+=rep
            im=o.reshape(w,h).T; idx=np.where(im>0,pal[np.minimum(im,len(pal)-1)],0)
        elif codec==5:
            im=np.zeros((h,w),np.int32)
            for y in range(h):
                l=struct.unpack('<H',D[q:q+2])[0]; z=q+2; q=z+l; x=0
                while z<q and x<w:
                    v=D[z]; z+=1; k=(v>>1)+1
                    if v&1: im[y,x:x+k]=D[z]; z+=1
                    else: im[y,x:x+k]=np.frombuffer(D[z:z+min(k,w-x)],np.uint8); z+=k
                    x+=k
            idx=im
        else: continue
        out.append((im>0,idx))
    return out
