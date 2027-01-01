"""the colours of every place, and in which place a figure is seen: python3 rooms.py -> match/seq/rooms.pkl"""
import struct,pickle,re,collections,numpy as np
def read(p='/home/claude/work/depth/rooms.bin'):
    b=open(p,'rb').read(); o=0; R={}
    while o+40<=len(b):
        h=struct.unpack_from('<10i',b,o); assert h[0]==0x524d,(o,h); o+=40; pal=np.frombuffer(b,np.uint8,768,o).reshape(256,3); o+=768+2*200*h[5]+h[7]*44
        if h[9] and h[1] not in R: R[h[1]]=pal.copy()
    return R
def places():
    A,O,L=pickle.load(open('/home/claude/work/drawn/match/seq/anims.pkl','rb')); W={}
    for c,L_ in O.items():
        r=collections.Counter()
        for n,q in L_: m=re.match(r'g\d+_r(\d+)$|r(\d+)_',n); r[int(m.group(1) or m.group(2))]+=1+(n[0]=='r')
        W[c]=[k for k,_ in r.most_common()]
    return W
if __name__=='__main__':
    R=read(); W=places(); pickle.dump((R,W),open('/home/claude/work/drawn/match/seq/rooms.pkl','wb')); print(len(R),'places'); print({c:W[c] for c in sorted(W) if c in (34,53,58,60,71,77,117,126,151,170,178,199,204,214,229,262)})
