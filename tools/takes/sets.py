"the portraits as the game has them: sets.load(i) -> list of the states, rgb"
import sys,struct,zlib,numpy as np,glob,os
MEM='/home/claude/work/testdata/memory.dat'
def offsets():
    pass
def parse(b):
    w,h,kinds=struct.unpack('<3H',b[:6]); eyes=struct.unpack('<4H',b[6:14]); packed=struct.unpack('<I',b[14:18])[0]; count=1 if kinds&0x8000 else kinds; o=np.frombuffer(zlib.decompress(b[18:18+packed]),np.uint8).reshape(count,h,w,3).copy(); S=[np.cumsum(o[0],1).astype(np.uint8)]
    for k in range(1,count): S.append((S[0].astype(np.int32)+o[k]).astype(np.uint8))
    p=18+packed
    if kinds&0x8000:
        for k in range(1,min(17,kinds&255)):
            x,y,cw,ch,size=struct.unpack('<4HI',b[p:p+12]); q=np.frombuffer(zlib.decompress(b[p+12:p+12+size]),np.uint8).reshape(ch,cw,3); a=S[0].copy(); a[y:y+ch,x:x+cw]=(a[y:y+ch,x:x+cw].astype(np.int32)+q).astype(np.uint8); S.append(a); p+=12+size
    return S,eyes
def load(i):
    for d in ('/home/claude/work/portraits/%d.bin','/home/claude/work/tablet/%d.bin'):
        if os.path.exists(d%(316+i)): return parse(open(d%(316+i),'rb').read())
