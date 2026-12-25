import struct,numpy as np,sys
sys.path.insert(0,'/home/claude/work/objs'); import dump; D=dump.D; ch=dump.ch
I=open('/home/claude/work/game/dig.la0','rb').read(); p=0
while p+8<=len(I):
    t=I[p:p+4]; n=struct.unpack('>I',I[p+4:p+8])[0]
    if t==b'DCOS': cos=I[p+8:p+n]
    p+=n
n=struct.unpack('<H',cos[:2])[0]; rooms=cos[2:2+n]; offs=struct.unpack('<%dI'%n,cos[2+n:2+n+4*n])
a0,b0=[(x,y) for k,x,y in ch(0,len(D)) if k=='LECF'][0]; loff={}
for k,x,y in ch(a0,b0):
    if k=='LOFF':
        for i in range(D[x]): r,o=struct.unpack('<BI',D[x+1+i*5:x+6+i*5]); loff[r]=o
def open_(c):
    if not rooms[c] or rooms[c] not in loff or offs[c]==0xffffffff: return None
    a=loff[rooms[c]]+offs[c]
    if D[a:a+4]!=b'AKOS': return None
    e=a+struct.unpack('>I',D[a+4:a+8])[0]; return {k:(x,y) for k,x,y in ch(a+8,e)}
def cels(c):
    B=open_(c)
    if not B or 'AKCI' not in B or 'AKCD' not in B: return None
    hd=struct.unpack('<6H',D[B['AKHD'][0]:B['AKHD'][0]+12]); of=D[B['AKOF'][0]:B['AKOF'][1]]; r=[]
    for i in range(len(of)//6):
        cd,ci=struct.unpack('<IH',of[i*6:i*6+6]); w,h,x,y=struct.unpack('<HHhh',D[B['AKCI'][0]+ci:B['AKCI'][0]+ci+8]); r.append((w,h,x,y,cd))
    return hd,D[B['AKPL'][0]:B['AKPL'][1]],r,B
if __name__=='__main__':
    want=set(map(int,sys.argv[1:]))
    for c in range(n):
        if rooms[c] in want:
            q=cels(c)
            if q: print('costume',c,'room',rooms[c],'codec',q[0][4],'cels',len(q[2]),'max',max((a[0],a[1]) for a in q[2]),'big',max(a[0]*a[1] for a in q[2]))
