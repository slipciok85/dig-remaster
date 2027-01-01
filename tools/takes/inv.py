"reads the head of takes.dat: which patches and which takes with faces the suits have"
import struct,sys
b=open(sys.argv[1],'rb').read(12_000_000); o=0
def g(f):
    global o
    r=struct.unpack_from('<'+f,b,o); o+=struct.calcsize('<'+f); return r
print(g('4s2I2f')); 
for p in range(6):
    c=g('4i'); off=g('10f'); P=[]
    for s in range(3):
        for k in range(5): x,y,w,h=g('2h2H'); o+=w*h*5; P.append((s,k,w,h))
    print(p,c,[q[2:] for q in P])
