import sys; sys.path.insert(0,'/tmp')
from find import *
import hv,struct
from collections import defaultdict
off=hv.n*hv.one; have=set(struct.unpack('<HH',hv.d[off+i*46:off+i*46+4].tobytes()) for i in range(hv.pl))
person=defaultdict(int)
for c,m in have: person[c]+=1
miss=[]
for (c,m) in C:
    if (c,m) in have: continue
    a=g(c,m)
    best=None
    for who,(hair,skin,ex) in WHO.items():
        if who=='old' and c not in (215,216,217,220,223,224,225,213,222): continue
        if who=='brink' and c in (215,223): continue
        h=isin(a,hair).astype(np.uint8); s=isin(a,skin)
        if h.sum()<8 or s.sum()<4: continue
        n,l,st,_=cv2.connectedComponentsWithStats(h,connectivity=8); k=1+st[1:,4].argmax()
        x,y,w,hh,ar=st[k]
        if ar<8: continue
        if best is None or ar>best[0]: best=(ar,who,x,y,w,hh)
    if best: miss.append((c,m,a.shape,person[c])+best)
by=defaultdict(list)
for q in miss: by[q[0]].append(q)
for c,l in sorted(by.items()): print(c,'have',person[c],'miss',len(l),{q[5] for q in l},[(q[1],q[2],q[4]) for q in l[:6]])
pickle.dump(miss,open('miss.pkl','wb')); print(len(miss))
