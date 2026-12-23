import sys
from find import *
from sheet import rgba
from PIL import Image,ImageDraw
miss=pickle.load(open('miss.pkl','rb')); U=defaultdict(list)
for c,m,sh,have,ar,who,x,y,w,hh in miss:
    if not(have>0 or c in(20,223,191,194,195)) or sh[1]>110 or (c in (1,2,3) ): continue
    a=C[(c,m)]; q=np.zeros((18,22),np.uint8); x0=x+w//2-11; y0=y-3
    for j in range(18):
        for i in range(22):
            if 0<=y0+j<a.shape[0] and 0<=x0+i<a.shape[1]: q[j,i]=a[y0+j,x0+i]
    U[(who,q[:13].tobytes())].append((c,m,x0,y0))
z=sorted(U.items(),key=lambda t:(t[0][0],-len(t[1]))); pickle.dump(z,open('missu.pkl','wb')); print(len(z),sum(len(v) for k,v in z))
a0,b0=int(sys.argv[1]),int(sys.argv[2]); N=18; Z=z[a0:b0]; S=Image.new('RGB',(N*92,((len(Z)+N-1)//N)*92),(95,95,115)); D=ImageDraw.Draw(S)
for n,(k,v) in enumerate(Z):
    c,m,x0,y0=v[0]; im=Image.fromarray(rgba(c,m)).crop((x0,y0,x0+22,y0+20)).resize((88,80),0); X,Y=n%N*92,n//N*92; S.paste(im,(X,Y+11),im); D.text((X,Y),f'{n+a0} {c}/{m} x{len(v)}',fill='white')
S.save('/tmp/sp/q.png')
