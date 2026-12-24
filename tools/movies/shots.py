# every shot of every movie with the part that the middle frame shows (172 of 200 lines). python shots.py -> /tmp/kd_N.jpg
import re,numpy as np,cv2,os,sys
R=4+768+64000; SHOW=172
K={}
for l in open('/home/claude/work/repo/tools/movie-framing.txt'):
    if l[0]=='#' or not l.strip(): continue
    p=l.split(); K[p[0]]=[(int(a),b=='~',int(c)) for a,b,c in(re.match(r'(\d+)([=~])(\d+)',q).groups() for q in p[1:])]
def movie(n):
    f='/home/claude/work/dump/%s.san.raw'%n; a=np.memmap(f,np.uint8,'r'); return a[:len(a)//R*R].reshape(-1,R)
def pic(M,i): r=M[min(max(i,0),len(M)-1)]; return r[4:772].reshape(256,3)[r[772:].reshape(200,320)]
def shots(n): # (first, last, middle line for 172 lines), glides are one shot with one line
    M=movie(n); N=len(M); k=K[n]; o=[]; i=0
    while i<len(k):
        j=i+1
        while j<len(k) and k[j][1]: j+=1
        e=k[j][0]-1 if j<len(k) else N; L=[q[2] for q in k[i:j]]; T=(min(L)+max(L))/2*28/50; o.append([k[i][0],e,round(T),len(L)>1]); i=j
    return o
if __name__=='__main__':
    T=[]
    for n in K:
        M=movie(n)
        for s,e,t,g in shots(n):
            for q in ([.5] if e-s<40 else [.15,.5,.85]):
                p=pic(M,int(s+(e-s)*q))[...,::-1].copy(); p=(p.astype(float)*1.25).clip(0,255).astype(np.uint8); d=p//4; v=d.copy(); v[t:t+SHOW]=p[t:t+SHOW]; v[t]=v[min(t+SHOW-1,199)]=(0,255,255); cv2.putText(v,f'{n} {s} t{t}{"~" if g else ""}',(3,12),0,.4,(0,255,0),1); T.append(v)
    c=9; per=c*12
    for a in range(0,len(T),per):
        q=T[a:a+per]; q+=[q[0]*0]*(-len(q)%c); cv2.imwrite(f'/tmp/kd_{a//per}.jpg',np.vstack([np.hstack(q[i:i+c]) for i in range(0,len(q),c)]),[1,84])
    print(len(T),-(-len(T)//per))
