"all walks and short steps of all three, after the captured walker (after anew.py, instead of anewside and anewwalk); what anew.py wrote stays. From: the run of Low again, after a captured runner: only the drawings and transitions that change -> suitsnew.dat, betweennew.dat"
import sys,struct,pickle,gzip,zlib,os; sys.argv=['x','a','b']; os.environ['VIEWS']='low_s low_f low_b low_S low_N low_sr low_fr low_br low_Sr low_Nr'; sys.path[:0]=['/home/claude/work/turn','/home/claude/work/stride','/home/claude/work/gait','/home/claude/work/fig','/home/claude/work/py']
from concurrent.futures import ProcessPoolExecutor
from pack import coded; from views import *; import mid; from packgait import read,entry,bgr; from rigpairs import rigged; import rig
T='/home/claude/work/testdata/'
o_=pickle.load(open('own.pkl','rb')); EXTRA=sorted({v[:2] for q in o_.values() for v in q.values() if v[0][-1] in '12'})
FULL='low_s low_f low_b brink_s mag_s brink_f brink_b mag_f mag_b low_S low_N brink_S brink_N mag_S mag_N'.split(); D={(d[0],d[1]):d[2:] for d in pickle.load(gzip.open('/tmp/drawn3.pkl','rb')) if d[0] in FULL}; SM=pickle.load(gzip.open('/tmp/small3.pkl','rb')); D.update({k:v[2:] for k,v in SM.items() if k in EXTRA})
no={(n,k):733+12*i+k for i,n in enumerate(FULL) for k in range(12)}; no.update({e:973+i for i,e in enumerate(EXTRA)}); slant_=lambda n:n.startswith(os.environ.get('WHO',''))
nr={k:v for k,v in no.items() if slant_(k[0])}; rn={v:k for k,v in nr.items()}; mine=lambda a:a in rn
def again(k):
    "every picture gets the room it needs; shifts say where its frame lies against the old one"
    n,i=k; v=make(n); F=[frames(v,[i/12],t)[0] for t in range(len(D[k][0]))]; on=np.max([f[0][...,3] for f in F],0)>0; ys=np.where(on.any(1))[0]; xs=np.where(on.any(0))[0]; a,b,c,d=ys[0],ys[-1]+1,xs[0],xs[-1]+1
    P=[f[0][a:b,c:d].copy() for f in F]; M=[trim(*f) for f in frames(v,[(i+t)/12 for t in(.2,.4,.6,.8)])] if n[-1] not in '12' else []
    return k,P,F[0][1]+int(c),F[0][2]+int(a),M,0
if __name__=='__main__':
    K=[rn[a] for a in rn if rn[a] in D]; na,o=read(T+'between.dat'); print(len(K),na)
    with ProcessPoolExecutor(2) as ex: N={r[0]:r[1:] for r in ex.map(again,K)}
    print('beyond the frame',sorted(((r[4],k) for k,r in N.items()),reverse=True)[:12]); import sys as _s; bigger=[k for k,r in N.items() if r[4]>25]; print(len(bigger))
    if os.environ.get('DRY'): raise SystemExit
    b=open(T+'suitsnew.dat','rb').read(); n0,m0=struct.unpack_from('<2I',b,4); p=12; keep=b''; c0=0 # what else is new stays
    for _ in range(m0):
        id_=struct.unpack_from('<I',b,p)[0]; z=struct.unpack_from('<I',b,p+16)[0]
        if id_ not in rn: keep+=b[p:p+20+z]; c0+=1
        p+=20+z
    assert p==len(b) and n0==na
    open(T+'suitsnew.dat','wb').write(b'DRN1'+struct.pack('<2I',na,len(K)+c0)+keep+b''.join(struct.pack('<I',nr[k])+coded(N[k][0]) for k in K)); print('kept',c0)
    pickle.dump({nr[k]:(N[k][1]-D[k][1],N[k][2]-D[k][2],D[k][0][0].shape[1]-(N[k][1]-D[k][1])-N[k][0][0].shape[1]) for k in K},open('shifts_%s.pkl'%(os.environ.get('WHO','') or 'all'),'wb'))
    J=[k for k in o if (mine(k[0]) or mine(k[1])) and not k[2] and (k[0] not in rn or rn[k[0]] in N) and (k[1] not in rn or rn[k[1]] in N)]; print(len(J),'transitions'); out=[]; todo=[]
    pic=lambda a:N[rn[a]][0][0] if a in rn else rig.art(a); hd=lambda q:float(np.mean(np.nonzero(q[4:48,:,3]>128)[1]))
    for i,j,f in J:
        dx,dy=struct.unpack_from('<2h',o[i,j,f],6); a,b=rn.get(i),rn.get(j)
        for r_,g in((a,-1),(b,1)): # the frames have other sizes now
            if r_: assert not f; dx+=g*(N[r_][1]-D[r_][1]); dy+=g*(N[r_][2]-D[r_][2])
        if a and b and a[0]==b[0] and a[0][-1] not in '12' and (b[1]-a[1])%12 in(1,11):
            fw=(b[1]-a[1])%12==1; s=a if fw else b; e=N[s]; r=N[a]; L=[(bgr(q.astype(np.float32)),x-(r[1] if fw else r[1]),y-r[2]) for q,x,y in e[3]]; L=L if fw else L[::-1]
            if not fw: xb,yb=N[b][1:3]; L=[(q,x+r[1]-xb+dx,y+r[2]-yb+dy) for q,x,y in L]
            out.append((i,j,f,dx,dy,L))
        elif b: todo.append((i,j,f,dx,dy,a,b))
        else: todo.append((j,i,f,-dx,-dy,None,a)); print('turned',i,j)
    with ProcessPoolExecutor(2) as ex: R=list(ex.map(rigged,[t[5:] for t in todo]))
    for (i,j,f,dx,dy,a,b),R_ in zip(todo,R):
        Pj,xj,yj=N[b][:3]; A_=pic(i); B_=Pj[0]; L=[]
        for st,(q,xh,yh) in enumerate(R_):
            t=.2*(st+1)
            if a: X=xh-N[a][1]+t*(dx-(xj-N[a][1])); Y=yh-N[a][2]+t*(dy-(yj-N[a][2]))
            else: hi,hj=hd(A_),hd(B_)+dx; X=(1-t)*hi+t*hj-hd(q); Y=yh-yj+dy+(1-t)*(A_.shape[0]-(dy+B_.shape[0]))
            L.append((bgr(q.astype(np.float32)),int(round(X)),int(round(Y))))
        if i>j: L=[(q,x-dx,y-dy) for q,x,y in L[::-1]]; i,j,dx,dy=j,i,-dx,-dy
        out.append((i,j,f,dx,dy,L))
    # the same places as before?
    bad=0
    for i,j,f,dx,dy,L in out:
        b=o[i,j,f]; p=10; O=[]
        for _ in range(struct.unpack_from('<H',b,4)[0]>>1): w,h,x,y,z=struct.unpack_from('<2H2hI',b,p); O.append((x,y,w,h)); p+=12+z
        d=max(max(abs(x-X),abs(y+q.shape[0]-Y-H)) for (q,x,y),(X,Y,W,H) in zip(L,O)) if len(O)==len(L) else 99
        if d==99: bad+=1; print('other count',i,j,len(L),len(O))
    E=[entry(i,j,f,dx,dy,L,mid.palette((bgr(pic(i).astype(np.float32)),bgr(pic(j).astype(np.float32))))) for i,j,f,dx,dy,L in out]
    was={k:v for k,v in read(T+'betweennew.dat')[1].items() if not (mine(k[0]) or mine(k[1]))}; E+=list(was.values()); print('kept',len(was))
    open(T+'betweennew.dat','wb').write(b'DRB2'+struct.pack('<2i',na,len(E))+b''.join(E)); print(len(E),'bad',bad,os.path.getsize(T+'suitsnew.dat'),os.path.getsize(T+'betweennew.dat'))
