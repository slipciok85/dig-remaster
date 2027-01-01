import json,re,struct,zlib,glob,sys
en=json.load(open('en.json')); U=json.load(open('uniq.json')); T={}
for f in sorted(glob.glob('t0?.txt')):
    for l in open(f,encoding='utf8'):
        l=l.rstrip('\n'); i,t=l.split('|',1); T[int(i)]=t
assert set(T)==set(range(len(U)))
H=dict(l.rstrip('\n').split('|') for l in open('head.txt',encoding='utf8')); out=[]; bad=0
ix={t:i for i,t in enumerate(U)}
for i,t in T.items():
    a,b=re.findall(r'%\d%',U[i]),re.findall(r'%\d%',t)
    if a!=b or (U[i].startswith('^')!=t.startswith('^')) or (U[i].endswith('^')!=t.endswith('^')) or ('%s' in U[i])!=('%s' in t): print('CHECK',i,U[i],'=>',t); bad+=1
    try: t.encode('cp1250')
    except Exception as e: print('CHAR',i,t); bad+=1
for k,v in en.items():
    s=v[0]
    if k.startswith('CREDITS'): t=H.get(s)
    else: t=T.get(ix.get(s,-1))
    if t and t!=s: out.append(f'={k}\t'+re.sub(r'%\d%','%___',t))
out.append('=SYSTEM.007\t%___: %___') # the names of things have no cases
d=open('/home/claude/work/game/video/digtxt.trs','rb').read().decode('latin1').replace('\r',''); M=dict((int(a),b) for a,b in (l.rstrip('\n').split('|',1) for l in open('mv.txt',encoding='utf8'))); n=0
for m in re.finditer(r'#define \w+ (\d+)\n(.*?)(?=\n\n|\Z)',d,re.S):
    i=int(m[1]); s=m[2]; code=re.match(r'(\^[fc]\d+)*',s)[0]
    if i in M: out.append(f'=MOVIE.{i}\t{code}{M[i]}'); n+=1
    else:
        L=s.split('\n'); r=[]
        for x in L:
            c=re.match(r'(\^[fc]\d+)*',x)[0]; b=x[len(c):]; r.append(c+H.get(b,b))
        if r!=L: out.append(f'=MOVIE.{i}\t'+'\\n'.join(r)); n+=1
ui=[l.rstrip('\n').split('|') for l in list(open('ui.txt',encoding='utf8'))+list(open('hints_ui.txt',encoding='utf8'))+list(open('plus_ui.txt',encoding='utf8'))]; assert all(len(x)==2 for x in ui),[x for x in ui if len(x)!=2]
out+=['>'+a+'\t'+b for a,b in ui]; raw=('\n'.join(out)+'\n').encode('utf8')
open(sys.argv[1],'wb').write(b'DRT1'+struct.pack('<I',len(raw))+zlib.compress(raw,9)); print(len(out),'lines, movie',n,'problems',bad,len(raw)//1024,'KB')
