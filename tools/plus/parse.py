import re
def parse():
    L=open('/home/claude/work/plus/story.txt',encoding='utf8').read().split('\n'); out=[]; i=0; cur=None
    while i<len(L):
        l=L[i]
        if not l or l[0]=='#': i+=1; continue
        m=re.match(r'R (\d+) \| (\d+) (\d+) (\d+) \| (.*) \| (.*)$',l)
        if m: cur=dict(kind='R',name='r'+m[1],n=int(m[1]),room=int(m[2]),x=int(m[3]),y=int(m[4]),title=m[5],pl=m[6],lines=[]); out.append(cur); i+=1; continue
        m=re.match(r'S (\w+) \| (.*)$',l)
        if m: cur=dict(kind='S',name=m[1],cond=m[2],lines=[]); out.append(cur); i+=1; continue
        m=re.match(r'D (\w+)$',l)
        if m: cur=dict(kind='D',name=m[1],lines=[]); out.append(cur); i+=1; continue
        m=re.match(r'([KCLMBGQHOUW]) (.*)$',l); assert m,l; cur['lines'].append((m[1],m[2],L[i+1])); i+=2
    k=0
    for e in out:
        e['ids']=[]
        for _ in e['lines']: e['ids'].append(k); k+=1
    return out
if __name__=='__main__':
    P=parse(); V={}
    for e in P:
        for (w,t,_),i in zip(e['lines'],e['ids']): V.setdefault(w,[]).append((i,t))
    for w,l in V.items(): print('=====',w,len(l)); print('\n\n'.join(t for i,t in l))
