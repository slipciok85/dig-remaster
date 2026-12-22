import json,re,sys
en=json.load(open('en.json')); U=[];seen={}
for k,v in en.items():
    if k.startswith('CREDITS'): continue
    t=v[0]
    if not re.search('[A-Za-z]',t) or t in seen: continue
    seen[t]=len(U); U.append(t)
json.dump(U,open('uniq.json','w'))
if __name__=='__main__':
    a,b=int(sys.argv[1]),int(sys.argv[2])
    if len(sys.argv)>3: print(len(U),sum(len(t.split()) for t in U))
    for i in range(a,min(b,len(U))): print(f'{i}|{U[i]}')
