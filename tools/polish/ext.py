import re,json,collections
d=open('/home/claude/work/game/dig.la1','rb').read(); x=bytes(b^0x69 for b in d)
q=max((d,x),key=lambda q:len(re.findall(rb'/[A-Z_]{2,8}\.\d{3}/',q)))
u=collections.OrderedDict()
def grab(i):            # up to the 0 byte, control codes 0xFF nn xx xx become {n}
    out='';codes=[]
    while q[i]!=0:
        c=q[i]
        if c==0xFF:
            n=q[i+1]
            if n in(1,2,3,8): out+={1:'{n}',2:'{keep}',3:'{wait}',8:'{8}'}[n]; i+=2
            else: out+='%%%d%%'%n; i+=4
            continue
        out+=chr(c) if 32<=c<127 else '<%02x>'%c; i+=1
        if len(out)>600: break
    return out
for m in re.finditer(rb'/([A-Z_0-9]{2,8}\.\d{3})/',q):
    t=grab(m.end()); u.setdefault(m.group(1).decode(),set()).add(re.split(r'/[A-Z_0-9]{2,8}\.\d{3}/',t)[0])
json.dump({k:sorted(v) for k,v in u.items()},open('en.json','w'))
print(len(u),'multi',sum(len(v)>1 for v in u.values()))
s=collections.Counter(t for v in u.values() for t in v); print('unique',len(s),sum(len(t.split()) for t in s),'words'); print(collections.Counter(c for t in s for c in re.findall(r'<..>|\{\w\}|%\d+%|\{\w+\}',t)))
cr=[t for k,v in u.items() if k.startswith('CREDITS') for t in v]; print('credits words',sum(len(t.split()) for t in cr)); print(cr[:25])
