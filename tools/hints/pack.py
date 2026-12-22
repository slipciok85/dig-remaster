# hints.txt -> remaster_hints.inc (English and the conditions) and ../pl/hints_ui.txt (Polish)
import sys,re
L=[l.rstrip('\n') for l in open('hints.txt') if l.strip() and l[0]!='#']; out=[]; pl=[]; i=0; n=0
esc=lambda s:s.replace('\\','\\\\').replace('"','\\"')
while i<len(L):
    assert L[i][0]=='@',L[i]; a=[x.strip() for x in L[i][1:].split('|')]
    if len(a)>4: a=[a[0],a[1]]+[x.strip() for x in re.split(r'(?<!\|)\|(?!\|)',L[i][1:])[2:]]
    assert len(a)==4,a; t=L[i+1:i+7]; assert len(t)==6 and not any(x[0]=='@' for x in t),a; i+=7; n+=1
    out.append('	{ "%s", { %s }, HINT_IF(%s), HINT_IF(%s),\n		{ "%s",\n		  "%s",\n		  "%s" } }'%(a[0],', '.join(a[1].split()),a[2],a[3],*[esc(re.sub(r'\{.*\}','',t[k])) for k in(0,2,4)]))
    c=re.search(r'\{(.*)\}',t[4]); extra=c.group(1).split() if c else []
    out[-1]=out[-1][:-2]+', %s, %s }'%((extra[1],extra[2]) if extra[:1]==['code'] else ('-1','0') if extra else ('0','0'))
    for k in(0,2,4): pl.append(re.sub(r'\{.*\}','',t[k])+'|'+re.sub(r'\{.*\}','',t[k+1]))
open(sys.argv[1],'w').write('/* Generated from tools/hints/hints.txt. */\n'+',\n'.join(out)+'\n'); open('/home/claude/work/pl/hints_ui.txt','w').write('\n'.join(pl)+'\n'); print(n,'steps')
