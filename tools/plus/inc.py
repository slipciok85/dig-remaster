import sys; sys.path.insert(0,'/home/claude/work/plus'); from parse import parse
P=parse(); q=lambda s:'"'+s.replace('\\','\\\\').replace('"','\\"')+'"'; o=['/* Generated from tools/plus/story.txt. */','static const PlusLine kLines[] = {']
o+=["	{ '%s', %s },"%(w,q(t)) for e in P for w,t,_ in e['lines']]+['};','static const PlusRecord kRecords[] = {']
o+=['	{ %d, %d, %d, %s, %d },'%(e['room'],e['x'],e['y'],q(e['title']),e['ids'][0]) for e in P if e['kind']=='R']+['};','static const PlusScene kScenes[] = {']
o+=['	{ %s, PLUS_IF(%s), %d, %d },'%(q(e['name']),e['cond'],e['ids'][0],len(e['ids'])) for e in P if e['kind']=='S']+['};','static const PlusScene kCalls[] = {']
o+=['	{ %s, nullptr, %d, %d },'%(q(e['name']),e['ids'][0],len(e['ids'])) for e in P if e['kind']=='D']+['};']
open('/home/claude/src/scummvm/engines/scumm/remaster_plus.inc','w').write('\n'.join(o)+'\n')
u=[]; 
for e in P:
    if e['kind']=='R': u.append(e['title']+'|'+e['pl'])
    for w,t,p in e['lines']: assert '|' not in t+p; u.append(t+'|'+p)
seen=set(); u=[x for x in u if not (x.split('|')[0] in seen or seen.add(x.split('|')[0]))]
open('/home/claude/work/pl/plus_ui.txt','w',encoding='utf8').write('\n'.join(u)+'\n'); print(len(u),sum(e['kind']=='S' for e in P),'scenes')
