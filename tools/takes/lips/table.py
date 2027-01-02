"""python3 table.py : how the mouth of everybody lies in his face, measured in the standing drawings -> remaster_mouth.inc"""
import json
N=(0,0)
FACES={
 ('low','front'):dict(line=[(52,81),(60,79.6),(69,79.6),(77,81)],middle=.5,a=.5,b=.5,high=10.5,raise_=.16,drop=3.4,back=0,chin=[(38,83),(46,92),(55,98),(74,98),(83,92),(91,83)],hinge=N,neck=9,shade=(59,70,85),wider=9,above=4.6,below=7.5,skin=[(46,82),(82,82),(55,76.3),(75,76.3),(54,89),(76,89)],line_=(122,52,30),shade_=(150,74,48)),
 ('low','slant'):dict(line=[(50.2,78.4),(56,77.2),(63,77.4),(69.8,79.6)],middle=.36,a=.42,b=.72,high=10,raise_=.14,drop=3.4,back=.28,chin=[(48.6,88),(49.5,95.5),(56,97),(70,97),(85,91.5),(98,85.5)],hinge=(101,72),neck=9,shade=(53,61,82),wider=4,above=4.4,below=7,skin=[(75,78),(75,85),(64,88),(55,90),(71,73.5),(63,74.3)],line_=(96,40,30),shade_=(130,58,36)),
 ('low','side'):dict(line=[(48.9,78.1),(53.5,77.4),(58.5,78),(64,80.2)],middle=0,a=0,b=.8,high=9.5,raise_=.12,drop=3.6,back=.42,chin=[(49.5,88),(49.8,95),(57,96.8),(70,96),(84,91),(95.5,86)],hinge=(99,71),neck=9,shade=(52,58,82.6),wider=4.5,above=4,below=7,skin=[(70,81),(69,87),(61,89),(55,90.5),(56,74),(74,77)],edge=[(48.4,73.5),(48.3,76),(48.1,77.9),(48.6,79),(49,81.2),(50.2,84),(49.6,87.5),(49.1,91),(49,94)],lip=2,line_=(150,72,36),shade_=(170,88,52)),
 ('brink','front'):dict(line=[(52.3,86.6),(59,83.6),(69,83.5),(77.3,87)],middle=.5,a=.5,b=.5,high=10.5,raise_=.16,drop=3.4,back=0,chin=[(42,90),(50,97),(57,102),(72,102),(80,97),(89,90)],hinge=N,neck=9,shade=(60,68,88.6),wider=7,above=4.4,below=7.5,skin=[(46,84),(83,84),(55,80),(75,80),(55,94),(74,94)],line_=(140,76,28),shade_=(176,100,42)),
 ('brink','slant'):dict(line=[(49.8,75.6),(55,75),(61.5,75.2),(67,76.8)],middle=.36,a=.42,b=.72,high=9.5,raise_=.14,drop=3.2,back=.28,chin=[(49.5,84),(50,90.5),(57,92),(68,91),(82,86.5),(95,81)],hinge=(97,67),neck=8,shade=(51,57,79.6),wider=4,above=4,below=6.5,skin=[(73,76),(72,82),(62,84.5),(56,86.5),(63,71),(71,71)],line_=(140,76,24),shade_=(150,86,34)),
 ('brink','side'):dict(line=[(49.4,74.3),(53.5,73.8),(59,74.5),(64,76.6)],middle=0,a=0,b=.8,high=9,raise_=.12,drop=3.4,back=.42,chin=[(50,84),(50.5,90),(57,91.5),(69,90.5),(82,86.5),(93,82)],hinge=(96,67),neck=8,shade=(52.5,57,80),wider=4.5,above=3.8,below=7,skin=[(70,76),(69,82),(62,85.5),(57,87),(57,70.6),(73,71)],edge=[(48.8,69.5),(48.8,71.8),(48.9,73.8),(49.3,74.8),(49.5,77.3),(51.2,80.2),(50.2,83),(49.7,87),(50.2,89.8)],lip=2,line_=(128,70,24),shade_=(150,86,34)),
 ('maggie','front'):dict(line=[(53.3,82.7),(60,82.3),(66.5,82.3),(72.9,82.7)],middle=.5,a=.5,b=.5,high=9,raise_=.14,drop=3,back=0,chin=[(42,85),(50,93.5),(58,98.3),(69,98.3),(77,93.5),(86,85)],hinge=N,neck=9,shade=(58,68,88.4),wider=6,above=4,below=7.5,skin=[(47,82),(79,82),(55,78.3),(72,78.3),(54,91),(73,91)],upper=2.3,lower=3.9,line_=(96,38,30),shade_=(176,98,76),upper_=(150,70,52),lower_=(186,96,76)),
 ('maggie','slant'):dict(line=[(53,83.7),(58,84),(63.5,84),(69,84.8)],middle=.36,a=.42,b=.7,high=8.5,raise_=.14,drop=3,back=.28,chin=[(54,88),(57.5,95),(61,98.5),(72,98),(84,93.5),(94.5,87)],hinge=(98,75),neck=8,shade=(56.5,63,89.4),wider=4,above=4,below=7,skin=[(75,84),(74,90),(67,93),(62,94),(66,79.5),(74,78)],upper=2.2,lower=3.9,line_=(96,38,30),shade_=(176,98,76),upper_=(150,70,52),lower_=(186,96,76)),
 ('maggie','side'):dict(line=[(46.6,81.7),(51,82),(56,82.6),(61,83.2)],middle=0,a=0,b=.8,high=8.5,raise_=.12,drop=3.1,back=.42,chin=[(50,90),(52,96),(56,98),(66,98),(80,94),(92,89)],hinge=(95,76),neck=8,shade=N+(0,),wider=4.5,above=3.6,below=6.5,skin=[(67,83),(66,89),(60,92.5),(56,93.5),(57,78),(67,77)],edge=[(45.3,76.5),(46,79),(46,81),(46.7,82.2),(47.6,84.3),(49.3,87.2),(50,90),(51,93.5),(52.5,96.5)],lip=2,upper=2,lower=3.4,line_=(84,32,28),shade_=(176,98,76),upper_=(146,62,48),lower_=(180,86,68)),
 ('lowsuit','front'):dict(line=[(54,82),(61,80),(70,80),(77.5,81.8)],middle=.5,a=.5,b=.5,high=10,raise_=.16,drop=2.2,back=0,chin=[(39,85),(47,92),(54,96.5),(76,96.5),(84,90),(91,83)],hinge=N,neck=4.5,shade=(60,72,85.4),wider=8,above=4.2,below=7.5,skin=[(46,86),(80,86),(58,76.6),(72,76.6),(56,91),(75,91)],line_=(140,66,40),shade_=(172,92,60)),
 ('lowsuit','slant'):dict(line=[(48.4,80.6),(54,79.2),(61.5,79.2),(68.8,80.8)],middle=.36,a=.42,b=.72,high=9.5,raise_=.14,drop=2.2,back=.2,chin=[(47.3,88),(47.8,94),(55,95.5),(70,95.5),(86,91),(101,85)],hinge=(104,73),neck=4.5,shade=(49.5,60,84.3),wider=4,above=3.8,below=7,skin=[(75,83),(74,88),(63,90),(54,90.5),(64,75.6),(80,84)],line_=(120,56,40),shade_=(186,108,78)),
 ('lowsuit','side'):dict(line=[(51.2,79),(54.5,78.5),(58.5,78.7),(62.8,80)],middle=0,a=0,b=.8,high=9,raise_=.12,drop=3,back=.42,chin=[(51.5,86),(51.5,92),(56,94.8),(66,94.5),(80,89.5),(91,84)],hinge=(93,74),neck=6,shade=N+(0,),wider=4.5,above=3.6,below=7,skin=[(68,81),(67,87),(61,89.5),(57,90.5),(57,75.5),(71,76)],edge=[(50.8,73.5),(51.1,76),(51,78.6),(51.4,79.8),(51.6,82),(53.2,84),(51.9,86.3),(51,89.5),(51.6,92.6)],lip=2,line_=(130,62,40),shade_=(170,88,52)),
 ('brinksuit','front'):dict(line=[(52,85.6),(60,83.2),(70,83.2),(78.8,85.8)],middle=.5,a=.5,b=.5,high=10,raise_=.16,drop=2.2,back=0,chin=[(38,89),(45,96),(52,101),(77,101),(86,96),(94,86)],hinge=N,neck=4.5,shade=(59,71,89),wider=7,above=4,below=7.5,skin=[(46,88),(85,89),(56,80),(75,80),(56,95),(76,95)],line_=(150,80,44),shade_=(150,84,46)),
 ('brinksuit','slant'):dict(line=[(48.8,76.2),(55,75.8),(63,76),(71,77)],middle=.36,a=.42,b=.72,high=9.2,raise_=.14,drop=2.2,back=.2,chin=[(48.3,84),(49.5,90.5),(57,92),(70,91.5),(86,87),(103,82)],hinge=(106,70),neck=4.5,shade=(50,57.5,81.3),wider=3.5,above=3.6,below=6.5,skin=[(78,79),(76,84),(64,86.5),(55,87),(62,71.6),(81,76)],line_=(150,80,40),shade_=(140,70,44)),
 ('brinksuit','side'):dict(line=[(49.8,74.9),(54,74.6),(58.5,74.6),(62.8,75.2)],middle=0,a=0,b=.8,high=8.8,raise_=.12,drop=3,back=.42,chin=[(50,83),(50.5,89.5),(56,91.8),(66,91.5),(80,87.5),(93,83)],hinge=(96,70),neck=6,shade=N+(0,),wider=4.5,above=3.4,below=7,skin=[(69,78),(68,84),(61,86.5),(57,87.5),(56,71),(72,72)],edge=[(49,69.5),(49.5,72),(49.5,74.3),(49.8,75.4),(49.9,78),(51.6,80.2),(50,82.8),(49.6,87),(50.4,90)],lip=2,line_=(150,80,44),shade_=(150,86,34)),
 ('maggiesuit','front'):dict(line=[(54.3,83),(60.5,82.5),(66.5,82.5),(73.2,83)],middle=.5,a=.5,b=.5,high=8.8,raise_=.14,drop=2.2,back=0,chin=[(43,86),(50,92.5),(57,96.8),(70,96.8),(77,92.5),(85,86)],hinge=N,neck=4,shade=N+(0,),wider=6,above=4.6,below=7,skin=[(48,84),(79,84),(55,78.3),(72,78.3),(54,91.5),(73,91.5)],upper=2.8,lower=4.2,line_=(96,30,40),shade_=(176,98,76),upper_=(150,58,56),lower_=(178,76,70)),
 ('maggiesuit','slant'):dict(line=[(55.3,84.4),(59.5,84.8),(64,85.3),(68.8,86.8)],middle=.36,a=.42,b=.7,high=8.4,raise_=.14,drop=2.2,back=.2,chin=[(55.5,92),(58,100),(64,101.8),(72,101.5),(84,97.5),(94,91)],hinge=(96,76),neck=4.5,shade=N+(0,),wider=3.5,above=4,below=7.5,skin=[(75,87),(74,93),(68,95.5),(63,96.5),(66,80),(76,81)],upper=2.3,lower=5,line_=(96,24,40),shade_=(176,98,76),upper_=(146,42,56),lower_=(168,52,62)),
 ('maggiesuit','side'):dict(line=[(45.8,81.4),(50.5,82.8),(55.5,84.8),(60.5,87.2)],middle=0,a=0,b=.8,high=8.4,raise_=.12,drop=2.6,back=.42,chin=[(52,92),(52.5,98),(57,101.5),(70,102),(86,102),(97,100)],hinge=(99,82),neck=5,shade=N+(0,),wider=4.5,above=4.4,below=6.5,skin=[(67,88),(66,94),(61,96),(58,97),(57,80),(68,82)],edge=[(44.4,76.5),(45,78.7),(45.2,80.9),(45.8,82.2),(47.2,85.5),(51,89),(51.8,92),(52,95),(52.4,98)],lip=2,upper=2.2,lower=3.8,line_=(84,28,36),shade_=(176,98,76),upper_=(140,58,58),lower_=(170,72,70)),
}
# the shut mouths as fitline.py has measured them. Everything else above was read off a grid that counts from the corner of a pixel, half a pixel too much
import os
_f=os.path.join(os.path.dirname(os.path.abspath(__file__)),'shut.json')
SHUT=json.load(open(_f)) if os.path.exists(_f) else {}
KEEP={('low','slant'):50.3,('brink','slant'):49.8,('lowsuit','slant'):48.4,('brinksuit','slant'):48.8}
for (n,s),q in FACES.items():
    e=SHUT.get(n+' '+s)
    if not e or n.startswith('maggie'): continue
    L=[(x+.5,y+.5) for x,y in e['line']]
    if (n,s) in KEEP:
        x0=KEEP[n,s]; L=[(x0,L[0][1]+(L[1][1]-L[0][1])*min(1,(x0-L[0][0])/(L[1][0]-L[0][0]))),*L[1:]]
    if n=='brinksuit' and s!='front': L=[(48.8,76.3),(55,75.6),(62.5,76),(70.5,76.7)] if s=='slant' else [(49.8,75),(54,74.5),(58.5,74.5),(63,74.9)]
    q['line']=L; q['line_']=tuple(e['line_'])
    if 'shade' in e and (n,s) not in (('low','side'),('brink','slant'),('brink','side'),('brinksuit','slant')): q['shade']=(e['shade'][0]+.5,e['shade'][1]+.5,e['shade'][2]+.5); q['shade_']=tuple(e['shade_'])
FACES['low','side'].update(shade=(52.5,58,82.6),shade_=(184,86,40)); FACES['brink','slant'].update(shade=(51,56.5,79.5),shade_=(112,42,6)); FACES['brink','side'].update(shade=(52,56.5,80.2),shade_=(104,52,20)); FACES['brinksuit','slant'].update(shade=(50,57,81.4),shade_=(117,44,30))
ORDER=[(p+s,v) for s in ('','suit') for p in ('low','brink','maggie') for v in ('front','slant','side')]
# where the skin begins at the far edge of a face seen aslant: nothing is painted beyond it
for n,L in dict(low=[(45.5,68),(46.6,74),(48.3,80),(50.1,86),(50.1,100)],brink=[(50.6,68),(49.8,76),(50.6,84),(51.1,92),(51.1,100)],maggie=[(47.3,68),(49.6,77),(52.3,83),(54.9,89),(58.6,95),(62,100)],lowsuit=[(44.6,68),(45.1,74),(47,80),(47.6,86),(48.3,92),(48.3,100)],brinksuit=[(49.3,68),(48.6,74),(49.2,80),(49.6,89),(49.6,100)],maggiesuit=[(48,70),(50.1,77),(52.5,83),(55,89),(57.3,95),(59.5,101)]).items(): FACES[n,'slant']['edge']=[(x+.5,y+.5) for x,y in L]
for v,a,b in (('front',(140,64,42),(186,98,72)),('slant',(138,58,30),(172,84,54)),('side',(122,46,26),(164,78,48))): FACES['maggie',v].update(upper_=a,lower_=b)
for v,a,b in (('front',(150,58,54),(182,84,74)),('slant',(146,46,56),(170,58,66)),('side',(138,54,50),(170,82,72))): FACES['maggiesuit',v].update(upper_=a,lower_=b)
# how the drawn mouths are laid on each face: how high above the line and below it, how far the lips stand out
FIT={('low','front'):(.58,.72,1),('low','slant'):(.62,.70,.8),('low','side'):(.74,.76,.5),('brink','front'):(.58,.72,1),('brink','slant'):(.62,.70,.8),('brink','side'):(.74,.76,.55),
 ('maggie','front'):(.50,.70,1),('maggie','slant'):(.56,.68,.9),('maggie','side'):(.58,.66,.5)}
for (n,s_) in list(FIT): FIT[n+'suit',s_]=FIT[n,s_]
FIT.update({('maggiesuit','front'):(.62,.84,1),('maggiesuit','slant'):(.64,.86,.9),('maggiesuit','side'):(.60,.70,.45),('lowsuit','side'):(.74,.76,.38),('brinksuit','side'):(.74,.76,.38)})
LEAN=dict(maggie=.9,maggiesuit=.9,low=.4,brink=.4,lowsuit=.3,brinksuit=.3)
DROP={'front':3.2,'slant':3.2,'side':3.4}
def f(v): return ('%.4g'%v)+('f' if '.' in '%.4g'%v else '.0f')
def pts(L,n): L=[(x-.5,y-.5) if (x,y)!=N else N for x,y in L]+[N]*(n-len(L)); return '{ '+', '.join('{ %s, %s }'%(f(x),f(y)) for x,y in L)+' }'
def rgb(c): return '{ { %d, %d, %d } }'%tuple(c)
def write(path):
    o=['// Made by tools/takes/lips/table.py: how the mouth of everybody lies in his face. Low, Brink and Maggie, and the same three in their space suits; from the front, aslant, from the side','static const Face kFaces[6][3] = {']
    for i,k in enumerate(ORDER):
        q=FACES[k]; up,down,out=FIT[k]; drop=min(q['drop'],DROP[k[1]])
        if i%3==0: o.append('\t{ // '+k[0])
        o.append('\t\t{ '+', '.join([pts(q['line'],4),f(up),f(down),f(out),f(LEAN.get(k[0],.5)),f(drop),f(q['back']),pts(q['chin'],6),pts([q['hinge']],1)[2:-2],f(q['neck']),'{ %s }'%', '.join(f(v-.5 if v else 0) for v in q['shade']),f(q['wider']),f(q['above']),f(q['below']),pts(q['skin'],6),pts(q.get('edge',[]),9),str(q.get('lip',0)),rgb(q['line_']),rgb(q['shade_']),rgb(q.get('upper_',(0,0,0))),rgb(q.get('lower_',(0,0,0)))])+' },')
        if i%3==2: o.append('\t},')
    o.append('};'); open(path,'w').write('\n'.join(o)+'\n')
if __name__=='__main__': write('/home/claude/work/scummvm/backends/graphics/opengl/remaster_mouth.inc')
