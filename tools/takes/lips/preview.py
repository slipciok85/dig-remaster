"""python3 preview.py out.png names title : every position of the mouth in every head, for him to look at"""
from lips import *
from PIL import Image,ImageDraw,ImageFont
out=sys.argv[1]; names=sys.argv[2].split(','); title=sys.argv[3]; T=Takes(); K=3; B=(6,8,122,126); W,H=(B[2]-B[0])*K,(B[3]-B[1])*K
WHO=dict(low='Low',brink='Brink',maggie='Maggie'); VIEW=('z przodu','na ukos','z boku'); COL=(('tak jak narysowany',None),('zamknięte (m, b, p)',0),('lekko otwarte (i, s)',1),('pół otwarte (e)',2),('otwarte (a)',3),('okrągłe (o, u)',4),('mruga: w połowie','l1'),('oczy zamknięte','l2'))
f=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',s); L=150; top=84
I=Image.new('RGB',(L+W*len(COL),top+(H+4)*len(names)*3),(22,24,28)); D=ImageDraw.Draw(I); D.text((14,10),title,font=f(24),fill=(240,240,240))
for i,(c,_) in enumerate(COL): D.text((L+W*i+10,50),c,font=f(18),fill=(250,205,120) if i else (170,175,185))
y=top
for n in names:
    for s in range(3):
        t=T.find(PEOPLE.index(n),0,s)[0]; c,a=T.draw(t,0,1); c,a=c[0],a[0]; m=t['face'][0]; D.text((10,y+H//2-22),WHO[n.replace('suit','')],font=f(24),fill=(240,240,240)); D.text((10,y+H//2+10),VIEW[s],font=f(16),fill=(170,175,185))
        for i,(_,p) in enumerate(COL):
            d=np.dstack([(c.astype(int)*a[...,None]//255),a]).astype(np.uint8) if p is None else paint(c,a,t['x0'],t['y0'],PEOPLE.index(n),s,m,0,lids=int(p[1])) if isinstance(p,str) else paint(c,a,t['x0'],t['y0'],PEOPLE.index(n),s,m,p); q=crop(d,t['x0'],t['y0'],m,K,B); g=np.zeros(q.shape[:2]+(3,))+(84,92,104); q=(q[...,:3]+g*(1-q[...,3:]/255)).clip(0,255).astype(np.uint8); I.paste(Image.fromarray(q),(L+W*i,y))
        y+=H+4
I.save(out); print(I.size)
