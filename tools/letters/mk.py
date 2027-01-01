import glob,sys
from fontTools.ttLib import TTFont
from fontTools import merge
from PIL import Image,ImageDraw,ImageFont
def make(n,w):
    P=[]
    for part in ('latin','latin-ext'):
        f='x/%s/package/files/%s-%s-%d-normal.woff2'%(n,n,part,w); t=TTFont(f); t.flavor=None; o='/tmp/_%s_%s.ttf'%(n,part); t.save(o); P.append(o)
    m=merge.Merger(); t=m.merge(P); o='%s-%d.ttf'%(n,w); t.save(o); c=t.getBestCmap(); miss=[ch for ch in 'ąćęłńóśźżĄĆĘŁŃÓŚŹŻ„”–—…×%' if ord(ch) not in c]; print(n,w,'upm',t['head'].unitsPerEm,'missing',miss); return o
L=[]
for n,w in (('pixelify-sans',400),('pixelify-sans',700),('jersey-10',400),('jersey-15',400),('vt323',400),('silkscreen',400),('press-start-2p',400)):
    try: L.append(make(n,w))
    except Exception as e: print(n,w,'!!',e)
im=Image.new('RGB',(1500,110*len(L)),(30,22,50)); d=ImageDraw.Draw(im)
for i,f in enumerate(L):
    for k,s in enumerate((32,48)): d.text((10,i*110+4+k*44),'Zażółć gęślą jaźń. Gdzie jest Brink?  How long will the Pig hold out? 0123',font=ImageFont.truetype(f,s),fill=(255,230,170))
    d.text((1300,i*110+4),f,font=ImageFont.load_default(),fill=(255,255,255))
im.save('/tmp/fonts.png')
