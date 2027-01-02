"python3 sheet.py out.png names [K] [poses]: the standing face with every position of the mouth"
from lips import *
out=sys.argv[1]; names=sys.argv[2].split(','); K=int(sys.argv[3]) if len(sys.argv)>3 else 4; PS=[int(v) for v in sys.argv[4].split(',')] if len(sys.argv)>4 else [0,1,2,6,4]; V=sys.argv[5].split(',') if len(sys.argv)>5 else SIGHT[:3]
T=Takes(); O=[]
for n in names:
    for s in range(3):
        if SIGHT[s] not in V: continue
        t=T.find(PEOPLE.index(n),0,s)[0]; c,a=T.draw(t,0,1); c,a=c[0],a[0]; m=t['face'][0]; B=(26,50,106,118); r=[on(crop(np.dstack([(c.astype(int)*a[...,None]//255),a]).astype(np.uint8),t['x0'],t['y0'],m,K,B))]
        for p in PS: d=paint(c,a,t['x0'],t['y0'],PEOPLE.index(n),s,m,sound(p)); r.append(on(crop(d,t['x0'],t['y0'],m,K,B)))
        r=np.hstack(r); cv2.putText(r,n+' '+SIGHT[s],(4,13),0,.42,(255,255,255),1); O.append(r)
cv2.imwrite(out,np.vstack(O)[...,::-1]); print(np.vstack(O).shape)
