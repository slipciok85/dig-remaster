# Portraits of the crew for the HD style. The three sheets were painted with ElevenLabs (base, mouths open, eyes shut),
# in the manner of the portraits of the Cocytans. Cuts the six squares, lays the open mouth and the shut eyes into
# the first picture, and writes /home/claude/work/portraits/<316..321>.bin for plus/pack.py:
# Low, Maggie, Brink, Brink when he is old, Miles, Borden; four pictures each: mouth shut, half open, open, eyes shut.
import cv2, numpy as np, struct, zlib
D='/home/claude/work/portraits/'; OUT=288
import sys
def fit(b,v):
    (dx,dy),_=cv2.phaseCorrelate(cv2.cvtColor(b,cv2.COLOR_BGR2GRAY).astype(np.float32),cv2.cvtColor(v,cv2.COLOR_BGR2GRAY).astype(np.float32))
    return cv2.warpAffine(v,np.float32([[1,0,-dx],[0,1,-dy]]),(v.shape[1],v.shape[0]),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
def mask(b,v,keep,grow,soft):
    d=np.abs(b.astype(int)-v).sum(2); m=(cv2.GaussianBlur((d>70).astype(np.float32),(0,0),4)>.18).astype(np.uint8)
    n,lab,st,cen=cv2.connectedComponentsWithStats(m); w8=[float(d[lab==i].sum()) for i in range(n)]; big=sorted(range(1,n),key=lambda i:-w8[i])
    if keep==2 and big:
        all_=big; big=[i for i in all_ if abs(cen[i][1]-cen[all_[0]][1])<50 and abs(cen[i][0]-cen[all_[0]][0])<190 and st[i,4]>120]
        if len(big)<2: big=[i for i in all_ if abs(cen[i][1]-cen[all_[0]][1])<100 and abs(cen[i][0]-cen[all_[0]][0])<240 and st[i,4]>30 and w8[i]>w8[all_[0]]*.04]
    big=big[:keep]
    if not big or w8[big[0]]<60000: return np.zeros(b.shape[:2]+(1,),np.float32),(0,0,1,1) # nothing changes here: eyes that are shut already
    if keep==1 and n>2: # the line of the jaw belongs to the mouth
        cx,cy=cen[big[0]]; big+=[i for i in range(1,n) if i not in big and abs(cen[i][0]-cx)<110 and 0<cen[i][1]-cy<130 and st[i,4]>150]
    m=np.isin(lab,big).astype(np.uint8); m=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(grow,grow)))
    ys,xs=np.where(m>0); box=(xs.min(),ys.min(),xs.max(),ys.max())
    return cv2.GaussianBlur(m.astype(np.float32),(0,0),soft)[...,None],box
def grid(I):
    'the squares of a sheet: three columns and two rows between black gaps'
    g=I.max(2); out=[]
    for prof,n in ((g.mean(0),3),(g.mean(1),2)):
        L=len(prof); dark=prof<18; cuts=[]
        for k in range(1,n):
            c=L*k//n; w=[i for i in range(c-40,c+40) if dark[i]]; cuts.append((min(w),max(w)) if w else (c,c))
        a0=next(i for i in range(L) if not dark[i]); a1=next(i for i in range(L-1,0,-1) if not dark[i])
        e=[a0]+[v for c in cuts for v in (c[0]-1,c[1]+1)]+[a1]; out.append([(e[i],e[i+1]) for i in range(0,len(e),2)])
    return out
sheet=[]
for first,name,people in ((316,'crew',('low','maggie','brink','brink_old','miles','borden')),(322,'cocytans',('keeper','inventor','child','old','mother','fist'))):
  try: B,O,K=[cv2.imread(D+'src/'+name+'_'+n+'.png') for n in ('base','open','blink')]; assert B is not None and O is not None and K is not None
  except Exception: print('no',name); continue
  X,Y=grid(B); side=min(min(b-a for a,b in X),min(b-a for a,b in Y))-6; n=0
  def cut(I,r,c): return I[Y[r][0]+3:Y[r][0]+3+side,X[c][0]+3:X[c][0]+3+side]
  for who,(r,c) in zip(people,((0,0),(0,1),(0,2),(1,0),(1,1),(1,2))):
      b=cut(B,r,c); o=fit(b,cut(O,r,c)); k=fit(b,cut(K,r,c))
      mm,_=mask(b,o,1,25,5); me,box=mask(b,k,2,13,3)
      f=[b,b*(1-.5*mm)+o*.5*mm,b*(1-mm)+o*mm,b*(1-me)+k*me]
      f=[cv2.resize(np.clip(i,0,255).astype(np.uint8),(OUT,OUT),interpolation=cv2.INTER_AREA) for i in f]
      # calm the grain of the paper, which would be most of the file, and keep 6 bits
      f=[(cv2.bilateralFilter(i,5,14,3)>>2<<2)|2 for i in f]
      for q in (1,2,3): same=(np.abs(f[q].astype(int)-f[0]).max(2)<=8); f[q][same]=f[0][same]
      e=[max(0,int(box[0]*OUT/side)-3),max(0,int(box[1]*OUT/side)-3),min(OUT,int(box[2]*OUT/side)+4),min(OUT,int(box[3]*OUT/side)+4)]
      f0=f[0][...,::-1].astype(np.int16); d=f0.copy(); d[:,1:]-=f0[:,:-1]
      raw=(d&255).astype(np.uint8).tobytes()+b''.join(((i[...,::-1].astype(np.int16)-f0)&255).astype(np.uint8).tobytes() for i in f[1:]); z=zlib.compress(raw,9)
      open(D+f'{first+n}.bin','wb').write(struct.pack('<HHHHHHHI',OUT,OUT,4,*e,len(z))+z); print(who,e,len(z)); n+=1
      sheet.append(np.hstack(f))
cv2.imwrite('/tmp/sp/portraits.png',np.vstack(sheet))
