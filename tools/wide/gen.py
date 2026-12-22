# Two proposals for every side, painted by the diffusion model; kept in gen/
import sys,os,cv2,numpy as np,time,paint as p,sd
STYLE=', digital painting, 1990s science fiction adventure game background, painterly brush strokes, detailed, empty scene'
T={3:'violet alien tower ruins, gold curved bridge, dark cave',4:'dark blue asteroid surface with craters in black space with stars',5:'dark blue asteroid surface with craters in black space with stars',6:'dark violet asteroid rock surface with craters',7:'dark violet asteroid rock surface, black space with stars',8:'night rocky canyon, dark violet cliffs, blue moonlight',9:'dark brown and blue rough metal walls of a chamber',11:'golden cave with stone wall ruins, orange dark water with ripples and rocks',12:'dark brown engraved rough metal wall, blue shadows',14:'dark brown engraved rough metal wall, blue shadows',17:'grey metal equipment locker of a space shuttle, dark',19:'dark cave with crimson roots and rocks, bright opening',20:'purple desert sand with alien plants, large stone building',21:'purple dusk desert dunes, dry alien plants, stone pyramid wall',22:'blue rock cliffs by a purple sea at sunset',24:'dark teal cave hall, twisted roots, stone floor',28:'brown stone wall, old carved tablet',29:'dark blue ruin, orange lit carved stone wall, broken bridge',30:'dark blue rock cave with arches, sea at sunset',31:'violet alien stone tower, orange sea at sunset, rock cliff',32:'blue alien stone building, stone ledge above dark water at sunset',35:'dark blue stone wall with engraved lines',36:'blue grey fossil rock ground',37:'very dark cave, black rocks, brown shadows, alien plants',38:'purple cave wall, magenta carved stone bridge',40:'brown wall framed by twisted golden metal vines and leaves',41:'purple and orange canyon rocks, pool of violet water',42:'dark cave with stalactites, orange glow, violet rocks',43:'orange rocky cliff, blue frozen waterfall',45:'very dark brown rock',46:'ancient stone altar, yellow and violet rock canyon',49:'dark violet rock canyon, crystal shards',50:'dark red blurred background',51:'dark green stone wall with engraved lines',52:'bright blue sea with sky and white clouds',53:'dark brown sea cave, old wooden bridge, violet water',54:'purple rock cliff above calm purple water',55:'purple stone ledge, dark brown cliff, pink sky, sea',56:'violet stone ruins on sea shore at sunset',57:'violet rock wall with cracks',58:'very dark brown chamber, dim yellow light, stone floor',59:'dark violet stone wall with engraved lines',60:'golden cave wall with cracked stones, dark shadows',61:'orange rock canyon, big nest, teal waterfall',62:'brown canyon cliffs with golden light',63:'brown canyon valley with orange light, dark foreground rocks',64:'dark green cave, old carved wall, blue grey giant roots',67:'dark blue metal panels',69:'orange stone wall with engraved lines',70:'pink sea at sunset, blue rock tower, black iron bridge railing, dark blue ruin wall',71:'violet rock surface, dark rocks',73:'dark giant spider web cave, orange glowing strands, black shadows',74:'dark brown web with orange thick strands',76:'orange brown stone wall with engraved lines',77:'violet sea at night with orange glitter, purple sky',79:'dark blue blurred background',82:'golden cave chamber with stone columns, dark ruins, blue crystals',84:'blue rock cliff, dark boulders, orange sunset sky',85:'yellow brown sandstone',87:'very dark brown rock',90:'very dark red stone wall with engraved triangle',91:'violet blue rock cliff, purple sea at sunset, polished stone',92:'dark green cave with glowing crystals, twisted roots, wet floor',96:'dark brown red rock wall',97:'orange glowing rock wall, brown stone frame',100:'very dark blue cave floor with crystals, black shadows',101:'violet rock cliff path, stone',107:'dark red stone wall with orange ridges',108:'many glowing green crystal eggs, green cave wall',109:'dark violet cave, orange glowing web strands, brown sand floor',111:'dark violet cave with orange glowing arch, brown stone wall'}
X={'109r':'dark violet cave, thick orange root, black shadows','79l':'black dark blurred background','79r':'human forearm and wrist, black background','82r':'golden stone column, blue crystals behind, dark ruins','43r':'blue frozen waterfall, ice cliff, smooth','20l':'purple desert sand, alien plants with thin stems, large stone building','22r':'pink and blue rocks, orange rock cliff','30r':'purple sea at sunset, blue rocks','31r':'violet rock cliff, orange sea','32r':'dark sea at sunset, orange horizon, violet sky','43r':'blue frozen waterfall, ice cliff','43l':'orange rocky cliff with yellow light','53l':'dark brown sea cave rock, violet water','56l':'dark sea at sunset, orange sky','56r':'violet stone cliff wall with thin layered slabs, green vines','70l':'pink sea at sunset, blue rock ledge, black iron bridge railing','70r':'very dark blue carved ruin wall','84l':'blue rocks and boulders, cliff','91r':'purple sea at sunset, violet blue polished rock','55r':'pink sky above calm purple sea','55l':'dark brown cliff, purple stone ledge','73r':'dark cave, orange glowing strands, black shadows','8r':'violet rocky canyon at night','79r':'human hand, dark blue background','46r':'yellow and violet rock canyon, white stone slab','61l':'orange rock canyon wall','63r':'dark brown canyon rock','101l':'violet rock cliff path'}
SKIP={'101r','78r','78l','52l','103l','103r','106l','106r','110l','110r','65l','65r','15l','15r','13l','13r','47l','47r','66l','66r','72l','72r'}
C=192; G=64; STR=float(os.environ.get('STR','.72'))
import pickle; O=pickle.load(open('maps_old.pkl','rb'))
def norm(a,ref):
    "lift dark pictures to where the model is at home; returns the way back"
    q=max(25.,float(np.percentile(ref.max(-1),97)))/255; m=float(ref.mean())/255/q; g=float(np.clip(np.log(.42)/np.log(max(m,.02)),.45,1.)); f=lambda x:(255*np.clip(x/255./q,0,1)**g).astype(np.uint8); b=lambda x:255*q*(x/255.)**(1/g); return f(a),b
def window(im,done,y0,y1,s,seed,prompt,old=None):
    "im: rows x ... seen as right side; done: what is painted already (rows,G,3) with flags"
    pic,have=done; a=np.concatenate([im[y0:y1,-C:],np.where(have[y0:y1,None,None],pic[y0:y1],im[y0:y1,-1:])],1).astype(np.uint8); k=np.zeros(a.shape[:2],np.uint8); k[:,C-1:]=1; k[have[y0:y1],C-1:]=0
    if old is not None:
        t=~have[y0:y1]; a[t,C:]=old[y0:y1][t]
    a,back=norm(a.astype(np.float32),im[y0:y1,-C:].astype(np.float32))
    a=cv2.resize(a,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC); k=cv2.resize(k,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
    if s=='l': a,k=a[:,::-1].copy(),k[:,::-1].copy()
    y=sd.paint(a,k,prompt+STYLE,seed,steps=6 if old is None else 8,strength=1. if old is None else STR); 
    if s=='l': y=y[:,::-1]
    y=cv2.resize(y,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA); y=back(y.astype(np.float32)).round().clip(0,255).astype(np.uint8); m=~have[y0:y1]; pic[y0:y1][m]=y[:,-G:][m]; have[y0:y1]=1; return y[:,-G-6:-G]
def side(D,k,s,seed):
    pal,ix=D[k]; im=pal[ix[:,2:-2]]; im=im if s=='r' else im[:,::-1]; h=im.shape[0]; done=(np.zeros((h,G,3),np.uint8),np.zeros(h,bool)); pr=X.get(f'{k}{s}',T.get(k,'alien landscape')); old=None
    if seed%2==0:
        w,l,rr=O[k]; old=pal[l[:,::-1] if s=='l' else rr].astype(np.uint8)
    if h<=240:
        q=h//4*4; window(im,done,h-q,h,s,seed,pr,old); 
        if q<h: done[0][:h-q]=done[0][h-q]
    else:
        y=0
        while y<h:
            y1=min(h,y+232); y0=max(0,y1-232); window(im,done,y0,y1,s,seed,pr,old); y=y1
    return done[0]
if __name__=='__main__':
    D=p.rooms(); os.makedirs('gen',exist_ok=True); seeds=[int(x) for x in sys.argv[1].split(',')]; want=sys.argv[2:] or [f'{k}{s}' for k in sorted(D) for s in 'lr']
    for sd_ in seeds:
        for a in want:
            f=f'gen/{a}_{sd_}.png'
            if a in SKIP or os.path.exists(f): continue
            t=time.time()
            try: y=side(D,int(a[:-1]),a[-1],sd_)
            except Exception as e: print('ERR',a,repr(e)[:200],flush=True); continue
            cv2.imwrite(f,y[:,:,::-1]); print(a,sd_,round(time.time()-t,1),flush=True)
    print('ALL DONE',flush=True)
