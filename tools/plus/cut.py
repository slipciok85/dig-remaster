# finds every line in the recordings (forced alignment) and cuts it out
import re,subprocess,sys,json,os,wave
import numpy as np
from pocketsphinx import Decoder,Config
sys.path.insert(0,'/home/claude/work/plus'); from parse import parse
P=parse(); V={}
for e in P:
    for (w,t,_),i in zip(e['lines'],e['ids']): V.setdefault(w,[]).append((i,t))
O={w:[x for x in l if x[0]<66] for w,l in V.items()}; Z={w:[x for x in l if 66<=x[0]<141] for w,l in V.items()}; T3={w:[x for x in l if 141<=x[0]<205] for w,l in V.items()}; T4={w:[x for x in l if x[0]>=205] for w,l in V.items()}; K=O['K']; Lo=O['L']; name={e['ids'][0]:e['name'] for e in P}
files={'K1':K[:5],'K2':K[5:10],'K3':K[10:],'C1':O['C'],'M1':O['M'],'B1':O['B'],'L1':Lo[:18],'L2':Lo[18:],'L3':Z['L'],'B2':Z['B'],'M2':Z['M'],'C2':Z['C'],'K4':Z['K'],'G1':Z['G'],'L4':T3['L'],'B3':T3['B'],'M3':T3['M'],'G2':T3['G'],'Q1':T3['Q'],'H1':T3['H'],'O1':sorted(T3['O']+T3['W']),'K5':T3['K']+T3['U'],'L5':T4['L'],'K6':T4['K'],'M4':T4['M']}
SUB={'asha':'asia','noru':'nor who','oru':'or who','ilo':'eel oh','ilos':'eel ohs','tam':'tom','sel':'sell','ven':'venn',"ilo's":'eel ohs','freiberg':'fry berg','robbins':'robins','tübingen':'to being in','ludger':'lood girl','cocytus':'coke it us','boston':'boston','splash':'splash'}
def norm(t):
    t=t.lower().replace('’',"'").replace("i'd",'i would').replace("she'd","she would"); t=re.sub(r"[^a-zäöü' ]",' ',t); return ' '.join(SUB.get(w,w) for w in t.split())
cfg=Config(); ok={l.split()[0].split('(')[0] for l in open(os.path.join(os.path.dirname(__import__('pocketsphinx').__file__),'model/en-us/cmudict-en-us.dict'),encoding='latin1')}
out='/home/claude/work/plus/cut'; os.makedirs(out,exist_ok=True); R={}
for f in (sys.argv[1:] or files):
    if not os.path.exists(f+'.mp3'): continue
    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',f+'.mp3','-ar','16000','-ac','1','-f','s16le',f+'.raw'],check=True); a=open(f+'.raw','rb').read(); x=np.frombuffer(a,np.int16)
    T=[(i,norm(t)) for i,t in files[f]]; bad=[w for i,t in T for w in t.split() if w not in ok]
    if bad: print(f,'unknown words',bad)
    T=[(i,' '.join(w for w in t.split() if w in ok)) for i,t in T]
    d=Decoder(lm=None,beam=1e-80,wbeam=1e-60,pbeam=1e-80,loglevel='FATAL'); d.set_align_text(' '.join(t for i,t in T)); d.start_utt(); d.process_raw(a,full_utt=True); d.end_utt()
    seg=[(s.word,s.start_frame/100,s.end_frame/100) for s in d.seg() if s.word not in('<s>','</s>','<sil>','[NOISE]','(NULL)','[SPEECH]')]
    n=sum(len(t.split()) for i,t in T); print(f,'words',n,'found',len(seg),'len %.1f'%(len(x)/16000)); 
    if len(seg)!=n: continue
    k=0; B=[]
    for i,t in T: m=len(t.split()); B.append((i,seg[k][1],seg[k+m-1][2])); k+=m
    env=np.sqrt(np.convolve((x/32768.)**2,np.ones(320)/320,'same'))
    # the cut goes to the quietest moment between two lines
    c=[0.]
    for (i,a0,a1),(j,b0,b1) in zip(B,B[1:]):
        lo,hi=int((a1-.12)*16000),int((b0+.12)*16000); w=env[max(0,lo):max(lo+1,hi)]; q=np.convolve(w,np.ones(1600)/1600,'same') if len(w)>1600 else w; c.append((lo+int(np.argmin(q)))/16000)
    c.append(len(x)/16000)
    for (i,a0,a1),s,e in zip(B,c,c[1:]): R[i]=(f,round(s,3),round(e,3)); print('  %d %.2f-%.2f (%.2f) %s'%(i,s,e,e-s,dict(files[f])[i][:40]))
j='/home/claude/work/plus/cuts.json'; old=json.load(open(j)) if os.path.exists(j) else {}; old.update({str(k):v for k,v in R.items()}); json.dump(old,open(j,'w'))
