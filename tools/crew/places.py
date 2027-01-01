"in which scenes somebody is put somewhere else from one picture to the next one while his feet do not move: python3 places.py"
import sys; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import os; os.chdir('/home/claude/work/drawn')
import seq,ridge,edits,pickle,numpy as np
T=pickle.load(open('match/seq/table.pkl','rb')); R0=ridge.pictures('match/rm_all'); from acts import load; A,P=load(); at={(p['costume'],p['key']):p for p in P}; art={t['art']:t for t in T}; REAL=seq.real(); seen=set()
for c in sorted(REAL):
    for r,a,d,L in REAL[c]:
        last={}
        t=0
        for k,n in L:
            p=at.get((c,k))
            if p is None: continue
            for q in p['parts']:
                w=art.get(q[0])
                if not w: continue
                x,y=w['at']; X=(w['w']-x if q[4] else x); X,Y=q[1]+X*q[3]/8,q[2]+y*q[3]/8; now=(w['does'],w['clip'],w['number'],w['sight'],w['mirrored'],X,Y,q[3]); o=last.get(w['person'])
                if o and abs(o[7]-now[7])<.02:
                    d_=np.hypot(X-o[5],Y-o[6]); same=o[:3]==now[:3] if w['does']!=3 else (o[1]==now[1] and abs(o[2]-now[2])<6)
                    if d_>1.2 and w['does']!=2 and same: 
                        s=(c,w['person'],round(X),round(Y),w['clip'],w['number'])
                        if s not in seen: seen.add(s); print('%d anim %d t %.1f %s %s #%s from %.1f,%.1f to %.1f,%.1f (%.1f)'%(c,a,t/10,w['person'],w['clip'] or 'stands %s'%w['sight'],w['number'],o[5],o[6],X,Y,d_))
                last[w['person']]=now
            t+=n
            if t>400: break
