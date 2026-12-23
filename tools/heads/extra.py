# heads that the matcher had skipped, looked at one by one: number in missview -> view
from label import *
import re
SPEC='''b 29-31 33 35 36 82 125-128 130-133 206-210 248-249 278-285 332 380-383 386-392 395-397 402 407 408 410 411 413-420 428-441 446-450 453-460 461 463
h 28 32 34 63-81 124 129 191 211 212 250-255 264 266 268 333-345 371-379 384 385 393 394 462 493-506
q 50 51 264 265 347 348 350 351 353 354 202 203
f 135 346 350 370 358 355
'''
def rng(t):
    for w in t.split():
        a,_,b=w.partition('-'); yield from range(int(a),int(b or a)+1)
def extra():
    z=pickle.load(open('/home/claude/work/heads/missu.pkl','rb')); V={}
    for l in SPEC.split('\n'):
        for i in rng(l[1:]) if l else (): V.setdefault(i,l[0])
    U={};R={}
    for i,v in sorted(V.items()):
        (who,_),l=z[i]; k=(who,b'extra%d'%i); u=[(c,m,x0+6,y0+3) for c,m,x0,y0 in l]; p=patch(*u[0]); b=boxof(who,p)
        if not b: print('no box',i); continue
        r,c=RC[NAME[v]]; mir=0 if v in 'fb' else int(direction(who,p)<0)
        U[k]=u; R[k]=((r,c,mir,(b[0]+b[1])/2,1.8),0,v)
    return U,R
if __name__=='__main__':
    U,R=extra(); print(len(U),RC)
