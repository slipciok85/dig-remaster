# rain, thunder, the sound of a memory and of the crystals, all made here
import numpy as np
SR=24000; r=np.random.RandomState(7)
def bp(x,lo,hi):
    X=np.fft.rfft(x); f=np.fft.rfftfreq(len(x),1/SR); X*=1/(1+(lo/np.maximum(f,1))**4)/(1+(f/hi)**4); return np.fft.irfft(X,len(x))
def loop(x,n):      # the end runs into the beginning
    a=x[:n].copy(); k=len(x)-n; w=np.linspace(0,1,k); a[:k]=a[:k]*np.sqrt(w)+x[n:]*np.sqrt(1-w); return a
def norm(x,p): return x/np.abs(x).max()*p
def rain():
    n=SR*7; x=bp(r.randn(n+SR),350,7000)*.5+bp(r.randn(n+SR),80,400)*.35
    for _ in range(2600):        # single drops
        i=r.randint(0,n+SR-600); l=r.randint(60,240); x[i:i+l]+=np.sin(2*np.pi*r.uniform(1200,4800)*np.arange(l)/SR)*np.exp(-np.arange(l)/l*5)*r.uniform(.2,1.1)
    return norm(loop(x,n),.42)
def thunder(seed,near):
    q=np.random.RandomState(seed); n=int(SR*5.5); t=np.arange(n)/SR; e=np.zeros(n)
    for _ in range(9): a=q.uniform(0,1.9); e+=q.uniform(.3,1)*np.where(t>a,np.exp(-(t-a)*q.uniform(1.4,4)),0)*np.clip((t-a)*30,0,1)
    x=bp(q.randn(n),28,190 if not near else 420)*e
    if near: c=bp(q.randn(n),700,5000)*np.exp(-t*13)*.5; x=norm(x,1)+norm(c,.7)
    return norm(x*np.clip((5.5-t)*1.2,0,1),.8)
def chime():
    n=int(SR*4.2); t=np.arange(n)/SR; x=0
    for f,a,d in((293.66,1,1.1),(440,.7,1.3),(587.33,.55,1.5),(739.99,.35,1.9),(1174.66,.2,2.4),(1480,.12,2.8)): x=x+a*np.sin(2*np.pi*f*t+.8*np.sin(2*np.pi*f*2.01*t)*np.exp(-t*3))*np.exp(-t*d)*np.clip(t*18,0,1)
    return norm(x*np.clip((4.2-t)*2,0,1),.38)
def drone():
    n=SR*8; m=n+SR; t=np.arange(m)/SR; x=0
    for f,a in((55,1),(82.5,.6),(110.4,.5),(164.6,.3),(277,.12)): x=x+a*np.sin(2*np.pi*f*t+1.2*np.sin(2*np.pi*.125*t+f))
    w=bp(r.randn(m),1500,4200)*(np.clip(np.sin(2*np.pi*.75*t)*np.sin(2*np.pi*3.1*t+1),0,1)**2)*1.1    # like many voices, far away
    return norm(loop(x*.5+w,n),.5)
S={100:rain(),101:thunder(3,False),102:thunder(5,True),103:thunder(9,False),104:chime(),105:drone()}
if __name__=='__main__':
    for k,v in S.items(): print(k,len(v)/SR,np.abs(v).max().round(2))
