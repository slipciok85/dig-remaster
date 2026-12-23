# recordings -> 6xx.wav for memory.dat
import subprocess,numpy as np,sys
from scipy.signal import butter,sosfilt
SR=24000
def rd(f): return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f+'.mp3','-ac','1','-ar',str(SR),'-f','s16le','-'],capture_output=True).stdout,np.int16)/32768.
def bp(x,a,b): return sosfilt(butter(2,[a,b],'band',fs=SR,output='sos'),x)
def wr(k,x,peak,fade=.02,out=.15):
    x=x/np.abs(x).max()*peak; n=int(fade*SR); m=min(len(x)//2,int(out*SR))
    if n: x[:n]*=np.linspace(0,1,n)
    if m: x[-m:]*=np.linspace(1,0,m)**1.5
    p=(np.clip(x,-1,1)*32000).astype(np.int16).tobytes()
    subprocess.run(['ffmpeg','-loglevel','error','-y','-f','s16le','-ar',str(SR),'-ac','1','-i','-','-c:a','adpcm_ima_wav','-block_size','1024','-bitexact','%d.wav'%k],input=p,check=True); print(k,round(len(x)/SR,2),round(20*np.log10(np.sqrt((x**2).mean())),1))
def trim(x,db=-34,pre=.004,post=.05):
    g=np.where(np.abs(x)>np.abs(x).max()*10**(db/20))[0]; return x[max(0,g[0]-int(pre*SR)):g[-1]+int(post*SR)].copy()
def even(x,s=1.2): # the slow swell taken out
    n=int(s*SR); e=np.sqrt(np.convolve(np.pad(x**2,n,'reflect'),np.hanning(2*n+1)/np.hanning(2*n+1).sum(),'valid')); return x/np.maximum(e,1e-5)
def loop(x,k=2.):
    k=int(k*SR); n=len(x)-k; a=x[:n].copy(); w=np.linspace(0,1,k); a[:k]=a[:k]*np.sqrt(w)+x[n:]*np.sqrt(1-w); return a
def lp(k,x,rms):
    x=x/np.sqrt((x**2).mean())*rms; p=(np.clip(x,-1,1)*32000).astype(np.int16).tobytes()
    subprocess.run(['ffmpeg','-loglevel','error','-y','-f','s16le','-ar',str(SR),'-ac','1','-i','-','-c:a','adpcm_ima_wav','-block_size','1024','-bitexact','%d.wav'%k],input=p,check=True); print(k,'loop',round(len(x)/SR,2),np.abs(x).max().round(2))
wr(650,trim(rd('open2')),.6); wr(651,trim(rd('open1'))[int(.25*SR):],.45); wr(652,trim(rd('take3'),-26),.5); wr(653,trim(rd('take1'),-26),.45)
wr(654,trim(rd('tick2')),.35,0,.08); wr(655,trim(rd('tick3')),.4,0,.12); t=trim(rd('tap3')); wr(656,t+.5*np.pad(trim(rd('tick3')),(0,len(t)))[:len(t)],.5,0,.2)
for b,n in ((660,'stone'),(664,'gust'),(668,'metal'),(672,'beast'),(676,'splash'),(680,'crystal'),(684,'rustle')):
    for i in range(4): wr(b+i,trim(rd('%s%d'%(n,i)),-40),.6,.05 if b in(664,668,680) else .01,.6)
for i in range(3):
    x=bp(rd('radio%d'%i),420,2700); d=(.55,.8,.4)[i]; x=x[:int(d*SR)]; t=np.arange(len(x))/SR; g=np.abs(np.sin(2*np.pi*(3+i)*t+i))**.5*.6+.4; wr(688+i,x*g,.4,.01,.08)
x=rd('breath0'); T=4.8; t=np.arange(len(x))/SR; ph=(t%T)
i=np.clip(ph/.35,0,1)*np.clip((1.5-ph)/.4,0,1); o=np.clip((ph-1.9)/.3,0,1)*np.clip((3.9-ph)/1.1,0,1); y=bp(x,700,3800)*i*.8+bp(x,260,1700)*o; y=y[:int(int(len(y)/SR/T)*T*SR)]; lp(691,y,.07)
b=rd('bridge1')[int(.3*SR):int(5.6*SR)]; lp(692,loop(even(b,.6),1.4),.12)
for k,n in ((611,'wind1'),(613,'cave1'),(615,'machine0'),(618,'tunnel1')):
    x=rd(n)[int(.4*SR):-int(.5*SR)]; lp(k,loop(even(x) if n!='cave1' else 2.5*np.tanh(x/x.std()/2.5),2.5),.055 if n!='cave1' else .025)
