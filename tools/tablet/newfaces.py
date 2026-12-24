# puts Brink and Maggie, drawn after the characters, into the sheets of the tablet's faces (upper row)
import cv2,numpy as np
def tone(a):                                          # the screen is no lamp: a little darker and calmer
    a=a.astype(np.float32); g=a.mean(2,keepdims=True); return np.clip((g+(a-g)*.90)*.87,0,255).astype(np.uint8)
def wide(n):                                          # the rounded mouth came out tall and narrow
    for x,y in((319,300),(958,300)):
        w,h=60,29; p=n[y-h:y+h,x-w:x+w].copy(); yy,xx=np.mgrid[0:2*h,0:2*w].astype(np.float32); r=np.clip(1.25-np.hypot((xx-w)/w,(yy-h)/h),0,.6)/.6
        n[y-h:y+h,x-w:x+w]=cv2.remap(p,w+(xx-w)*(1-.18*r),h+(yy-h)*(1+.38*r),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    return n
base=cv2.imread('new_base.png'); S=520                # a crop as wide as the other two people of the crew are seen
X={0:(319-S//2,14),1:(962-S//2,22)}
for f in('faces','half','open','blink','oo','ee'):
    n=cv2.imread('new_'+('base' if f=='faces' else f)+'.png'); n=wide(n) if f=='oo' else n; s=cv2.imread('old/'+f+'.png')
    for p,(x,y) in X.items():
        s[4:508,p*512+4:p*512+508]=tone(cv2.resize(n[y:y+S,x:x+S],(504,504),interpolation=cv2.INTER_AREA))
        if f!='faces':
            d=np.abs(n[y:y+S,x:x+S].astype(int)-base[y:y+S,x:x+S]).max(2); print(f,p,'changed',(d>40).mean().round(4))
    cv2.imwrite(f+'.png',s)
