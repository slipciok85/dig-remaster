"""room.py out.png room x0 x1 y0 y1 [zoom]: a part of the board of 1995 with a grid of ten pixels"""
import sys,struct,numpy as np,cv2
b=open('/home/claude/work/depth/rooms.bin','rb').read(); o=0; want=int(sys.argv[2]); x0,x1,y0,y1=[int(v) for v in sys.argv[3:7]]; Z=int(sys.argv[7]) if len(sys.argv)>7 else 6; k=0
while o+40<=len(b):
    h=struct.unpack_from('<10i',b,o); o+=40; pal=np.frombuffer(b,np.uint8,768,o).reshape(256,3); o+=768; w=h[5]; p=np.frombuffer(b,np.uint8,200*w,o).reshape(200,w); o+=2*200*w+h[7]*44
    if h[1]==want:
        k+=1
        if k==1:
            print(h,p.shape); g=pal[p[y0:y1,x0:x1]][...,::-1]; g=cv2.resize(g,None,fx=Z,fy=Z,interpolation=cv2.INTER_NEAREST).copy()
            for u in range(-(-x0//10)*10,x1,10): cv2.line(g,((u-x0)*Z,0),((u-x0)*Z,g.shape[0]),(120,120,120) if u%50 else (230,230,230),1); cv2.putText(g,str(u),((u-x0)*Z+1,g.shape[0]-3),0,.36,(255,255,255),1)
            for u in range(-(-y0//10)*10,y1,10): cv2.line(g,(0,(u-y0)*Z),(g.shape[1],(u-y0)*Z),(120,120,120) if u%50 else (230,230,230),1); cv2.putText(g,str(u),(1,(u-y0)*Z-1),0,.36,(255,255,255),1)
            cv2.imwrite(sys.argv[1],g)
