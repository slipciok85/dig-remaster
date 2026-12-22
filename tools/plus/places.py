import pickle,cv2,numpy as np,sys
sys.path.insert(0,'/home/claude/work/plus'); from parse import parse
O=pickle.load(open('/home/claude/work/depth/final.pkl','rb'))
P=[(e['name'],e['room'],e['x'],e['y']) for e in parse() if e['kind']=='R']+[('purple',21,int(sys.argv[1]),int(sys.argv[2])),('blue',68,int(sys.argv[3]),int(sys.argv[4])),('jaw',33,int(sys.argv[5]),int(sys.argv[6]))]
R=[];row=[]
for n,k,x,y in P:
    o=O[k]; im=o['img'][...,::-1].copy(); c=cv2.findContours(o['floor'].astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]; cv2.drawContours(im,c,-1,(0,255,0),1); cv2.circle(im,(x,y),6,(255,255,0),1); cv2.circle(im,(x,y),1,(255,255,255),-1)
    a=max(0,min(x-160,o['w']-320)); im=np.ascontiguousarray(im[:,a:a+320]); im=np.pad(im,((0,0),(0,320-im.shape[1]),(0,0))); cv2.putText(im,'%s r%d'%(n,k),(4,14),0,.5,(255,255,255),1); row.append(im)
    if len(row)==5: R.append(np.hstack(row)); row=[]
while row and len(row)<5: row.append(np.zeros((200,320,3),np.uint8))
if row: R.append(np.hstack(row))
cv2.imwrite('/tmp/places.png',np.vstack(R))
