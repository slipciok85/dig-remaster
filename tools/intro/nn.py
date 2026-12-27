import socket,struct,numpy as np,cv2,time
def up(bgr,fine=1):
    "four times as fine, by the networks of the game"
    a=bgr[...,::-1]; h,w=a.shape[:2]; s=socket.socket(socket.AF_UNIX); s.connect('/tmp/nn.sock'); s.sendall(struct.pack('<3i',fine,w,h)+np.dstack([a,np.full((h,w),255,np.uint8)]).astype(np.uint8).tobytes())
    n=w*h*64; b=bytearray()
    while len(b)<n: b+=s.recv(min(1<<20,n-len(b)))
    s.close(); return np.frombuffer(bytes(b),np.uint8).reshape(h*4,w*4,4)[...,2::-1].copy()
