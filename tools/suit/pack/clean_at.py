# paths.at with the clean lines of clean61.py where there are any
import os,numpy as np
import paths
_old=paths.at
def at(k,i):
    p='/dev/shm/t/clean/%d_%d.npy'%(k,i); return np.load(p).astype(np.float32) if os.path.exists(p) else _old(k,i)
