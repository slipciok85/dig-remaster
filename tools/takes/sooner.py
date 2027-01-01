"""Maggie stands still for more than a second before she turns from behind to the front: python3 sooner.py -> out/maggie_turn.npz, the drawings of waiting are left out, what refers to them is told"""
import sys,os; sys.path[:0]=['/home/claude/work/drawn','/home/claude/work/pup']
import numpy as np,mid
f='/home/claude/work/drawn/out/maggie_turn.npz'; z=dict(np.load(f)); D,J,deg=z['bf_D'],z['bf_J'],z['bf_deg']; CUT,NEW=66,5
if len(D)>100:
    q=np.maximum(D[0][...,3],D[CUT][...,3])>8; ys,xs=np.nonzero(q); s=slice(max(0,ys.min()-30),ys.max()+31),slice(max(0,xs.min()-30),xs.max()+31); us=[k/NEW for k in range(1,NEW)]; M=[]
    for r in mid.between([(D[0][s],D[CUT][s],u) for u in us],2,1): o=np.zeros_like(D[0]); o[s]=r; M.append(o)
    z['bf_D']=np.concatenate([D[:1],np.stack(M),D[CUT:]]); z['bf_J']=np.concatenate([J[:1],np.stack([J[0]*(1-u)+J[CUT]*u for u in us]),J[CUT:]]).astype(J.dtype); z['bf_deg']=np.concatenate([deg[:1],[deg[0]*(1-u)+deg[CUT]*u for u in us],deg[CUT:]]).astype(deg.dtype)
    for k in list(z):
        if k.startswith('bf_') and k.endswith('_at'): was=float(z[k]); z[k]=np.float32(max(0,was-CUT+NEW)); print(k,was,'->',float(z[k]))
    np.savez_compressed(f+'.new.npz',**z); os.replace(f+'.new.npz',f); print(len(D),'->',len(z['bf_D']),np.round(z['bf_deg'][:12],1))
