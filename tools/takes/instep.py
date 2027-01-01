"""Running away from us they had the wrong foot in front, compared with the other views: python3 instep.py -> out/*_behind.npz, the cycle begins where the left foot comes down. Once only."""
import numpy as np,os
OFF={'low':13,'brink':15,'maggie':12}
if __name__=='__main__':
  for p,o in OFF.items():
      f='/home/claude/work/drawn/out/%s_behind.npz'%p; z=dict(np.load(f))
      if 'run_off' in z: print(p,'is in step already'); continue
      z['run_D']=np.roll(z['run_D'],-o,0); z['run_J']=np.roll(z['run_J'],-o,0); z['run_off']=np.int32(o)
      np.savez_compressed(f+'.new.npz',**z); os.replace(f+'.new.npz',f); print(p,'begins with what was drawing',o)
