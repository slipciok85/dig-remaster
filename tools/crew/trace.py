"trace.py bin name step : where he is, frame by frame"
import sys; sys.path.insert(0,'/home/claude/work/crew')
import crew,numpy as np
for name,F in crew.scenes(sys.argv[1],{sys.argv[2]}):
    for i in range(0,len(F),int(sys.argv[3])):
        t,B=F[i]; print('%6.0f'%t,' || '.join('%s%s take %d kind %d #%d%s at %.2f %.2f feet %.1f,%.1f %.1f,%.1f lift %.1f %.1f'%('LBM456'[b['person']],'*' if b['acts'] else ' ',b['take'],b['kind'],b['number'],'m' if b['mirrored'] else '',b['x'],b['y'],(b['left']+b['foot'][0])/crew.CELLS,(b['top']+b['foot'][1])/crew.CELLS,(b['left']+b['foot'][2])/crew.CELLS,(b['top']+b['foot'][3])/crew.CELLS,b['lift'][0]/crew.CELLS,b['lift'][1]/crew.CELLS) for b in B))
