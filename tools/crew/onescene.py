import sys; sys.path[:0]=['/home/claude/work/crew']
import crew,os
# onescene.py name costume [scene from to]: plays it, and tells which drawings are shown
n=sys.argv[1]; crew.script([int(c) for c in sys.argv[2].split(',')],'/tmp/%s.txt'%n); crew.run('/tmp/%s.txt'%n,'/tmp/%s.bin'%n,2.)
