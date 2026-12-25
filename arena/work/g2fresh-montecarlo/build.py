import sys
src,dst=sys.argv[1],sys.argv[2]
s=open(src).read().replace('@@EQHEX@@',open('/home/claude/poker-lab/arena/work/g2fresh-montecarlo/eqhex.txt').read().strip())
open(dst,'w').write(s)
