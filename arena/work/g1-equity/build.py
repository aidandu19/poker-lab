import sys
hdr = open('/home/claude/poker-lab/arena/work/g1-equity/bot_v1.py').read().split('EQT = ')[0]
eqt = open('/home/claude/poker-lab/arena/work/g1-equity/eqt.py').read()
body = open('/home/claude/poker-lab/arena/work/g1-equity/bot_body.py').read()
open(sys.argv[1], 'w').write(hdr + eqt + '\n' + body)
