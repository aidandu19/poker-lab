python - "$1" "$2" <<'PY'
import sys
src=open(sys.argv[1]).read(); h=open('/home/claude/poker-lab/arena/work/g1-freeform/eq_table.txt').read()
open(sys.argv[2],'w').write(src.replace('@@EQHEX@@',h))
PY
