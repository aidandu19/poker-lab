import sys
out = sys.argv[1]
body = open(sys.argv[2] if len(sys.argv) > 2 else "body.py").read()
core = open("evalcore.py").read().replace("import numpy as np\n", "")
hexs = open("eqtable.txt").read()
hdr = '''"""g1-montecarlo: range-weighted Monte Carlo equity + EV action choice."""
import numpy as np
from pokerlab.engine import Action
from pokerlab.cards import hand_class
from pokerlab.lab.api import preflop_percentile, pot_size_raise_to

EQHEX = "%s"
''' % hexs
open(out, "w").write(hdr + core + body)
