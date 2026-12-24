import sys
src = open("bot_src.py").read()
tabs = open("preflop_table.py").read() + open("postflop_table.py").read() + open("cdf_table.py").read() + "".join(open("ms_table_%s.py" % t).read() for t in ("0_6", "1_5", "3_5", "9"))
open(sys.argv[1], "w").write(src.replace("#@@TABLES@@", tabs))
