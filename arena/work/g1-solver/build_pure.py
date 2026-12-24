import sys
src = open("bot_src_pure.py").read()
import importlib.util
sp = importlib.util.spec_from_file_location("pft", "preflop_table.py"); pm = importlib.util.module_from_spec(sp); sp.loader.exec_module(pm)
E = "abcdefghijklmnopqrstu"
pf = "PF = {\n" + "".join(" %r: (%r, %r),\n" % (k, l, "".join("".join(E[int(round(x / 5))] for x in row) for row in rows)) for k, (l, rows) in pm.PF.items()) + "}\n"
tabs = pf + open("postflop_table.py").read() + open("cdf_table.py").read() + "".join(open("ms_table_%s.py" % t).read() for t in ("limp_9_5", "srp_3", "srp_5_5", "lrp_3_2", "3bp_0_6", "3bp_1_4"))
open(sys.argv[1], "w").write(src.replace("#@@TABLES@@", tabs))
