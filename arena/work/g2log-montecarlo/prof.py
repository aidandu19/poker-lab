import sys, cProfile, pstats
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "150", "99"]
cProfile.run(open("arena/work/g2log-montecarlo/diag.py").read().split("inn = a1.inner")[0], "/tmp/g2lmc.prof")
p = pstats.Stats("/tmp/g2lmc.prof"); p.sort_stats("tottime").print_stats(14)
