import sys
opp = sys.argv[1]
sys.argv = [sys.argv[0], "arena/work/g2log-montecarlo/v4.py", opp, sys.argv[2], "558"]
src = open("arena/work/g2log-montecarlo/diag.py").read().split("inn = a1.inner")[0]
exec(src)
for inn in (a1.inner, a2.inner):
    print(" k0 %.3f k1 %.3f  R %s P %s" % (inn.kpre(0), inn.kpre(1), [round(x) for x in inn.realR], [round(x) for x in inn.realP]))
