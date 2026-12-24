import pickle, sys
OWN, JOINT = float(sys.argv[1]), float(sys.argv[2])
E = "abcdefghijklmnopqrstu"
TAGS = ("limp_9_5", "srp_3", "srp_5_5", "lrp_3_2", "3bp_0_6", "3bp_1_4")
tot = 0; size = 0
for t in TAGS:
    d = pickle.load(open("dump_%s.pkl" % t, "rb"))
    lines = []
    for k, (labels, s, ro, ri, pl) in d.items():
        own = ro if pl == 0 else ri
        if own < OWN or ro * ri < JOINT:
            continue
        key = k.replace("b0.33", "t").replace("b0.66", "h").replace("b1", "p")
        labs = "".join(l[0] if l[0] != "b" else {"b0.33": "t", "b0.66": "h", "b1": "p"}[l] for l in labels)
        rows = "".join("".join(E[int(round(x * 20))] for x in row) for row in s)
        lines.append(" %r: (%r, %r),\n" % (key, labs, rows))
    txt = "MS_%s = {\n" % t + "".join(lines) + "}\n"
    open("ms_table_%s.py" % t, "w").write(txt)
    tot += len(lines); size += len(txt)
print("nodes", tot, "bytes", size)
