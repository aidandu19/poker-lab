import json, sys, itertools
sol = json.load(open(sys.argv[1]))
def rle(row):
    out = []
    for ch, g in itertools.groupby(row):
        n = len(list(g)); out.append(ch + (str(n) if n > 1 else ''))
    return ''.join(out)
T = {}
for k, v in sol['res'].items():
    T[k] = {'pre': v['pre'], 'pf': {pt: ';'.join(key + '=' + rle(row) for key, row in sorted(tb.items())) for pt, tb in v['pf'].items() if tb}}
src = open('bot_src.py').read()
lit = "EDGES = " + repr([[round(x, 4) for x in e] for e in sol['edges']]) + "\nT = " + repr(T) + "\n"
lit += '''

def _unrle(s):
    out = []
    i = 0
    while i < len(s):
        ch = s[i]
        i += 1
        j = i
        while j < len(s) and s[j].isdigit():
            j += 1
        out.append(ch * (int(s[i:j]) if j > i else 1))
        i = j
    return "".join(out)


for _a in T.values():
    for _pt in list(_a["pf"]):
        _d = {}
        for _e in _a["pf"][_pt].split(";"):
            _k, _r = _e.split("=")
            _d[_k] = _unrle(_r)
        _a["pf"][_pt] = _d
'''
src = src.replace("#@@TABLES@@", lit)
open(sys.argv[2], 'w').write(src)
print(len(src.encode()), 'bytes')
