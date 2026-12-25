"""Turn pre.json / post.json / buckets.json into literals inside the bot file."""
import json, sys
W = '/home/claude/poker-lab/arena/work/g2fresh-solver/'
out_path = sys.argv[1] if len(sys.argv) > 1 else W + 'bot.py'
pre = json.load(open(W + 'pre.json'))
post = json.load(open(W + (sys.argv[2] if len(sys.argv) > 2 else 'post.json')))
bk = json.load(open(W + 'buckets.json'))


def frac_acts(nd):
    com, tot, p = nd['com'], nd['tot'], nd['p']
    pac = sum(tot) + (com[1 - p] - com[p])
    acts = []
    for a in nd['acts']:
        if a[0] == 'r':
            acts.append((a + ',', round((int(a[1:]) - com[1 - p]) / pac, 4)))
        else:
            acts.append((a, 0))
    return acts


def enc(probs):
    # one char per probability: chr(48 + round(40 * p)); rows of fixed width
    return ''.join(''.join(chr(48 + int(round(40 * x))) for x in row) for row in probs)


PRE = {h: (nd['p'], frac_acts(nd), enc(nd['probs'])) for h, nd in pre.items()}
PRE_BY = {'avg': PRE}
if len(sys.argv) > 5:
    PRE_BY = {}
    for spec in sys.argv[5].split('+'):
        mname, fn = spec.split('=')
        pj = json.load(open(W + fn))
        PRE_BY[mname] = {h: (nd['p'], frac_acts(nd), enc(nd['probs'])) for h, nd in pj.items()}
def post_acts(nd):
    return [tuple(a) for a in nd['acts']]


POST = {k: {h: (nd['p'], post_acts(nd), enc(nd['probs'])) for h, nd in tab.items()} for k, tab in post.items()}
LINES = {}
for spec in (sys.argv[4] if len(sys.argv) > 4 else 'avg=lines_avg_0.5.json').split('+'):
    mname, fn = spec.split('=')
    lines = json.load(open(W + fn))
    LINES[mname] = {k: {h: (nd['p'], [tuple(a) for a in nd['acts']], enc(nd['probs'])) for h, nd in tab.items()}
                    for k, tab in lines.items()}
multi = json.load(open(W + 'multi.json'))
MULTI = {k: {h: (nd['p'], [tuple(a) for a in nd['acts']], enc(nd['probs'])) for h, nd in tab.items()}
         for k, tab in multi.items()}
Q = {int(k): [round(x, 4) for x in v['q']] for k, v in bk.items()}

tpl = open(W + (sys.argv[3] if len(sys.argv) > 3 else 'bot_template.py')).read()
src = tpl.replace('PRE_TABLE = None', 'PRE_TABLE = ' + repr(PRE_BY)) \
         .replace('POST_TABLE = None', 'POST_TABLE = ' + repr(POST)) \
         .replace('MULTI_TABLE = None', 'MULTI_TABLE = ' + repr(MULTI)) \
         .replace('LINES_TABLE = None', 'LINES_TABLE = ' + repr(LINES)) \
         .replace('QUANTILES = None', 'QUANTILES = ' + repr(Q))
open(out_path, 'w').write(src)
print(out_path, len(src), 'bytes')
