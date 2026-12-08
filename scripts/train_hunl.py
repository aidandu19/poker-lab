"""Build the deal library and train the heads-up CFR policy.

    python scripts/train_hunl.py --minutes 25 --deals 1000000
Writes data/hunl_policy.npz plus checkpoints in data/cache/ for the
learning-curve chart.
"""
import argparse
import json
import time

import numpy as np

from pokerlab.solver import mccfr

ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=25)
ap.add_argument("--deals", type=int, default=1_000_000)
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()

cache = mccfr.DATA / "cache"
cache.mkdir(parents=True, exist_ok=True)
t = time.time()
lib = mccfr.make_library(a.deals, seed=2026)
print(f"library of {a.deals:,} deals in {time.time() - t:.0f}s", flush=True)
np.savez_compressed(cache / "library_edges.npz", edges=lib.edges)

from pokerlab.solver.tree import MAXA, build  # noqa: E402

tree = build(mccfr.BUCKETS)
regret = np.zeros((tree.n_info, MAXA))
ssum = np.zeros((tree.n_info, MAXA))
args = (tree.kind, tree.player, tree.street, tree.nact, tree.child, tree.t0, tree.t1,
        tree.folder, tree.info_base, regret, ssum)
checkpoints = [10**5, 10**6, 10**7, 3 * 10**7, 10**8]
it, start, hist = 1, time.time(), []
end = start + a.minutes * 60
batch = 5000
while time.time() < end:
    mccfr.run_batch(a.threads, batch, it, 99 + it, lib.buckets, lib.signs, *args)
    it += a.threads * batch
    while checkpoints and it >= checkpoints[0]:
        c = checkpoints.pop(0)
        mccfr.save(cache / f"policy_{c}.npz", tree, mccfr.average_policy(tree, ssum), lib, it, [])
        print(f"checkpoint {c:,} at {time.time() - start:.0f}s", flush=True)
    hist.append((it, time.time() - start))
pol = mccfr.average_policy(tree, ssum)
mccfr.save(mccfr.DATA / "hunl_policy.npz", tree, pol, lib, it, hist)
visited = float((ssum.sum(1) > 0).mean())
json.dump({"iterations": it, "seconds": time.time() - start, "infosets": tree.n_info,
           "visited_share": visited, "deals": a.deals},
          open(mccfr.DATA / "hunl_training.json", "w"), indent=1)
print(f"done: {it:,} iterations, {visited:.1%} of infosets visited", flush=True)
