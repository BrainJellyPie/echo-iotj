"""What the devices and the grid get: replay the fleet decisions of saved runs device by device.
For every block-running device that followed the forecast: promised cost = mean published load over its run, realised cost = mean actual load over its run,
best cost = the cheapest run in its own window given the actual load. All relative to the mean load of the day."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, collect
from worlds import *
HERE = os.path.dirname(os.path.abspath(__file__))


def blocks(x, ln):                                         # mean of x[W, 24] over runs of length ln[M] from each start, inf where the run does not fit
    W = len(x); P = np.concatenate([np.zeros((W, 1)), x.cumsum(1)], 1); A = np.full((W, 25, 24), 1e3)
    for l in range(1, 25): A[:, l, :25 - l] = (P[:, l:] - P[:, :25 - l]) / l
    return A[:, ln]


def replay(tag, method, W, days=range(0, 180, 3)):
    z = np.load(f'{HERE}/out/{tag}/{method}.npz'); F, Y, T = z['F'].astype(float), z['Y'].astype(float), z['trust'].astype(float); R = []
    for d in days:
        tr = W.state0 if d == 0 else T[:, d - 1]; dd = T0 + d
        for k, fl in W.fleets.items():
            for we in (False, True):
                m = np.where((W.fid == k) & (W.we[:, dd] == we))[0]
                if len(m) == 0: continue
                f = np.clip(F[m, d], .05, None); q = fl.draw(dd, we); _, st = fl.respond(f, tr[m], dd, we, detail=True); go = q['u'][None] < fl.foll[None] * tr[m][:, None]; sel = np.isin(fl.kind, (0, 2, 3)) & (q['pw'] > 0)
                f, y = f / f.mean(1, keepdims=True), Y[m, d] / Y[m, d].mean(1, keepdims=True); Af, Ay = blocks(f, q['ln'][sel]), blocks(y, q['ln'][sel]); s = st[:, sel][..., None]; mask = q['mask'][sel][None]
                pr, re = np.take_along_axis(Af, s, 2)[..., 0], np.take_along_axis(Ay, s, 2)[..., 0]; be = (Ay + mask).min(2); hb = np.take_along_axis(Ay, np.broadcast_to(q['hab'][sel][None, :, None], s.shape), 2)[..., 0]; w = (q['pw'] * q['ln'])[sel][None] * go[:, sel]
                for i, g in enumerate(m): R.append((g, d, *[np.average(a[i], weights=w[i]) for a in (pr, re, be, hb)]))
    a = np.array(R); return np.stack([a[a[:, 0] == g, 2:].mean(0) for g in range(W.W)])   # [W, (promised, realised, best, habit)]


def main(tag='main0', wset=None):
    W = Worlds([(r, k, 0) for r in REGIONS for k in (.1, .2, .3, .4)]); W.history(); out = {}
    for n in sorted(os.listdir(f'{HERE}/out/{tag}')):
        n = n[:-4]
        if n not in ['ECHO', 'wrap Chronos-2'] + collect.ALTERNATIVES: continue
        a = replay(tag, n, W); out[n] = a.tolist(); print(f'{n:26s} promised {a[:, 0].mean():.3f} realised {a[:, 1].mean():.3f} best {a[:, 2].mean():.3f} habit {a[:, 3].mean():.3f}', flush=True)
    json.dump(dict(spec=[list(map(str, s)) for s in W.spec], data=out), open(f'{HERE}/out/outcomes_{tag}.json', 'w'))


if __name__ == '__main__': main(*sys.argv[1:])
