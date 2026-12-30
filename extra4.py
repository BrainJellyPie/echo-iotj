"""Early updates on the evaluation regions, central coordination as a reference, cyclic condition of the household response. python extra4.py JOB [JOB ...]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extra3 import *
import json


def weighted(ds, rec, mix): return np.concatenate([ds, np.repeat(rec, max(1, round(mix * len(ds) / len(rec) / (1 - mix))))])
LinearPlugin.focus = lambda s, st, D, rec, d, mix, steps: s.fit(None, D, weighted(np.arange(14, d), rec, mix))
NeuralPlugin.focus = lambda s, st, D, rec, d, mix, steps: fit(st, lambda n, i: hub(n(*D.x(i), D.F[:, i]), D.Y[:, i]), weighted(np.arange(14, d), rec, mix), steps, 5e-4, seed=int(d), clip=0)


class EarlyT(Early):
    """the same rule for a state that is a tensor with one row per world"""
    def early(s, st, D, d, a):
        if isinstance(st, torch.Tensor):
            class Box:
                def __init__(b, t): b.t = t
                def state_dict(b): return {'t': b.t}
                def load_state_dict(b, q): b.t = q['t']
            old = s.m.focus; s.m.focus = lambda st_, *q: Box(old(None, *q)); 
            try: r = super().early(Box(st), D, d, a)
            finally: s.m.focus = old
            return r.t
        return super().early(st, D, d, a)


BEST = dict(c=1.7, mix=.5)
M['ECHO early'] = lambda: Early(ours(), **BEST)
M['ECHO Chronos-2 early'] = lambda: Early(EchoFoundation('amazon/chronos-2', base=N, mix=.5, steps=1200), **BEST)
M['Linear plug-in early'] = lambda: EarlyT(LinearPlugin(), **BEST); M['Neural plug-in early'] = lambda: Early(NeuralPlugin(steps=400), **BEST); M['Inverse optimisation early'] = lambda: Early(EchoMethod(base=N, crowd=HourlyResponse, solver='iterate'), **BEST)
SW = [(r, .3, f) for r in REGIONS for f in (0, 1)]
def early(): go('rob_mirror', SW, ['ECHO early', 'Linear plug-in early', 'Neural plug-in early', 'Inverse optimisation early'], prep=swap(50))
def early_c2(): go('rob_mirror', SW, ['ECHO Chronos-2 early'], prep=swap(50))
def early_main(): go('main0', SETS['main0'], ['ECHO early'])


def coordinate(step=6, sweeps=4):
    """for every closed loop of the first device population: the load that a coordinator would reach with the same participating devices, if it knew the load of everyone else and could place every device by itself (repeated best replies to the total load, which minimize the sum of squared loads)"""
    W = Worlds([(r, k, 0) for r in REGIONS for k in (.1, .2, .3, .4)]); W.history(); z = np.load(f'{HERE}/out/main0/ECHO.npz'); T = z['trust'].astype(float); fl = W.fleets[0]; k = fl.kind; days = np.arange(2, 180, step); C, B0 = np.zeros((W.W, len(days), 24)), np.zeros((W.W, len(days), 24)); rng = np.random.default_rng(0)
    H0 = np.triu(np.ones((25, 25)))
    for j, d in enumerate(days):
        dd = T0 + d
        for w in range(W.W):
            we = bool(W.we[w, dd]); q = fl.draw(dd, we); go_ = q['u'] < fl.foll * T[w, d - 1]; kap = W.kap[w]; base = W.B[w, dd]; f0 = np.ones((1, 24)); hab = fl.respond(f0, np.array([0.]), dd, we)[0] * kap; B0[w, j] = base + hab
            ln, pw = q['ln'], q['pw'] * kap; X = np.zeros((fl.M, 24)); h = np.arange(24)
            for i in range(fl.M):
                if k[i] == 1: X[i] = pw[i] * ((h >= q['hab'][i]) & (h < q['hab'][i] + ln[i]))
                else: X[i, q['hab'][i]:q['hab'][i] + ln[i]] = pw[i]
                if k[i] == 4: X[i, fl.hab_out[i]:fl.hab_out[i] + ln[i]] -= .9 * pw[i]
            y = base + X.sum(0); idx = np.where(go_ & (pw > 0))[0]
            for s_ in range(sweeps):
                for i in rng.permutation(idx):
                    y -= X[i]; l = ln[i]
                    if k[i] == 1: c = np.where(q['hmask'][i] < 1, y, 1e9); x = np.zeros(24); x[np.argsort(c)[:l]] = pw[i]
                    else:
                        cs = np.concatenate([[0], np.cumsum(y)]); m = (cs[l:] - cs[:-l]) / l; ok = q['mask'][i][:len(m)] < 1; a = int(np.argmin(np.where(ok, m, 1e9))); x = np.zeros(24); x[a:a + l] = pw[i]
                        if k[i] == 4:
                            b = int(np.argmax(np.where(ok, m, -1e9)))
                            if m[b] - m[a] > fl.tau[i] * y.mean(): x[b:b + l] -= .9 * pw[i]
                            else: x[:] = 0
                    X[i] = x; y += x
            C[w, j] = y
        print(d, flush=True)
    np.savez_compressed(f'{HERE}/out/coordinate.npz', days=days, central=C, habit=B0, kap=W.kap, spec=np.array([f'{a}|{b}|{c}' for a, b, c in W.spec]), base=np.stack([W.B[:, T0 + d] for d in days], 1))


def cycles(n=200000):
    """share of cycles of event days for which the response satisfies the condition of a convex potential, with the price itself and with its logarithm"""
    import realresponse as RR
    rng = np.random.default_rng(0); out = {}
    for name, d, (Q, qn) in (('london', RR.london(), RR.quiet_london()), ('iflex', RR.iflex(), RR.quiet_iflex())):
        if d['sig'] is not None: U = sorted(set(d['sig'])); w = d['w']; Y = np.stack([np.average(d['Y'][d['sig'] == u], axis=0, weights=w[d['sig'] == u]) for u in U]); X = np.stack([d['X'][d['sig'] == u][0] for u in U]); cnt = [int((d['sig'] == u).sum()) for u in U]
        else: X, Y, cnt = d['X'], d['Y'], [1] * len(d['X'])
        Pl = [np.stack([np.average(Q[(k := rng.integers(len(Q), size=c))], axis=0, weights=qn[k]) for c in cnt]) for _ in range(40)]
        for sg, V in (('price', X), ('log price', np.log1p(X))):
            G, Gp = Y @ V.T, [P @ V.T for P in Pl]                       # G[i, j] = <response of day i, signal of day j>
            for m in (2, 3, 4, 5):
                I = np.stack([rng.permutation(len(X))[:m] for _ in range(n if m > 2 else 60000)]); J = np.roll(I, -1, 1); val = lambda A: (A[I, I] - A[I, J]).sum(1); same = (np.abs(V[I] - V[J]).sum(-1) == 0).any(1)
                v = val(G)[~same]; bs = []
                for r in range(300): c = np.bincount(rng.integers(len(X), size=len(X)), minlength=len(X)); ww = c[I[~same]].prod(1); bs.append((ww * (v < 0)).sum() / max(ww.sum(), 1))
                pl = [float((val(A)[~same] < 0).mean()) for A in Gp]; out[f'{name}|{sg}|{m}'] = dict(share=float((v < 0).mean()), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), random=float(np.mean(pl)), random_hi=float(np.quantile(pl, .975)), n=int(len(v))); print(name, sg, m, {a: round(b, 4) for a, b in out[f'{name}|{sg}|{m}'].items()}, flush=True)
    json.dump(out, open(HERE + '/out/cycles.json', 'w'), indent=1)


if __name__ == '__main__':
    for a in sys.argv[1:]: globals()[a]()
