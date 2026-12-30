"""Additional closed loops: early updates after a sudden change, a second public forecast, other quiet forecasters, repeated initializations.
python extra.py JOB [JOB ...]   results go to out/x_*"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import *
import run as RN
from robust import R6, cubic
import copy


def merge(old, new, mask):
    """take the new parameters only in the worlds of the mask"""
    a, b = old.state_dict(), new.state_dict()
    for k in a:
        if a[k].dim() and a[k].shape[0] == len(mask): a[k][mask] = b[k][mask]
    old.load_state_dict(a); return old


class Early:
    """adds updates between the monthly ones: when the mean miss of the last three days exceeds `c` times that of the four weeks before, the days since then get extra weight"""
    def __init__(s, m, c=1.6, gap=4, mix=.7, steps=250): s.m, s.c, s.gap, s.mix, s.steps = m, c, gap, mix, steps; s.start = None

    def fit(s, st, D, ds): return s.m.fit(st, D, ds)

    def predict(s, st, D, d): return s.m.predict(st, D, d)

    def early(s, st, D, d, a):
        W = D.Y.shape[0]
        if s.start is None: s.start = np.full(W, -1); s.last = np.full(W, -99); s.n = 0
        if d - a < 10: return st
        E = D.E.numpy(); lo = max(a, d - 31); base = E[:, lo:d - 3].mean(1); now = E[:, d - 3:d].mean(1); hit = (now > s.c * base) & (s.start < 0); s.start[hit] = d - 3
        act = (s.start >= 0) & (d - s.last >= s.gap); done = (s.start >= 0) & (d - s.start >= 28); s.start[done] = -1
        for w0 in sorted(set(s.start[act])):
            mask = act & (s.start == w0); s.last[mask] = d; s.n += int(mask.sum()); new = s.m.focus(copy.deepcopy(st), D, np.arange(w0, d), d, s.mix, s.steps); st = merge(st, new, torch.as_tensor(mask))
        return st


def focus_echo(s, st, D, rec, d, mix, steps):
    """training days: a share `mix` from the days since the change, the rest from all earlier days of operation and logs"""
    ds = np.arange(14, d); k = max(1, round(mix * len(ds) / len(rec) / (1 - mix))); ds = np.concatenate([ds, np.repeat(rec, k)]); L = lambda n, i: hub(n(D.z(i), D.F[:, i]), D.Y[:, i])
    return fit(st, L, ds, steps, s.lr, groups=[dict(params=st.g.parameters(), lr=5e-4), dict(params=st.r.parameters(), lr=getattr(s, 'lr_focus', 1e-2))], seed=int(d), wd=s.wd)


EchoMethod.focus = focus_echo


def loop2(world, method, a=T0, b=T1, refit=REFIT, keep=False):
    w = world; w.trust = w.state0.copy(); D = Data(w.Y0.copy(), w.F0.copy(), w.cal); D.rival_from = getattr(w, 'rival_from', None); st = None; tr = np.zeros((w.W, b - a)); t = time.time(); lo = getattr(w, 'first', 14)
    for d in range(a, b):
        if d == a or (refit and (d - a) % refit == 0): st = method.fit(st, D, np.arange(lo, d))
        elif hasattr(method, 'early'): st = method.early(st, D, d, a)
        f = np.clip(method.predict(st, D, d), .05, None); D.put(d, f=f); w.Yref = D.Y.numpy(); w.Fref = D.F.numpy(); y = w.step(d, np.asarray(f, float)); D.put(d, y=y); tr[:, d - a] = w.trust
        if hasattr(method, 'observe'): method.observe(st, D, d)
    return dict(F=D.F[:, a:b].numpy().copy(), Y=D.Y[:, a:b].numpy().copy(), trust=tr, sec=time.time() - t, state=st)


def go(tag, spec, names, prep=None, mk=None, methods=M):
    os.makedirs(f'{HERE}/out/{tag}', exist_ok=True); W = None
    for n in names:
        p = f'{HERE}/out/{tag}/{n}.npz'
        if os.path.exists(p): continue
        if W is None: W = (mk or Worlds)(spec); W.history() if prep is None else prep(W)
        W.reset(); m0 = methods[n](); o = loop2(W, m0)
        np.savez_compressed(p, F=o['F'].astype('float32'), Y=o['Y'].astype('float32'), trust=o['trust'].astype('float32'), sec=o['sec'], spec=np.array([f'{a}|{b}|{c}' for a, b, c in W.spec]))
        e = 100 * np.abs(o['F'] - o['Y']).mean(2) / o['Y'].mean(2); q = [e[:, i:j].mean() for i, j in ((0, 90), (90, 120), (120, 150), (150, 180))]; print(f"{tag:14s} {n:30s} {e.mean():6.3f} | " + ' '.join(f'{x:6.2f}' for x in q) + f" | early {getattr(m0, 'n', 0)} {o['sec']:.0f}s", flush=True)


def swap(seed): 
    def prep(W): W.history(); W.swap = (T0 + 90, Fleet(seed, users=ev_sessions(), mirror=True))
    return prep


DEV = [(r, .3, 100) for r in ('PT-1', 'PT-2', 'PT-3')]
for c in (1.4, 1.7, 2.):
    for mx in (.5, .7, .9): M[f'early {c} {mx}'] = (lambda c=c, mx=mx: Early(ours(), c=c, mix=mx))


def dev_early(): go('x_dev_swap', DEV, ['ECHO', 'early 1.4 0.7', 'early 1.7 0.5', 'early 1.7 0.7', 'early 1.7 0.9'], prep=swap(151))


if __name__ == '__main__':
    for a in sys.argv[1:]: globals()[a]()
