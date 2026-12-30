"""Physically modeled devices, iterative coordination with messages, small shares with recorded curvature. python extra8.py JOB"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extra6 import *


class PhysWorlds(Worlds):
    """an independent device population with internal states that continue from day to day
    vehicles: continuous charging power, partial first hour, cost of battery wear that grows with the square of the power
    water heaters: tank temperature with losses and random draws, planned by dynamic programming within a comfort band
    batteries: state of charge kept overnight, planned by dynamic programming with wear costs
    washing machines and dishwashers: contiguous programs with a preferred start, a price of waiting
    night-tariff devices: always start at a fixed hour of the night"""
    N = dict(ev=500, tank=400, batt=200, wet=250, night=150); SHARE = dict(ev=.40, tank=.25, batt=.10, wet=.12, night=.13)

    def __init__(s, spec, **k):
        r = np.random.default_rng(4242); s.us = ev_sessions(); s.pop = {}; N = s.N
        super().__init__(spec, fleets={x[2]: None for x in spec}, **k)
        s.uid = r.integers(len(s.us), size=N['ev']); s.wear = r.uniform(.02, .12, N['ev'])
        s.tk = dict(loss=r.uniform(.01, .03, N['tank']), gain=r.uniform(.25, .5, N['tank']), draw=r.uniform(.5, 1.1, N['tank']), morn=r.integers(17, 21, N['tank']), eve=r.integers(6, 11, N['tank']), pay=r.uniform(.005, .04, N['tank']))
        s.bt = dict(cap=r.integers(2, 5, N['batt']), wear=r.uniform(.02, .08, N['batt'])); s.wt = dict(lo=np.where(r.random(N['wet']) < .5, 5, 8), pref=r.integers(6, 10, N['wet']), wait=r.uniform(.002, .015, N['wet']), ln=r.integers(1, 4, N['wet']))
        s.nt = dict(h=r.choice([11, 12, 13], N['night']), ln=r.integers(2, 5, N['night'])); s.fol = {k_: r.beta(5, 2, n) for k_, n in N.items()}; s.sc = {k_: 1. for k_ in N}; s.S = None
        flat = np.ones((s.W, 24)); e = {k_: [] for k_ in N}; s.raw = True; s.init()
        for d in range(40):
            L = s.kinds(d + 70000, flat, np.full(s.W, .9))
            for k_ in N: e[k_].append(np.maximum(L[k_], 0).sum(1).mean() if k_ != 'batt' else 1.)
        for k_ in N: s.sc[k_] = s.SHARE[k_] * 24 / np.mean(e[k_])
        s.sc['batt'] = s.SHARE['batt'] * 24 / (s.bt['cap'].sum()); s.raw = False; s.init(); s.S0 = None

    def init(s): s.S = dict(tank=np.full((s.W, s.N['tank']), .7), batt=np.zeros((s.W, s.N['batt'])))

    def reset(s, trust=.9):
        super().reset(trust)
        if not hasattr(s, 'sc') or s.S is None: return
        if getattr(s, 'S0', None) is not None: s.S = {k_: v.copy() for k_, v in s.S0.items()}
        else: s.init()

    def history(s, **k): o = super().history(**k); s.S0 = {k_: v.copy() for k_, v in s.S.items()}; return o

    def kinds(s, d, f, trust):
        """load of each kind, [W, 24], for the published curve f relative to its daily mean"""
        r = np.random.default_rng([4243, d]); W = len(f); p = f / f.mean(1, keepdims=True); h = np.arange(24); out = {}; go = {k_: r.random(n)[None] < s.fol[k_][None] * trust[:, None] for k_, n in s.N.items()}; we = s.we[:, d % T1]
        # vehicles: minimize sum(p P) + wear/2 sum(P^2) / Pmax for a given energy
        n = s.N['ev']; pick, on, part = r.random(n), r.random(n), r.random(n); av, en, pm = np.zeros((n, 24)), np.zeros(n), np.zeros(n)
        for i in range(n):
            u = s.us[s.uid[i]]; j = int(pick[i] * len(u['lo'])); av[i, u['lo'][j]:u['hi'][j]] = 1; av[i, u['lo'][j]] = 1 - .9 * part[i]; pm[i] = 1.15 * u['en'][j] / u['n'][j]; en[i] = (on[i] < u['p']) * min(u['en'][j], pm[i] * av[i].sum())
        lo, hi = np.zeros((W, n)), np.full((W, n), 3.); a = s.wear / np.maximum(pm, 1e-6)
        for _ in range(26): mu = (lo + hi) / 2; P = np.clip((mu[..., None] - p[:, None]) / a[None, :, None], 0, pm[None, :, None] * av[None]); big = P.sum(2) > en[None]; hi = np.where(big, mu, hi); lo = np.where(big, lo, mu)
        cum = np.minimum(np.cumsum(pm[:, None] * av, 1), en[:, None]); now = np.diff(np.concatenate([np.zeros((n, 1)), cum], 1), axis=1); out['ev'] = np.where(go['ev'][..., None], P, now[None]).sum(1) * s.sc['ev']
        # tanks: temperature x in [0, 1], x' = x (1 - loss) + gain a - draw, a in {0, 1/2, 1}
        t = s.tk; n = s.N['tank']; use = np.zeros((n, 24)); use[np.arange(n), t['morn']] = .45 * t['draw'] * r.uniform(.5, 1.5, n); use[np.arange(n), t['eve']] += .55 * t['draw'] * r.uniform(.5, 1.5, n); use = np.minimum(use, .85); G = 15; g = np.linspace(0, 1, G); A = np.array([0., .5, 1.]); V = np.zeros((W, n, G)) - 1.05 * g[None, None] / t['gain'][None, :, None]; Q = []; ii = np.arange(W)[:, None, None, None], np.arange(n)[None, :, None, None]
        nxt0 = g[None, :, None] * (1 - t['loss'][:, None, None]) + t['gain'][:, None, None] * A[None, None]
        for q in reversed(range(24)):
            x = nxt0 - use[:, q][:, None, None]; bad = np.maximum(.1 - x, 0) * 60 + np.maximum(x - 1, 0) * 60; x = np.clip(x, 0, 1) * (G - 1); i0 = np.minimum(x.astype(int), G - 2); w1 = x - i0
            C = p[:, None, None, None, q] * A + t['pay'][None, :, None, None] * A ** 2 + bad[None] + V[ii[0], ii[1], i0[None]] * (1 - w1)[None] + V[ii[0], ii[1], i0[None] + 1] * w1[None]; V = C.min(3); Q.append(C)
        Q = Q[::-1]; x = s.S['tank'].copy(); Lt = np.zeros((W, 24)); I, Jn = np.arange(W)[:, None], np.arange(n)[None]
        for q in range(24):
            y = x * (G - 1); i0 = np.minimum(y.astype(int), G - 2); w1 = (y - i0)[..., None]; c = Q[q][I, Jn, i0] * (1 - w1) + Q[q][I, Jn, i0 + 1] * w1; a_ = A[c.argmin(2)]; a_ = np.where(go['tank'], a_, np.where(x < .75, 1., 0.)); Lt[:, q] = (a_).sum(1); x = np.clip(x * (1 - t['loss']) + t['gain'] * a_ - use[:, q], 0, 1)
        s.S['tank'] = x; out['tank'] = Lt * s.sc['tank']
        # batteries: whole hours of charging and discharging, 90% returned, wear cost for each hour of discharge, energy left at noon is valued at the mean price
        b = s.bt; n = s.N['batt']; C_ = 5; V = -np.broadcast_to(.85 * np.arange(C_)[None, None], (W, n, C_)).copy(); V[:, np.arange(C_)[None] > b['cap'][:, None]] = 1e3; Q = []
        for q in reversed(range(24)):
            stay = V; ch = np.concatenate([V[..., 1:], np.full((W, n, 1), 1e3)], 2) + p[:, None, None, q]; dis = np.concatenate([np.full((W, n, 1), 1e3), V[..., :-1]], 2) - .9 * p[:, None, None, q] + b['wear'][None, :, None]; Z = np.stack([stay, ch, dis], -1); V = Z.min(-1); Q.append(Z)
        Q = Q[::-1]; x = s.S['batt'].astype(int); Lb = np.zeros((W, 24))
        for q in range(24): a_ = Q[q][I, np.arange(n)[None], x].argmin(2); a_ = np.where(go['batt'], a_, 0); x = x + (a_ == 1) - (a_ == 2); Lb[:, q] = (a_ == 1).sum(1) - .9 * (a_ == 2).sum(1)
        s.S['batt'] = x.astype(float); out['batt'] = Lb * s.sc['batt']
        # appliances with a contiguous program, a preferred start and a price of waiting
        t = s.wt; n = s.N['wet']; act = r.random(n) < .6; P_ = np.concatenate([np.zeros((W, 1)), p.cumsum(1)], 1); Lw = np.zeros((W, 24)); st = np.zeros((W, n), int)
        for l in (1, 2, 3):
            m = np.where(t['ln'] == l)[0]; c = (P_[:, l:] - P_[:, :-l]) / l; c = c[:, None] + t['wait'][m][None, :, None] * np.maximum(np.arange(25 - l)[None, None] - t['pref'][m][None, :, None], 0) + np.where((np.arange(25 - l)[None] < t['lo'][m][:, None]) | (np.arange(25 - l)[None] + l > 20), 1e3, 0)[None]; st[:, m] = np.where(go['wet'][:, m], c.argmin(2), t['pref'][m][None])
            for j in range(l): np.add.at(Lw, (np.repeat(np.arange(W)[:, None], len(m), 1), st[:, m] + j), act[m][None].astype(float))
        out['wet'] = Lw * s.sc['wet']; t = s.nt; Ln = ((h[None] >= t['h'][:, None]) & (h[None] < (t['h'] + t['ln'])[:, None])).sum(0).astype(float); out['night'] = np.repeat(Ln[None], W, 0) * s.sc['night']; return out

    def load(s, d, f, trust): return sum(s.kinds(d, np.clip(f, .05, None), trust).values()) * s.kap[:, None]


class Rec:
    """records the largest eigenvalue of the Hessian at the published forecast in the last 30 days"""
    def __init__(s, m, file): s.m, s.file, s.v = m, file, []
    def fit(s, st, D, ds): return s.m.fit(st, D, ds)

    @torch.no_grad()
    def predict(s, st, D, d):
        f = s.m.predict(st, D, d)
        if d >= T1 - 30:
            z = D.z([d]); s.v.append(torch.linalg.eigvalsh(st.r.curvature(t_(f)[:, None], z['c'], z['e'], z['m'])).max(-1).values[:, 0].numpy())
            if d == T1 - 1: os.makedirs(os.path.dirname(s.file), exist_ok=True); np.save(s.file, np.stack(s.v, 1))
        return f


def phys_test():
    W = PhysWorlds([(r, .3, 0) for r in REGIONS]); t = time.time(); W.history(); print('history', round(time.time() - t), 's'); f = W.B[:, 430]; L = W.kinds(430, np.ones((W.W, 24)), np.full(W.W, .9)); print({k: np.round(v[0], 2).tolist() for k, v in L.items()}); L = W.kinds(430, W.B[:, 430], np.full(W.W, .9)); print({k: np.round(v[3], 2).tolist() for k, v in L.items()}); print('mean device load', (W.Y0[:, 100:420] - W.B[:, 100:420]).mean((1, 2)))


PN = ['ECHO', 'Linear plug-in', 'Neural plug-in', 'Inverse optimisation', 'LightGBM', 'Chronos-2', 'wrap Chronos-2', 'Damped Chronos-2 0.3']
def phys(): M['ECHO'] = lambda: Rec(ours(), f'{HERE}/out/x_phys/ECHO_eig.npy'); go('x_phys', [(r, .3, 0) for r in REGIONS], PN, mk=PhysWorlds)


def small():
    SP = [(r, k, 0) for r in REGIONS for k in (.02, .05)]; M['ECHO'] = lambda: Rec(ours(), f'{HERE}/out/x_small/ECHO_eig.npy'); go('x_small', SP, ['ECHO', 'Chronos-2', 'wrap Chronos-2'])
def eig_noise():
    for q in (4., 12.): M['ECHO'] = lambda q=q: Rec(ours(), f'{HERE}/out/x_eig{int(q)}/ECHO_eig.npy'); go(f'x_eig{int(q)}', [(r, .3, 2000 + int(q)) for r in REGIONS], ['ECHO'], mk=lambda sp, q=q: Worlds(sp, fleets={2000 + int(q): Fleet(0, users=ev_sessions(), noise_scale=q)}))
for a in (.15, .2): M[f'Damped Chronos-2 {a}'] = (lambda a=a: DampedChronos(a))
def damp_fine(): go('dev', SETS['dev'], ['Damped Chronos-2 0.2', 'Damped Chronos-2 0.15'])
def damp_half(): go('main0', SETS['main0'], ['Damped Chronos-2 0.5', 'Damped Chronos-2 0.2'])


def protocol(rounds=(1, 2, 3, 5, 10, 20), step=6):
    """repeated exchange: the operator broadcasts the planned total load of the day, a random part of the participating devices replies with its best plan; the baseline load is known exactly"""
    W = Worlds([(r, k, 0) for r in REGIONS for k in (.1, .2, .3, .4)]); W.history(); T = np.load(f'{HERE}/out/main0/ECHO.npz')['trust'].astype(float); fl = W.fleets[0]; k = fl.kind; days = np.arange(2, 180, step); RH = (.05, .1, .2, .3, .5, 1.); out = np.zeros((len(RH), len(rounds), W.W, len(days), 24)); h = np.arange(24); rng = np.random.default_rng(0); npart = np.zeros((W.W, len(days)))
    for j, d in enumerate(days):
        dd = T0 + d
        for w in range(W.W):
            q = fl.draw(dd, bool(W.we[w, dd])); go_ = (q['u'] < fl.foll * T[w, d - 1]) & (q['pw'] > 0); ln, pw = q['ln'], q['pw'] * W.kap[w]; base = W.B[w, dd]; npart[w, j] = go_.sum(); H0 = (h[None] >= q['hab'][:, None]) & (h[None] < (q['hab'] + ln)[:, None]); X0 = H0 * pw[:, None]; bt = np.where(k == 4)[0]; X0[bt] -= .9 * pw[bt][:, None] * ((h[None] >= fl.hab_out[bt][:, None]) & (h[None] < (fl.hab_out[bt] + ln[bt])[:, None]))
            def plan(y):
                P = np.concatenate([[0], y.cumsum()]); A = np.full((25, 24), 1e3)
                for l in range(1, 25): A[l, :25 - l] = (P[l:] - P[:25 - l]) / l
                c = A[ln] + q['mask']; a = c.argmin(1); X = ((h[None] >= a[:, None]) & (h[None] < (a + ln)[:, None])) * pw[:, None]; m = np.where(k == 1)[0]; rk = (y[None] + q['hmask'][m]).argsort(1).argsort(1); X[m] = (rk < ln[m][:, None]) * pw[m][:, None]
                b = (-A[ln[bt]] + q['mask'][bt]).argmin(1); gain = A[ln[bt], b] - A[ln[bt], a[bt]]; ok = gain > fl.tau[bt] * y.mean(); X[bt] = np.where(ok[:, None], X[bt] - .9 * pw[bt][:, None] * ((h[None] >= b[:, None]) & (h[None] < (b + ln[bt])[:, None])), 0); return X
            for ir, rho in enumerate(RH):
                X = X0.copy(); y = base + X.sum(0); u = 0
                for n in range(1, max(rounds) + 1):
                    ch = go_ & (rng.random(len(go_)) < rho); X = np.where(ch[:, None], plan(y), X); y = base + X.sum(0)
                    if n in rounds: out[ir, rounds.index(n), w, j] = y
    np.savez_compressed(f'{HERE}/out/protocol.npz', Y=out.astype('float32'), rho=np.array(RH), rounds=np.array(rounds), days=days, kap=W.kap, participants=npart); print('done', npart.mean())


if __name__ == '__main__':
    for a in sys.argv[1:]: t = time.time(); globals()[a](); print(a, 'finished', round(time.time() - t), 's', flush=True)
