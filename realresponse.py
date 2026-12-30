"""Does the crowd layer describe how real households answer a published day-ahead signal?
iFlex (Norway, winter 2020/21, 14 hourly price signals) and Low Carbon London (2013, day-ahead three-level prices).
Every model sees the signal of a held-out day (or a held-out signal shape) and predicts the hourly load change against the control group."""
import os, sys, json, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
from models import *
C = os.path.join(os.environ.get('ECHO_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')), '')


def iflex():
    E = pd.read_parquet(C + 'iflex_effect.parquet'); pr = pd.read_csv(C + 'raw/iflex_price.csv').pivot(index='Hour', columns='Price_signal', values='Experiment_price_NOK_kWh')
    X = np.stack([pr[s].values for s in E.s]); Y = E[[f'e{h}' for h in range(1, 25)]].values
    B = E[[f'b{h}' for h in range(1, 25)]].values
    return dict(X=X, Y=Y, B=B, w=E.n.values.astype(float), sig=E.s.values, prof=E.s.str.split('_').str[0].values, ref=np.full(24, 1.), day=E.d.values)


def london():
    z = np.load(C + 'uk_trial.npz'); yt, ys, p = z['yt'], z['ys'], z['price']; t = pd.date_range('2013-01-01', periods=365); we = t.dayofweek.values >= 5; ev = (p != 11.76).any(1); X, Y, day, B = [], [], [], []
    for d in np.where(ev)[0]:
        near = np.where(~ev & (we == we[d]) & (np.abs(np.arange(365) - d) <= 45))[0]
        if len(near) < 5: near = np.where(~ev & (np.abs(np.arange(365) - d) <= 45))[0]
        e = ys[d] * yt[near].sum(0) / ys[near].sum(0); X.append(p[d]); Y.append((yt[d] - e) / e.mean()); day.append(d); B.append(e / e.mean())
    day = np.array(day); return dict(X=np.stack(X), Y=np.stack(Y), B=np.stack(B), w=np.ones(len(X)), sig=None, prof=None, ref=np.full(24, 11.76), day=day)


class Diff(nn.Module):
    """load change against a flat reference signal"""
    def __init__(s, W, r): super().__init__(); s.r = r

    def forward(s, z, z0, c, eh, m): return s.r(z, c, eh, m) - s.r(z0, c, eh, m)


class Homes(Crowd):
    """crowd layer for whole households: a home can only move or drop what it uses, so the windows start from the load shape of quiet days"""
    def __init__(s, W, shape, K=8, prior=True):
        super().__init__(W, K=K, supply=0, gate=False, idle=True)
        with torch.no_grad(): s.e += 1.5; s.b[:] = torch.linspace(-1.5, 1.5, K); s.w *= .3
        s.register_buffer('w0', torch.cat([t_(np.log(shape / shape.mean())), torch.zeros(1)]) if prior else torch.zeros(25)); s.w1 = s.w; del s._parameters['w']; s.w1 = nn.Parameter(s.w1.detach()); s.w1.data[..., -1] = 0.

    @property
    def w(s): return s.w1 + s.w0


def torch_fit(make, Z, Y, w, z0, folds, steps=1200, lr=1e-2, wd=1e-2, seeds=3):
    """one model per (fold, seed); returns the seed-averaged prediction for every held-out row"""
    N = len(Z); K = len(folds); W = K * seeds; torch.manual_seed(0); net = Diff(W, make(W)); op = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd); sch = torch.optim.lr_scheduler.CosineAnnealingLR(op, steps); g = torch.Generator().manual_seed(0)
    Zt, Yt, wt = t_(Z), t_(Y), t_(w / w.mean()); tr = [np.setdiff1d(np.arange(N), f) for f in folds]; c0 = torch.zeros(W, 1, 9); e0 = torch.zeros(W, 1, 14); m0 = torch.ones(W, 1, 1); z0 = t_(z0)
    for _ in range(steps):
        i = torch.stack([torch.as_tensor(tr[k % K])[torch.randint(len(tr[k % K]), (32,), generator=g)] for k in range(W)]); z = Zt[i]; B = z.shape[1]
        p = net(z, z0.expand(W, B, 24), c0.expand(W, B, 9), e0.expand(W, B, 14), m0.expand(W, B, 1)); l = (wt[i][..., None] * (p - Yt[i]) ** 2).mean((1, 2)).sum() * 100
        op.zero_grad(); l.backward(); op.step(); sch.step()
    out = np.zeros_like(Y)
    with torch.no_grad():
        for k, f in enumerate(folds):
            z = Zt[f][None].expand(W, -1, 24); B = len(f); p = net(z, z0.expand(W, B, 24), c0.expand(W, B, 9), e0.expand(W, B, 14), m0.expand(W, B, 1)); out[f] = p[[k + K * j for j in range(seeds)]].mean(0).numpy()
    return out, net


def ridge(A, B, w, lam): s = np.sqrt(w)[:, None]; A, B = A * s, B * s; return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B)


def simple(name, Z, Y, w, z0, tr, te):
    D, T = Z[tr] - z0, Z[te] - z0; H = np.arange(24)
    if name == 'No response': return np.zeros((len(te), 24))
    if name == 'Mean of past events': return np.repeat(np.average(Y[tr], axis=0, weights=w[tr])[None], len(te), 0)
    if name == 'One elasticity': a = (w[tr, None] * D * Y[tr]).sum() / (w[tr, None] * D * D).sum(); return a * T
    if name == 'Hourly elasticity': a = (w[tr, None] * D * Y[tr]).sum(0) / ((w[tr, None] * D * D).sum(0) + 5 * w[tr].mean()); return a * T
    if name == 'Cross-price ridge':
        best = None; sp = np.array_split(np.random.default_rng(0).permutation(len(tr)), 4)
        for lam in (3, 10, 30, 100, 300, 1000):
            e = 0
            for q in sp: r = np.setdiff1d(np.arange(len(tr)), q); b = ridge(D[r], Y[tr][r], w[tr][r], lam * w.mean()); e += (w[tr][q, None] * (D[q] @ b - Y[tr][q]) ** 2).sum()
            if best is None or e < best[0]: best = (e, lam)
        return T @ ridge(D, Y[tr], w[tr], best[1] * w.mean())
    if name == 'Nearest signal': d = ((D[None] - T[:, None]) ** 2).sum(2); k = np.exp(-d / (np.quantile(d, .1) + 1e-6)) * w[tr][None]; k /= k.sum(1, keepdims=True); return k @ Y[tr]
    if name == 'LightGBM':
        import lightgbm as lgb
        def ft(Q): n = len(Q); return np.stack([Q, np.roll(Q, 1, 1), np.roll(Q, -1, 1), np.roll(Q, 3, 1), np.roll(Q, -3, 1), np.repeat(Q.mean(1, keepdims=True), 24, 1), Q - Q.mean(1, keepdims=True), np.repeat(Q.max(1, keepdims=True), 24, 1), np.repeat(Q.min(1, keepdims=True), 24, 1), np.broadcast_to(H, (n, 24))], -1).reshape(-1, 10)
        m = lgb.train(dict(objective='l2', num_leaves=8, learning_rate=.03, num_threads=1, verbose=-1, min_data_in_leaf=60, lambda_l2=5.), lgb.Dataset(ft(D), Y[tr].ravel(), weight=np.repeat(w[tr], 24)), 200); return m.predict(ft(T), num_threads=1).reshape(-1, 24)


def score(Y, P, w, groups=None):
    """weighted error over days, and agreement of the average curves (one curve per signal or per event type)"""
    ww = w[:, None] / w.sum() / 24; r = dict(mae=100 * (ww * np.abs(Y - P)).sum(), skill=100 * (1 - (ww * (Y - P) ** 2).sum() / (ww * Y ** 2).sum()))
    a, b = Y.ravel(), P.ravel(); q = np.repeat(w, 24); ca, cb = a - np.average(a, weights=q), b - np.average(b, weights=q); r['corr'] = float((q * ca * cb).sum() / np.sqrt((q * ca ** 2).sum() * (q * cb ** 2).sum() + 1e-12))
    if groups is not None:
        U = sorted(set(groups)); y = np.stack([np.average(Y[groups == u], axis=0, weights=w[groups == u]) for u in U]); p = np.stack([np.average(P[groups == u], axis=0, weights=w[groups == u]) for u in U]); r['curve_corr'] = float(np.corrcoef(y.ravel(), p.ravel())[0, 1]) if p.std() > 0 else 0.; r['curve_mae'] = 100 * np.abs(y - p).mean()
    return r


WD = float(os.environ.get('WD', .01))
SIMPLE = ['No response', 'Mean of past events', 'One elasticity', 'Hourly elasticity', 'Cross-price ridge', 'Nearest signal', 'LightGBM']


def main():
    out, store = {}, {}
    for name, d in (('iflex', iflex()), ('london', london())):
        Z = np.log1p(d['X']); z0 = np.log1p(d['ref']); Z, z0 = Z / z0.mean(), z0 / z0.mean(); N = len(Z)
        schemes = {}
        if name == 'iflex': schemes['new signal'] = [np.where(d['sig'] == s)[0] for s in sorted(set(d['sig']))]; schemes['new shape'] = [np.where(d['prof'] == s)[0] for s in sorted(set(d['prof']))]
        else: schemes['new days'] = np.array_split(np.arange(N), 6)
        for sc, folds in schemes.items():
            g = d['sig']; R = {}
            for m in SIMPLE:
                P = np.zeros_like(d['Y'])
                for f in folds: P[f] = simple(m, Z, d['Y'], d['w'], z0, np.setdiff1d(np.arange(N), f), f)
                R[m] = P
            K = dict(supply=0, gate=False, idle=True)
            R['MLP response'], _ = torch_fit(lambda W: MLPResponse(W, 32), Z, d['Y'], d['w'], z0, folds, wd=.1)
            R['Inverse optimisation'], _ = torch_fit(lambda W: HourlyResponse(W), Z, d['Y'], d['w'], z0, folds)
            sh = np.average(d['B'], axis=0, weights=d['w'])
            R['Crowd layer'], _ = torch_fit(lambda W: Homes(W, sh), Z, d['Y'], d['w'], z0, folds, wd=WD)
            for m, P in R.items(): r = score(d['Y'], P, d['w'], g); out[f'{name}|{sc}|{m}'] = r; store[f'{name}|{sc}|{m}'] = P; print(f'{name:7s} {sc:11s} {m:22s}', {k: round(v, 3) for k, v in r.items()}, flush=True)
        for k in ('X', 'Y', 'B', 'w', 'day'): store[f'{name}|{k}'] = d[k]
        if d['sig'] is not None: store[f'{name}|sig'] = d['sig'].astype('U8')
    json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + '/out/realresponse.json', 'w'), indent=1); np.savez_compressed(os.path.dirname(os.path.abspath(__file__)) + '/out/realresponse.npz', **store)


def quiet_iflex():
    """the same estimator on weekdays without a signal: what is left is measurement noise"""
    g = pd.read_parquet(C + 'iflex_group.parquet'); g['Date'] = g.Date.astype(str); days = pd.read_csv(C + 'raw/iflex_days.csv'); days = days[days.Participation_Phase == 'Phase_2']; g['w'] = g.y * g.n
    cg = ['Control', 'Ber_Control', 'Bo_Control', 'Os_Control', 'Trom_Control', 'Trond_Control']; c = g[g.Group_Phase2.isin(cg)].groupby(['Region', 'Date', 'Hour'])[['w', 'n']].sum(); c = (c.w / c.n).unstack('Hour'); R, N = [], []
    for (G, Rg), q in g[~g.Group_Phase2.isin(cg)].groupby(['Group_Phase2', 'Region']):
        y = q.pivot(index='Date', columns='Hour', values='y'); ex = set(days[days.Group == G].Date.astype(str)); after = set((pd.to_datetime(sorted(ex)) + pd.Timedelta('1D')).strftime('%Y-%m-%d')); t = pd.to_datetime(y.index); wk = (t.dayofweek < 5) & ~((t >= '2020-12-21') & (t <= '2021-01-04'))
        base = [d for d, k in zip(y.index, wk) if k and d not in ex and d not in after]; cc = c.loc[Rg]
        for d in base:
            near = [b for b in base if b != d and abs((pd.Timestamp(b) - pd.Timestamp(d)).days) <= 21]
            if len(near) < 4: continue
            e = cc.loc[d] * (y.loc[near].sum() / cc.loc[near].sum()); R.append(((y.loc[d] - e) / e.mean()).values); N.append(q.n.median())
    R = np.array(R); ok = ~np.isnan(R).any(1); return R[ok], np.array(N)[ok]


def quiet_london():
    z = np.load(C + 'uk_trial.npz'); yt, ys, p = z['yt'], z['ys'], z['price']; ev = (p != 11.76).any(1); we = pd.date_range('2013-01-01', periods=365).dayofweek.values >= 5; R = []
    for k in np.where(~ev)[0]:
        near = np.where(~ev & (we == we[k]) & (np.abs(np.arange(365) - k) <= 45) & (np.arange(365) != k))[0]; e = ys[k] * yt[near].sum(0) / ys[near].sum(0); R.append((yt[k] - e) / e.mean())
    return np.stack(R), np.ones(len(R))


def monotone():
    """share of pairs of event days for which <change of response, change of signal> is negative, against days without a signal"""
    rng = np.random.default_rng(0); res, keep = {}, {}
    for name, d, (Q, qn) in (('london', london(), quiet_london()), ('iflex', iflex(), quiet_iflex())):
        X, Y, w = np.log1p(d['X']), d['Y'], d['w']; ceil = 100 * (1 - np.average((Q ** 2).mean(1), weights=qn) / np.average((Y ** 2).mean(1), weights=w))
        if d['sig'] is not None: U = sorted(set(d['sig'])); Y1 = np.stack([np.average(Y[d['sig'] == u], axis=0, weights=w[d['sig'] == u]) for u in U]); X1 = np.stack([X[d['sig'] == u][0] for u in U]); cnt = [int((d['sig'] == u).sum()) for u in U]
        else: X1, Y1, cnt = X, Y, [1] * len(X)
        i, j = np.triu_indices(len(X1), 1); dx = X1[i] - X1[j]; ok = np.abs(dx).sum(1) > 0; i, j, dx = i[ok], j[ok], dx[ok]; n2 = (dx ** 2).sum(1); sl = ((Y1[i] - Y1[j]) * dx).sum(1) / n2; pl = []
        for r in range(200):
            Z = np.stack([np.average(Q[(k := rng.integers(len(Q), size=c))], axis=0, weights=qn[k]) for c in cnt]); pl.append(((Z[i] - Z[j]) * dx).sum(1) / n2)
        pl = np.stack(pl); far = n2 >= np.median(n2)
        # cluster bootstrap over days (or signals) for the share of negative pairs
        bs = []
        for r in range(500): c = np.bincount(rng.integers(len(X1), size=len(X1)), minlength=len(X1)); ww = c[i] * c[j]; bs.append((ww * (sl < 0)).sum() / max(ww.sum(), 1))
        res[name] = dict(pairs=len(sl), negative=float((sl < 0).mean()), ci=[float(a) for a in np.quantile(bs, (.025, .975))], negative_far=float((sl[far] < 0).mean()), placebo=float((pl < 0).mean()), placebo_ci=[float(a) for a in np.quantile((pl < 0).mean(1), (.025, .975))], ceiling=float(ceil), days=len(X)); keep[name + '_slope'] = sl; keep[name + '_placebo'] = pl[:20].ravel(); keep[name + '_dist'] = np.sqrt(n2); print(name, res[name], flush=True)
    json.dump(res, open(os.path.dirname(os.path.abspath(__file__)) + '/out/monotone.json', 'w'), indent=1); np.savez_compressed(os.path.dirname(os.path.abspath(__file__)) + '/out/monotone.npz', **keep)


if __name__ == '__main__': main(); monotone()
