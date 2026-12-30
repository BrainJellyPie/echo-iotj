"""Additional analyses for the supplement. python extra14.py JOB [JOB ...]
homes_curvature   largest eigenvalue of the fitted household response              -> out/homes_lambda.json
symmetry          linear household response with and without a symmetric matrix     -> out/symmetry.json
sequential        devices that reply one after another (after extra4.py coordinate) -> out/sequential.json
change_informed   learned response after historical forecasts that anticipate a part of the load -> out/change_informed.npy
bolt42            Chronos-Bolt with 42 days of loads                                -> out/main0
past_only         groups and normalization from the time before the operation only (needs data/raw)"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extra12 import *
import extra12


def homes_curvature():
    import realresponse as RR; res = {}
    for name, d in (('london', RR.london()), ('iflex', RR.iflex())):
        Z, r0 = np.log1p(d['X']), np.log1p(d['ref']); k = r0.mean(); Z, z0 = Z / k, r0 / k; sh = np.average(d['B'], axis=0, weights=d['w']); v = []; rng = np.random.default_rng(0)
        for b in range(12):                                # the first fit uses all days, the others resampled days
            i = rng.integers(len(Z), size=len(Z)) if b else np.arange(len(Z)); _, net = RR.torch_fit(lambda W: RR.Homes(W, sh), Z[i], d['Y'][i], d['w'][i], z0, [np.array([0])], seeds=3, steps=800)
            with torch.no_grad(): H = net.r.curvature(torch.tensor(z0, dtype=torch.float32)[None, None].expand(3, 1, 24), torch.zeros(3, 1, 9), torch.zeros(3, 1, 14), torch.ones(3, 1, 1)).mean(0)[0]; p = d['ref'][0]; v.append(float(torch.linalg.eigvalsh(H).max()) * p / (1 + p) / k)     # price proportional to the load
        res[name] = dict(lam=v[0], lo=float(np.quantile(v[1:], .05)), hi=float(np.quantile(v[1:], .95))); print(name, res[name], flush=True)
    json.dump(res, open(HERE + '/out/homes_lambda.json', 'w'))


def symmetry():
    def free(A, B, lam): return np.linalg.solve(A.T @ A + lam * np.eye(24), A.T @ B)
    def symmetric(A, B, lam): w, V = np.linalg.eigh(A.T @ A + lam * np.eye(24)); C = A.T @ B; Q = V.T @ (C + C.T) @ V; return V @ (Q / (w[:, None] + w[None])) @ V.T
    def nested(Z, Y, w, z0, folds, fit_, lams=(3, 10, 30, 100, 300, 1000)):
        P = np.zeros_like(Y); s = np.sqrt(w / w.mean())[:, None]
        for te in folds:                                   # the penalty is selected within the fit
            tr = np.setdiff1d(np.arange(len(Z)), te); D, T = (Z[tr] - z0) * s[tr], Y[tr] * s[tr]; sp = np.array_split(np.random.default_rng(0).permutation(len(tr)), 4); best = None
            for lam in lams:
                e = 0
                for q in sp: r = np.setdiff1d(np.arange(len(tr)), q); e += ((D[q] @ fit_(D[r], T[r], lam) - T[q]) ** 2).sum()
                if best is None or e < best[0]: best = (e, lam)
            P[te] = (Z[te] - z0) @ fit_(D, T, best[1])
        return float(100 * (1 - (w[:, None] * (Y - P) ** 2).sum() / (w[:, None] * Y ** 2).sum()))
    import realresponse as RR; res = {}
    for n, d in (('london', RR.london()), ('iflex', RR.iflex())):
        Z, z0 = np.log1p(d['X']), np.log1p(d['ref']); Z, z0 = Z / z0.mean(), z0 / z0.mean(); folds = np.array_split(np.arange(len(Z)), 6) if d['sig'] is None else [np.where(d['sig'] == s)[0] for s in sorted(set(d['sig']))]
        res[n] = dict(symmetric=round(nested(Z, d['Y'], d['w'], z0, folds, symmetric), 1), unrestricted=round(nested(Z, d['Y'], d['w'], z0, folds, free), 1)); print(n, res[n], flush=True)
    json.dump(res, open(HERE + '/out/symmetry.json', 'w'))


def sequential(FR=(.1, .25, .5, .75, 1., 2.)):
    """each device replies to the announced total load, which contains its present plan, and the total load is announced again after each reply"""
    W = Worlds([(r, k, 0) for r in REGIONS for k in (.1, .2, .3, .4)]); T = np.load(f'{HERE}/out/main0/ECHO.npz')['trust'].astype(float); fl = W.fleets[0]; k = fl.kind; c = np.load(f'{HERE}/out/coordinate.npz'); days = c['days']; rng = np.random.default_rng(1); h = np.arange(24); var = lambda Y: Y.var(-1); out = np.zeros((len(FR), W.W, len(days)))
    for j in range(0, len(days), 3):
        d = days[j]; dd = T0 + d
        for w in range(W.W):
            q = fl.draw(dd, bool(W.we[w, dd])); ln, pw = q['ln'], q['pw'] * W.kap[w]; bt = k == 4; X = ((h[None] >= q['hab'][:, None]) & (h[None] < (q['hab'] + ln)[:, None])) * pw[:, None]; X[bt] -= .9 * pw[bt][:, None] * ((h[None] >= fl.hab_out[bt][:, None]) & (h[None] < (fl.hab_out[bt] + ln[bt])[:, None]))
            y = W.B[w, dd] + X.sum(0); idx = np.where((q['u'] < fl.foll * T[w, d - 1]) & (q['pw'] > 0))[0]; n = 0; marks = [int(round(f * len(idx))) for f in FR]
            for _ in range(2):
                for i in rng.permutation(idx):
                    l = ln[i]; x = np.zeros(24)
                    if k[i] == 1: x[np.argsort(y + q['hmask'][i])[:l]] = pw[i]
                    else:
                        s = np.concatenate([[0], np.cumsum(y)]); m = (s[l:] - s[:-l]) / l; ok = q['mask'][i][:len(m)] < 1; a = int(np.argmin(np.where(ok, m, 1e9))); x[a:a + l] = pw[i]
                        if k[i] == 4:
                            b = int(np.argmax(np.where(ok, m, -1e9)))
                            if m[b] - m[a] > fl.tau[i] * y.mean(): x[b:b + l] -= .9 * pw[i]
                            else: x[:] = 0
                    y = y - X[i] + x; X[i] = x; n += 1
                    if n in marks: out[marks.index(n), w, j] = var(y)
    u = np.arange(len(days)) % 3 == 0; vh, vc = var(c['habit'])[:, u], var(c['central'])[:, u]; res = {}
    for q in (.1, .2, .3, .4): s = np.isclose(W.kap, q); res[str(q)] = {str(f): round(float(100 * (vh[s].mean() - out[a][s][:, u].mean()) / (vh[s].mean() - vc[s].mean())), 1) for a, f in enumerate(FR)}; print('share', q, 'flattening by replies per device', res[str(q)], flush=True)
    json.dump(res, open(HERE + '/out/sequential.json', 'w'))


def change_informed():
    file = f'{HERE}/out/change_informed.npy'
    def mk(spec): CUR['w'] = Worlds(spec); return CUR['w']
    M['ECHO change'] = lambda: Change(ours(), file); go('x_change_informed', [(r, .3, 0) for r in REGIONS], ['ECHO change'], prep=informed, mk=mk)


def bolt42(): M['Chronos-Bolt 42'] = lambda: Chronos(ctx=1008); go('main0', SETS['main0'], ['Chronos-Bolt 42'])


def past_only():
    """mean change of the group loads during the operation if groups and means are determined from the time before the operation only"""
    import prepare_data as PD, io, zipfile, pandas as pd; from sklearn.cluster import KMeans; B = load_base(); H = lambda a, b: int((pd.Timestamp(a) - pd.Timestamp(b)) // pd.Timedelta('1h'))
    def rep(n, new): old = B[n][0]; new = new / new[:T0].mean(); e = np.abs(new - old)[T0:].mean(1) / old[T0:].mean(1); print(f'{n}: {100 * e.mean():.2f}%', flush=True)
    d = pd.read_csv(io.BytesIO(zipfile.ZipFile(PD.R + 'eld.zip').read('LD2011_2014.txt')), sep=';', decimal=',', index_col=0, parse_dates=True); E = d[d.index >= '2012-01-01'].values.astype('float32'); E = E[:len(E) // 4 * 4].reshape(-1, 4, E.shape[1]).mean(1); E = E[:len(E) // 24 * 24]; E = E[:, (E > 0).mean(0) > .995]; idx = pd.date_range('2012-01-01', periods=len(E), freq='h')
    s0 = H('2013-05-09 12:00', '2012-01-01'); cut = (s0 + T0 * 24) // 24 * 24; fix = pd.to_datetime(['2012-03-25 01:00', '2013-03-31 01:00', '2014-03-30 01:00', '2012-10-28 01:00', '2013-10-27 01:00', '2014-10-26 01:00'])
    def groups(Z, n): lab = KMeans(4, n_init=5, random_state=0).fit_predict(Z[:n].reshape(-1, 24, Z.shape[1]).mean(0).T); return [np.where(lab == i)[0] for i in np.argsort(-np.bincount(lab))]
    old, past = groups(E / E.mean(0), len(E)), E / E[:cut].mean(0); new = groups(past, cut)
    for i in range(3):
        g = max(new, key=lambda x: len(np.intersect1d(x, old[i]))); print(f'PT-{i + 1}: {len(np.intersect1d(g, old[i]))} of {len(old[i])} customers in the same group'); b = past[:, g].mean(1).astype(float)
        for t in np.where(idx.isin(fix))[0]: b[t] = (b[t - 1] + b[t + 1]) / 2
        rep(f'PT-{i + 1}', b[s0:s0 + 14400].reshape(600, 24))
    X = PD.meters('ckw_0.parquet', 15, pd.Timestamp('2021-09-02'), 752 * 24); ix = pd.date_range('2021-09-02', periods=X.shape[1], freq='h'); c = (ix >= '2022-03-22') & (ix < '2022-04-19'); X, ix = X[:, ~c], ix[~c]; e = np.where(ix == pd.Timestamp('2023-09-22 12:00'))[0][0]; Y = X[:, e - 14400:e]; m = np.nanmean(Y, 1); Y = Y[((~np.isnan(Y)).mean(1) >= .95) & (np.nanmax(Y, 1) / m < 40) & (m > .01)]; m = np.nanmean(Y[:, :T0 * 24], 1); rep('CH', np.nanmean(Y / m[:, None], 0).reshape(600, 24))
    X = PD.meters('aus_0.parquet', 30, pd.Timestamp('2012-01-01'), 900 * 24); s = H('2012-07-10', '2012-01-01'); Y = X[:, s:s + 24 * 601]; Y = Y[(~np.isnan(Y)).mean(1) >= .95]; Y = Y[np.nanmean(Y, 1) > 1e-3]; m = np.nanmean(Y[:, :T0 * 24 + 12], 1); rep('AU', (np.nansum(Y, 0) / np.nansum(np.where(np.isnan(Y), 0, m[:, None]), 0))[12:12 + 14400].reshape(600, 24))
    X, grp, start = PD.london_hourly(); s = H('2012-07-05 12:00', start); Y = X[grp == 'Std'][:, s:s + 14400]; Y = Y[((~np.isnan(Y)).mean(1) >= .95) & (np.nanmean(Y, 1) > .01)]; m = np.nanmean(Y[:, :T0 * 24], 1); Y, m = Y[m > 1e-3], m[m > 1e-3]; rep('UK', (np.nansum(Y / m[:, None], 0) / (~np.isnan(Y)).sum(0)).reshape(600, 24))


if __name__ == '__main__':
    for a in sys.argv[1:]: t = time.time(); globals()[a](); print(a, 'finished', round(time.time() - t), 's', flush=True)
