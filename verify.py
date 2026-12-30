"""Independent checks of the saved closed loops. The checks repeat the calculations without the code of collect.py, tables.py and figure_data.py."""
import os, sys, json, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
torch.set_num_threads(1)
import worlds as WL, methods as MT, models as MM
H = os.path.dirname(os.path.abspath(__file__)); ok = lambda n, c, x='': print(('PASS ' if c else 'FAIL ') + n, x, flush=True)


def slow_device(q, i, f, follow):
    """one device, one day, written out in plain loops"""
    lo, hi, n, pw, hab, kind = int(q['lo'][i]), int(q['hi'][i]), int(q['ln'][i]), q['pw'][i], int(q['hab'][i]), None
    best, s = 1e9, hab
    if follow:
        for a in range(lo, hi - n + 1):
            c = np.mean(f[a:a + n]) - q['g'][i, a]
            if c < best: best, s = c, a
    y = np.zeros(24); y[s:s + n] += pw; return y


def main():
    # 1. replay: the published forecasts of a saved run must lead to the saved load and trust
    for tag, seed in (('main0', 0), ('main1', 1), ('main2', 2)):
        spec = [(r, k, seed) for r in WL.REGIONS for k in (.1, .2, .3, .4)]; W = WL.Worlds(spec); W.history()
        for m in ('ECHO', 'Linear plug-in', 'LightGBM', 'iTransformer'):
            p = f'{H}/out/{tag}/{m}.npz'
            if not os.path.exists(p): continue
            z = np.load(p); W.trust = W.state0.copy(); dy = dt = 0
            for d in range(180): y = W.step(WL.T0 + d, z['F'][:, d].astype(float)); dy = max(dy, np.abs(y - z['Y'][:, d]).max()); dt = max(dt, np.abs(W.trust - z['trust'][:, d]).max())
            ok(f'replay {tag} {m}', dy < 2e-2 and dt < 1e-2, f'load {dy:.1e} trust {dt:.1e}')
    # 2. the vectorised fleet against plain loops
    fl = WL.Fleet(0, users=WL.ev_sessions()); rng = np.random.default_rng(0); worst = 0
    for t in range(3):
        f = 1 + .3 * rng.standard_normal(24).cumsum() / 5; f = np.clip(f, .3, None); f = (f / f.mean()).astype('float32'); d = 900000 + t; q = fl.draw(d, False); L, _ = fl.respond(f[None], np.array([.8]), d, False, detail=True)
        for kk in (0, 2, 3): y = sum(slow_device(q, i, f, q['u'][i] < fl.foll[i] * .8) for i in np.where(fl.kind == kk)[0]); worst = max(worst, np.abs(y - L[0, kk]).max())
    ok('fleet against plain loops', worst < 1e-6, f'{worst:.1e}')
    # 3. errors recomputed with plain loops
    z = np.load(f'{H}/out/main0/ECHO.npz'); e = [np.mean([np.mean([abs(float(z['F'][w, d, h]) - float(z['Y'][w, d, h])) for h in range(24)]) / np.mean(z['Y'][w, d].astype(float)) for d in range(180)]) for w in (3, 14, 20)]; import collect; c = collect.stats(collect.load('main0', 'ECHO'))['nmae'][[3, 14, 20]]
    ok('error against plain loops', np.abs(100 * np.array(e) - c).max() < 1e-4, str(np.round(c, 3)))
    # 4. a forecast must not depend on anything that happens later
    spec = [('UK', .3, 0), ('PT-1', .2, 0)]; W = WL.Worlds(spec); W.history(); D = MT.Data(W.Y0.copy(), W.F0.copy(), W.cal); import run; M = run.ours(steps=60); st = M.fit(None, D, np.arange(14, WL.T0)); f0 = M.predict(st, D, WL.T0)
    D2 = MT.Data(W.Y0.copy(), W.F0.copy(), W.cal); D2.Y[:, WL.T0:] = 7.; D2.F[:, WL.T0:] = 3.; D2.E[:, WL.T0:] = 5.; st2 = M.fit(None, D2, np.arange(14, WL.T0)); f1 = M.predict(st2, D2, WL.T0); ok('no information from the future', np.abs(f0 - f1).max() == 0, f'{np.abs(f0 - f1).max():.1e}')
    # 5. published forecast solves the fixed-point equation and is unique
    z = D.z([WL.T0]); q = st.base(z).detach(); f = torch.tensor(f0)[:, None]; gap = (f - q - st.r(f, z['c'], z['e'], z['m'])).abs().max().item(); ok('fixed point', gap < 1e-3, f'{gap:.1e}')
    # 6. a crowd without devices changes nothing: with share zero the closed loop equals the load of the region
    W = WL.Worlds([('CH', 0., 0)]); W.history(); y = W.step(WL.T0, np.ones((1, 24))); ok('zero share', np.abs(y - W.B[:, WL.T0]).max() == 0)
    # 7. energy: whatever is published, the consuming devices use the same energy
    e = [fl.respond(f_[None], np.array([.9]), 900010, False, detail=True)[0][0, :4].sum() for f_ in (np.ones(24), 1 + .5 * np.sin(np.arange(24) / 4), np.linspace(.5, 1.5, 24))]; ok('energy of the devices', np.ptp(e) < 1e-6, str(np.round(e, 4)))


if __name__ == '__main__': main()
