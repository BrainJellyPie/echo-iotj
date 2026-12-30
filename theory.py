"""Numerical checks of the equilibrium theory.
python theory.py expressive | phase | agents | solver"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
torch.set_num_threads(1)
from worlds import *; from methods import *; import models as MM
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = HERE + '/out/theory'; os.makedirs(OUT, exist_ok=True)


def mean_response(fl, f, days, trust=.9, weekend=False): return np.mean([fl.respond(f, np.full(len(f), trust), d, weekend) for d in days], 0)


def signals(rng, base, n):
    """published curves of very different shape: real days, shifted days, flattened days, plus smooth noise"""
    i = rng.integers(len(base), size=n); f = base[i] / base[i].mean(1, keepdims=True); f = np.stack([np.roll(a, k) for a, k in zip(f, rng.choice([0, 0, 0, 3, 6, 12], n))])
    f = 1 + (f - 1) * rng.uniform(0, 1.3, (n, 1)); z = rng.standard_normal((n, 36)); z = np.stack([np.convolve(a, np.ones(5) / 5 ** .5, 'same')[6:30] for a in z]); return np.clip(f + z * rng.uniform(0, .15, (n, 1)), .2, None)


def fit_crowd(f, r, K, steps=2500, lr=2e-2, W=1, seed=0, supply=None):
    torch.manual_seed(seed); supply = max(1, K // 4) if supply is None else supply
    net = Crowd(W, K=K, supply=supply, gate=False); ft, rt = t_(f)[None].expand(W, -1, -1), t_(r)[None].expand(W, -1, -1); n = f.shape[0]
    with torch.no_grad(): net.e += 1.5
    c = torch.zeros(W, 64, 9); c[..., 0] = 1; e = torch.zeros(W, 64, 14); op = torch.optim.Adam(net.parameters(), lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(op, steps); g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(n, (64,), generator=g); m = ft[:, i].mean(-1, keepdim=True); l = ((net(ft[:, i], c, e, m) - rt[:, i]) ** 2).mean((1, 2)).sum(); op.zero_grad(); l.backward(); op.step(); sch.step()
    return net


@torch.no_grad()
def apply(net, f): W = net.w.shape[0]; ft = t_(f)[None].expand(W, -1, -1); n = ft.shape[1]; c = torch.zeros(W, n, 9); c[..., 0] = 1; return net(ft, c, torch.zeros(W, n, 14), ft.mean(-1, keepdim=True))


def expressive():
    """how much of the mean response of 1,500 arg-min agents can a convex potential with K classes hold?"""
    rng = np.random.default_rng(0); base = load_base(); B = np.concatenate([base[r][0][:T0] for r in base]); fl = Fleet(0, users=ev_sessions()); days = [300000 + k for k in range(24)]
    f = signals(rng, B, 2600); r = np.concatenate([mean_response(fl, f[i:i + 100], days) for i in range(0, len(f), 100)]); tr, te = slice(0, 2200), slice(2200, None); rows = []
    for K in (1, 2, 4, 8, 12, 16, 24, 32):
        net = fit_crowd(f[tr], r[tr], K, supply=0 if K == 1 else None); p = apply(net, f[te])[0].numpy(); rows.append((K, 1 - ((r[te] - p) ** 2).mean() / ((r[te] - r[tr].mean(0)) ** 2).mean(), np.abs(r[te] - p).mean())); print('K', *rows[-1], flush=True)
        if K == 24: torch.save(net.state_dict(), OUT + '/crowd24.pt'); np.savez(OUT + '/crowd24_check.npz', f=f[te], r=r[te], p=p)
    # the same agents without block runs and without supply classes
    for nm, kw in (('no blocks', dict(block=False)), ('no supply', dict(supply=0))):
        torch.manual_seed(0); K = 24; sup = kw.get('supply', 6); net = Crowd(1, K=K, supply=sup, gate=False, block=kw.get('block', True))
        with torch.no_grad(): net.e += 1.5
        op = torch.optim.Adam(net.parameters(), 2e-2); sch = torch.optim.lr_scheduler.CosineAnnealingLR(op, 2500); c = torch.zeros(1, 64, 9); c[..., 0] = 1; e = torch.zeros(1, 64, 14); ft, rt = t_(f[tr])[None], t_(r[tr])[None]; g = torch.Generator().manual_seed(0)
        for _ in range(2500): i = torch.randint(2200, (64,), generator=g); l = ((net(ft[:, i], c, e, ft[:, i].mean(-1, keepdim=True)) - rt[:, i]) ** 2).mean(); op.zero_grad(); l.backward(); op.step(); sch.step()
        p = apply(net, f[te])[0].numpy(); rows.append((nm, 1 - ((r[te] - p) ** 2).mean() / ((r[te] - r[tr].mean(0)) ** 2).mean(), np.abs(r[te] - p).mean())); print(*rows[-1], flush=True)
    json.dump([(str(a), float(b), float(c)) for a, b, c in rows], open(OUT + '/expressive.json', 'w'))


def reference():
    n = Crowd(1, K=24, supply=6, gate=False); n.load_state_dict(torch.load(OUT + '/crowd24.pt')); return n


@torch.no_grad()
def phase(nx=61, ny=41, T=400):
    """repeated retraining on one typical day: size of the final flip-flop against share and price sensitivity, with the predicted boundary"""
    net = reference(); base = load_base(); out = {}
    for reg in ('PT-1', 'UK'):
        b = t_(base[reg][0][:T0].mean(0) / base[reg][0][:T0].mean()); K = np.geomspace(.002, .5, nx); S = np.geomspace(.02, 2., ny); kk, ss = np.meshgrid(K, S); n = kk.size; kt, st = t_(kk.ravel())[None, :, None], t_(ss.ravel())[None, :, None]
        M = net.kernel(); e0 = net.energy(torch.eye(9)[:1][None]) [0, 0]; g = .85; hb = torch.softmax(net.w + net.h, -1)[0]; sg = net.sg; b0 = torch.exp(net.b)[0]
        def R(f):                                          # f[n, 24] -> response of a share kt with sensitivity st
            m = 1.; z = f / m; a = -(b0[None, :, None] * st[0, :, :, None]) * (torch.einsum('nh,ksh->nks', z, M[0]) * sg[None, :, None]) + net.w[0][None]; p = g * torch.softmax(a, -1) + (1 - g) * hb[None]; return kt[0] * torch.einsum('nks,ksh->nh', p * (e0 * sg)[None, :, None], M[0]), torch.softmax(a, -1)
        def H(f):
            _, p = R(f); w = kt[0, :, 0, None] * st[0, :, 0, None] * g * e0[None] * b0[None]; r = torch.einsum('nks,ksh->nkh', p, M[0]); return torch.einsum('nk,nks,ksh,ksj->nhj', w, p, M[0], M[0]) - torch.einsum('nk,nkh,nkj->nhj', w, r, r)
        q = b[None].expand(n, 24); f = q.clone(); I = torch.eye(24)
        for _ in range(200):                               # proximal point by damped Newton on the residual norm
            F0 = f - q - R(f)[0]; d = torch.linalg.solve(I + H(f), F0[..., None])[..., 0]; s = torch.ones(n, 1); nr = F0.norm(dim=1)
            for _ in range(12): bad = (f - s * d - q - R(f - s * d)[0]).norm(dim=1) > nr * (1 - 1e-4 * s[:, 0]) + 1e-6; s = torch.where(bad[:, None], s * .5, s)
            f = f - s * d
            if nr.max() < 2e-5: break
        gap = (f - q - R(f)[0]).abs().max(); rho = torch.linalg.eigvalsh(H(f)).max(-1).values; fs = f.clone()
        f = fs + .01 * torch.randn(n, 24, generator=torch.Generator().manual_seed(0))
        for _ in range(T): f = q + R(f)[0]
        y = q + R(f)[0]; amp = 100 * (y - f).abs().mean(1) / y.mean(1); y2 = q + R(y)[0]; per2 = 100 * (y2 - f).abs().mean(1) / y.mean(1)
        out.update({reg + '_amp': amp.numpy().reshape(ny, nx), reg + '_rho': rho.numpy().reshape(ny, nx), reg + '_per2': per2.numpy().reshape(ny, nx), reg + '_K': K, reg + '_S': S}); print(reg, 'solver gap', float(gap), 'agreement of rho > 1 with cycling', float(((amp > .05) == (rho > 1)).float().mean()), 'max period-2 residue where cycling', float(per2[amp > .05].median()), flush=True)
    np.savez_compressed(OUT + '/phase.npz', **out)


def agents():
    """the same experiment with the arg-min agents: publish yesterday's outcome again and again on a fixed base day"""
    base = load_base(); fl = Fleet(0, users=ev_sessions()); K = np.array([.005, .01, .02, .03, .05, .075, .1, .15, .2, .3, .4, .5]); days = [400000 + k for k in range(24)]; res = {}
    net = reference()
    for reg in ('PT-1', 'UK'):
        b = base[reg][0][:T0].mean(0) / base[reg][0][:T0].mean(); f = np.repeat(b[None], len(K), 0); tr = []
        for t in range(40): y = b[None] + K[:, None] * mean_response(fl, f, days); tr.append(100 * np.abs(y - f).mean(1) / y.mean(1)); f = y
        # honest forecast: slow averaging of the agents' own mean response
        h = np.repeat(b[None], len(K), 0)
        for t in range(400): h = h + (b[None] + K[:, None] * mean_response(fl, h, days[:12]) - h) / (4 + t * .5)
        gap = 100 * np.abs(b[None] + K[:, None] * mean_response(fl, h, days) - h).mean(1); res[reg] = dict(K=K.tolist(), flip=np.array(tr)[-10:].mean(0).tolist(), honest=gap.tolist(), trace=np.array(tr).tolist()); print(reg, np.round(res[reg]['flip'], 2), np.round(gap, 2), flush=True)
    json.dump(res, open(OUT + '/agents.json', 'w'))


@torch.no_grad()
def solver(tag='main0'):
    """solver behaviour on the trained models of the main experiment"""
    spec = [(r, k, 0) for r in REGIONS for k in (.1, .2, .3, .4)]; W = Worlds(spec); W.history(); st = torch.load(f'{HERE}/out/{tag}/ECHO.pt', weights_only=False); nb = torch.load(f'{HERE}/out/{tag}/Neural plug-in.pt', weights_only=False); z0 = np.load(f'{HERE}/out/{tag}/ECHO.npz')
    Y, F_ = W.Y0.copy(), W.F0.copy(); Y[:, T0:T1], F_[:, T0:T1] = z0['Y'], z0['F']; D = Data(Y, F_, W.cal); ds = np.arange(T0 + 150, T1); z = D.z(ds); q = st.base(z); r = lambda f: st.r(f, z['c'], z['e'], z['m']); out = {}
    nrm = lambda f: 100 * ((f - q - r(f)).abs().mean(-1) / f.mean(-1))
    f = q + r(q); H = None
    tr = []; f = (q + r(q)).clamp(min=.05); I = torch.eye(24); J = lambda f: .5 * ((f - q) ** 2).sum(-1) + st.r.potential(f, z['c'], z['e'], z['m']); j = J(f)
    for k in range(40):
        tr.append(nrm(f)); gr = f - q - r(f); d = torch.linalg.solve(I + st.r.curvature(f, z['c'], z['e'], z['m']), gr[..., None])[..., 0]; s = torch.ones(f.shape[:2]); sl = (gr * d).sum(-1)
        for _ in range(14): jn = J(f - s[..., None] * d); bad = jn > j - 1e-4 * s * sl + 1e-7; s = torch.where(bad, s * .5, s)
        f = f - s[..., None] * d; j = J(f)
    out['prox'] = torch.stack(tr).numpy(); fs = prox(st.r, q, z['c'], z['e'], z['m'], it=100); out['final_gap'] = nrm(fs).numpy()
    for nm, a in (('repeat', 1.), ('damped .5', .5), ('damped .1', .1)):
        f = q + r(q); tr = []
        for k in range(100): tr.append(nrm(f)); f = (1 - a) * f + a * (q + r(f))
        out[nm] = torch.stack(tr).numpy()
    rho = torch.linalg.eigvalsh(st.r.curvature(fs, z['c'], z['e'], z['m'])); out['eig'] = rho.numpy()
    # many starting points
    g = torch.Generator().manual_seed(0); E, B_ = [], []; x, c = D.x(ds); gaps = []
    for k in range(24):
        s0 = torch.rand(fs.shape, generator=g) * 2 + .05; E.append(prox(st.r, q, z['c'], z['e'], z['m'], f0=s0, it=60)); f = s0
        for _ in range(300): f = .8 * f + .2 * nb(x, c, f)
        B_.append(f); gaps.append(100 * (nb(x, c, f) - f).abs().mean(-1) / f.mean(-1))
    E, B_ = torch.stack(E), torch.stack(B_); out['echo_spread'] = (100 * (E - E.mean(0)).abs().mean(-1).max(0).values / fs.mean(-1)).numpy(); out['nn_spread'] = (100 * (B_ - B_.mean(0)).abs().mean(-1).max(0).values / fs.mean(-1)).numpy(); out['nn_gap'] = torch.stack(gaps).numpy()
    # how an error of the quiet load passes into the published forecast: ||change of f|| / ||change of q||
    dq = .03 * torch.randn(q.shape, generator=g); a = prox(st.r, q + dq, z['c'], z['e'], z['m'], it=100); out['amplify'] = ((a - fs).norm(dim=-1) / dq.norm(dim=-1)).numpy()
    lin = LinearPlugin(); A = lin.fit(None, D, np.arange(14, T0 + 150))[:, 177:201].transpose(1, 2).float(); out['amplify_lin'] = (torch.linalg.solve((torch.eye(24) - A)[:, None], dq[..., None])[..., 0].norm(dim=-1) / dq.norm(dim=-1)).numpy()
    x, c = D.x(ds); f1 = iterate(lambda f: nb(x, c, f), 0., fs, 200, .4); eps = 1e-2; Jn = torch.stack([(nb(x, c, f1 + eps * torch.eye(24)[i]) - nb(x, c, f1 - eps * torch.eye(24)[i])) / (2 * eps) for i in range(24)], -1); out['amplify_nn'] = (torch.linalg.solve(torch.eye(24) - Jn, dq[..., None])[..., 0].norm(dim=-1) / dq.norm(dim=-1)).numpy()
    np.savez_compressed(OUT + '/solver.npz', kap=W.kap, **out)
    print('final gap', out['final_gap'].max(), 'iterations to 0.01%', np.quantile((out['prox'] > .01).sum(0), (.5, .9, .99)), 'repeat final', np.median(out['repeat'][-1]), 'max eig by share', [np.median(out['eig'][W.kap == k][..., -1]).round(2) for k in (.1, .2, .3, .4)], 'spread', out['echo_spread'].max(), np.median(out['nn_spread']), 'amplify', np.quantile(out['amplify'], (.5, .99, 1)), 'linear', np.quantile(out['amplify_lin'], (.5, .99, 1)), 'neural', np.quantile(out['amplify_nn'], (.5, .99, 1)), flush=True)


if __name__ == '__main__':
    for a in sys.argv[1:]: t = time.time(); globals()[a](); print(a, 'done', round(time.time() - t), 's', flush=True)
