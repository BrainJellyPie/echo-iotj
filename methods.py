"""Closed-loop operation and all forecasting methods. Each method has fit(state, data, days) and predict(state, data, d) over all worlds at once."""
import copy, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from models import *
from worlds import T0, T1

REFIT = 30


def loop(world, method, a=T0, b=T1, refit=REFIT, delay=0, verbose=False, keep=False):
    """publish, let the fleet react, observe, refit every `refit` days on the logs and the method's own closed-loop data"""
    w = world; w.trust = w.state0.copy(); D = Data(w.Y0.copy(), w.F0.copy(), w.cal); D.rival_from = getattr(w, 'rival_from', None); st = None; tr = np.zeros((w.W, b - a)); t = time.time(); lo = getattr(w, 'first', 14)
    for d in range(a, b):
        if d == a or (refit and (d - a) % refit == 0): st = method.fit(st, D, np.arange(lo, d))
        f = np.clip(method.predict(st, D, d), .05, None); D.put(d, f=f); w.Yref = D.Y.numpy(); y = w.step(d, np.asarray(f, float)); D.put(d, y=y); tr[:, d - a] = w.trust
        if hasattr(method, 'observe'): method.observe(st, D, d)
    out = dict(F=D.F[:, a:b].numpy().copy(), Y=D.Y[:, a:b].numpy().copy(), trust=tr, sec=time.time() - t)
    if keep: out['state'] = st; out['data'] = D
    return out


# ------------------------------------------------------------------ rules
class Yesterday:
    fit = lambda s, st, D, ds: 0
    predict = lambda s, st, D, d: D.Y[:, d - 1].numpy()


class LastWeek:
    fit = lambda s, st, D, ds: 0
    predict = lambda s, st, D, d: D.Y[:, d - 7].numpy()


# ------------------------------------------------------------------ ordinary forecasters that are retrained on what they caused
class Net:
    def __init__(s, cls, steps=1500, lr=2e-3, again=200, lr2=5e-4, recent=240, seed=0): s.__dict__.update(cls=cls, steps=steps, lr=lr, again=again, lr2=lr2, recent=recent, seed=seed)

    def fit(s, st, D, ds):
        L = lambda n, i: hub(n(*D.x(i)), D.Y[:, i])
        if st is None: torch.manual_seed(s.seed); return fit(s.cls(D.Y.shape[0]), L, ds, s.steps, s.lr, seed=s.seed, clip=0)
        return fit(st, L, ds[-s.recent:], s.again, s.lr2, seed=int(ds[-1]), clip=0)

    @torch.no_grad()
    def predict(s, st, D, d): return st(*D.x([d]))[:, 0].numpy()


class Damped(Net):
    def __init__(s, cls, a=.5, **k): super().__init__(cls, **k); s.a = a

    def predict(s, st, D, d): return s.a * super().predict(st, D, d) + (1 - s.a) * D.F[:, d - 1].numpy()


class LGBM:
    def feat(s, Y, C, ds):
        h = np.arange(24); W = Y.shape[0]; g = lambda k: Y[:, ds - k]; wk = np.stack([Y[:, ds - k] for k in range(1, 8)]).mean(0)
        X = [g(1), g(2), g(7), wk, np.repeat(g(1).mean(-1, keepdims=True), 24, -1), np.roll(g(1), 1, -1), np.roll(g(1), -1, -1), np.broadcast_to(h, g(1).shape), np.repeat(C[:, ds, :7].argmax(-1)[..., None], 24, -1), np.repeat(C[:, ds, 7:8], 24, -1), np.repeat(C[:, ds, 8:9], 24, -1)]
        return np.stack(X, -1)

    def fit(s, st, D, ds):
        import lightgbm as lgb
        Y, C = D.Y.numpy(), D.C.numpy(); X = s.feat(Y, C, ds); y = Y[:, ds]
        return [lgb.train(dict(objective='l1', num_leaves=31, learning_rate=.05, num_threads=1, verbose=-1, min_data_in_leaf=20), lgb.Dataset(X[w].reshape(-1, X.shape[-1]), y[w].ravel()), 300) for w in range(len(Y))]

    def predict(s, st, D, d): X = s.feat(D.Y.numpy(), D.C.numpy(), np.array([d])); return np.stack([m.predict(X[w, 0], num_threads=1) for w, m in enumerate(st)])


class Chronos:
    """zero-shot foundation model"""
    pipe = {}

    def __init__(s, name='amazon/chronos-bolt-small', ctx=1344, bs=64): s.name, s.ctx, s.bs = name, ctx, bs

    def model(s):
        if s.name not in Chronos.pipe:
            from chronos import BaseChronosPipeline
            Chronos.pipe[s.name] = BaseChronosPipeline.from_pretrained(s.name, device_map='cpu')
        return Chronos.pipe[s.name]

    def fit(s, st, D, ds): return s.model()

    def run(s, x):                                          # x[N, L] -> median forecast[N, 24]
        q = s.model().predict_quantiles(x[:, None] if 'chronos-2' in s.name else x, prediction_length=24, quantile_levels=[.5])[0]
        q = torch.stack([a.reshape(24) for a in q]) if isinstance(q, (list, tuple)) else q.reshape(len(x), 24); return q.float()

    @torch.no_grad()
    def predict(s, st, D, d): return s.run(D.Y[:, max(8, d - s.ctx // 24):d].flatten(1)).numpy()


# ------------------------------------------------------------------ methods that know that forecasts change the load
class FPSNet(nn.Module):
    """feature performative-shifting: a recurrent module predicts the not yet observed performative feature, the forecaster reads it"""
    def __init__(s, W, h=64): super().__init__(); s.g = GRUCell(W, 48, h); s.t = Lin(W, h + 9, 24); s.a = ITransformer(W); s.b = nn.ModuleList([Lin(W, 48 + 9, 96), Lin(W, 96, 24, .1)])

    def forward(s, x, f, c):
        m = x.mean(-1, keepdim=True); u = lambda a: (a - m).unflatten(-1, (7, 24)); ph = s.t(torch.cat([s.g(torch.cat([u(f), u(x)], -1)), c], -1)) + m
        return s.a(x, c) + s.b[1](F.silu(s.b[0](torch.cat([ph - m, (x - f)[..., -24:], c], -1)))), ph


class FPS:
    def __init__(s, steps=1500, seed=0): s.steps, s.seed = steps, seed

    def fit(s, st, D, ds):
        def L(n, i): x, c = D.x(i); f = D.F[:, i[:, None] + torch.arange(-7, 0)].flatten(2); y, p = n(x, f, c); return hub(y, D.Y[:, i]) + hub(p, D.F[:, i])
        if st is None: torch.manual_seed(s.seed); return fit(FPSNet(D.Y.shape[0]), L, ds, s.steps, 2e-3, seed=s.seed, clip=0)
        return fit(st, L, ds[-240:], 200, 5e-4, seed=int(ds[-1]), clip=0)

    @torch.no_grad()
    def predict(s, st, D, d): x, c = D.x([d]); return st(x, D.F[:, d - 7:d].flatten(1)[:, None], c)[0][:, 0].numpy()


class LinearPlugin:
    """two-stage plug-in for a location family: ridge regression on history, calendar and the published forecast, solved for its fixed point"""
    def __init__(s, lam=3.): s.lam = lam

    def fit(s, st, D, ds):
        x, c = D.x(ds); X = torch.cat([x, c, D.F[:, ds], torch.ones(*x.shape[:2], 1)], -1).double(); y = D.Y[:, ds].double(); R = torch.eye(X.shape[-1]).double() * s.lam; R[-1, -1] = 1e-6
        return torch.linalg.solve(X.transpose(1, 2) @ X + R, X.transpose(1, 2) @ y)

    def predict(s, st, D, d):
        x, c = D.x([d]); b = torch.cat([x, c], -1)[:, 0].double(); a = torch.einsum('wi,wih->wh', b, st[:, :177]) + st[:, -1]; A = st[:, 177:201].transpose(1, 2)
        return torch.linalg.solve(torch.eye(24).double() - A, a[..., None])[..., 0].numpy()


class PerfGD(Net):
    """performative gradient descent: an ordinary forecaster plus a published daily offset, updated along the gradient of the performative risk; the response Jacobian comes from finite differences of past deployments"""
    def __init__(s, cls, eta=.3, lam=.3, **k): super().__init__(cls, **k); s.eta, s.lam = eta, lam

    def jac(s, D, ds):
        dF, dY = (D.F[:, ds] - D.F[:, ds - 1]).double(), (D.Y[:, ds] - D.Y[:, ds - 1]).double(); return torch.linalg.solve(dF.transpose(1, 2) @ dF + s.lam * torch.eye(24).double(), dF.transpose(1, 2) @ dY).transpose(1, 2).float()

    def fit(s, st, D, ds):
        net = super().fit(st[0] if st else None, D, ds); th = st[2] if st else torch.zeros(D.Y.shape[0], 24); return [net, s.jac(D, ds[-240:]), th]

    def predict(s, st, D, d): return Net.predict(s, st[0], D, d) + st[2].numpy()

    def observe(s, st, D, d): r = D.F[:, d] - D.Y[:, d]; G = torch.eye(24) - st[1]; g = torch.einsum('wij,wi->wj', G, r); st[2] = (st[2] - s.eta * g).clamp(-1, 1)


class BlackBox(nn.Module):
    """one network for load given history, calendar and the published forecast"""
    def __init__(s, W, h=128): super().__init__(); s.a, s.b, s.c = Lin(W, 201, h), Lin(W, h, h), Lin(W, h, 24, .3)

    def forward(s, x, c, f): m = x.mean(-1, keepdim=True); return s.c(F.silu(s.b(F.silu(s.a(torch.cat([x - m, c, f - m], -1)))))) + m


class NeuralPlugin:
    """neural plug-in: learn the black-box response, then search for its fixed point by damped iteration or by minimising the gap with gradients"""
    def __init__(s, how='iterate', steps=2000, seed=0): s.how, s.steps, s.seed = how, steps, seed

    def fit(s, st, D, ds):
        L = lambda n, i: hub(n(*D.x(i), D.F[:, i]), D.Y[:, i])
        if st is None: torch.manual_seed(s.seed); return fit(BlackBox(D.Y.shape[0]), L, ds, s.steps, 2e-3, seed=s.seed, clip=0)
        return fit(st, L, ds[-240:], 250, 5e-4, seed=int(ds[-1]), clip=0)

    def predict(s, st, D, d):
        x, c = D.x([d]); f0 = D.F[:, d - 1:d]
        if s.how == 'iterate': return iterate(lambda f: st(x, c, f), 0., f0, 100, .4)[:, 0].numpy()
        S = [f0, D.Y[:, d - 1:d], D.Y[:, d - 7:d].mean(1, keepdim=True), D.Y[:, d - 7:d - 6]]; f = torch.cat(S, 1).clone().requires_grad_(); xx, cc = x.expand(-1, 4, -1), c.expand(-1, 4, -1); op = torch.optim.Adam([f], .03)
        for k in range(150):
            for g in op.param_groups: g['lr'] = .03 * (1 - k / 150) + 1e-3
            l = ((st(xx, cc, f) - f) ** 2).sum(-1); op.zero_grad(); l.sum().backward(); op.step()
        with torch.no_grad(): l = ((st(xx, cc, f) - f) ** 2).sum(-1); return f[torch.arange(len(f)), l.argmin(1)].detach().numpy()


class EchoMethod:
    """ours and its ablations"""
    def __init__(s, steps=2000, lr=2e-3, lr_r=2e-2, again=250, solver='prox', base=Blend, crowd=Crowd, clean=True, seed=0, recent=None, mix=0., wd=1e-3, rival=False, **kw): s.__dict__.update(steps=steps, lr=lr, lr_r=lr_r, again=again, solver=solver, base=base, crowd=crowd, clean=clean, seed=seed, recent=recent, mix=mix, wd=wd, rival=rival, kw=kw)

    def fit(s, st, D, ds):
        L = lambda n, i: hub(n(D.z(i), D.F[:, i]), D.Y[:, i]); first = st is None
        if first: torch.manual_seed(s.seed); st = (EchoTwo if s.rival else Echo)(D.Y.shape[0], base=s.base, crowd=s.crowd, clean=s.clean, **s.kw)
        if s.mix and not first: n = int(ds[-1]) - T0 + 1; ds = np.concatenate([ds, np.repeat(ds[-n:], max(1, round(s.mix * len(ds) / n / (1 - s.mix))))])
        return fit(st, L, ds if s.recent is None or first else ds[-s.recent:], s.steps if first else s.again, s.lr, groups=[dict(params=st.g.parameters(), lr=s.lr if first else 5e-4), dict(params=st.r.parameters(), lr=s.lr_r if first else 4e-3)] + ([dict(params=[st.al], lr=0. if first else 5e-2)] if s.rival else []), seed=s.seed if first else int(ds[-1]), wd=s.wd)

    @torch.no_grad()
    def predict(s, st, D, d):
        z = D.z([d]); q = st.base(z); r = lambda f: st.r(f, z['c'], z['e'], z['m'])
        if s.rival: a = st.share(z['on']); q = q + a * st.r(z['g'], z['c'], z['e'], z['m']); return prox(Scaled(st.r, 1 - a), q, z['c'], z['e'], z['m'])[:, 0].numpy()
        if s.solver == 'prox' and isinstance(st.r, Crowd): f = prox(st.r, q, z['c'], z['e'], z['m'])
        elif s.solver == 'none': f = q + r(q)
        elif s.solver == 'last': f = q + r(D.F[:, d - 1:d])
        elif s.solver == 'quiet': f = q
        else: f = iterate(r, q, q + r(q), 100, .4)
        return f[:, 0].numpy()


class EchoFoundation(EchoMethod):
    """the crowd is learned with a light forecaster; a frozen foundation model then reads the cleaned history"""
    def __init__(s, name='amazon/chronos-bolt-small', days=42, **k): super().__init__(**k); s.fm = Chronos(name); s.days = days

    @torch.no_grad()
    def predict(s, st, D, d):
        i = torch.arange(d - s.days, d); W = D.Y.shape[0]; q = D.Y[:, i] - st.r(D.F[:, i], D.C[:, i], D.e(i), D.level(i)); z = D.z([d]); g = s.fm.run(q.flatten(1))[:, None]
        return prox(st.r, g, z['c'], z['e'], z['m'])[:, 0].numpy()
