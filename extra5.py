"""The devices read the net load, that is the published load forecast minus the known renewable generation. python extra5.py JOB"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extra3 import *
REN = [None]


class NetWorlds(Worlds):
    """solar and wind generation of the next day is known when the forecast is published; it covers a quarter of the other load"""
    def __init__(s, spec, **k):
        super().__init__(spec, **k); r = np.random.default_rng(77); h = (12 + np.arange(24)) % 24 + .5; s.ren = np.zeros((s.W, T1, 24)); G = {}
        for w, (reg, _, _) in enumerate(spec):
            if reg not in G:
                doy = s.doy[w][:T1]; mid = 172 if reg != 'AU' else 355; L = 12 + 3.5 * np.cos(2 * np.pi * (doy - mid) / 365); sun = np.clip(np.cos(np.pi * (h[None] - 12.5) / L[:, None]), 0, None) * (np.abs(h[None] - 12.5) < L[:, None] / 2) * (.7 + .3 * np.cos(2 * np.pi * (doy - mid) / 365))[:, None]; sun = sun * r.beta(2., 1.2, T1)[:, None]
                x = np.zeros(T1 * 24); e = r.standard_normal(T1 * 24)
                for i in range(1, len(x)): x[i] = .97 * x[i - 1] + np.sqrt(1 - .97 ** 2) * e[i]
                wind = 1 / (1 + np.exp(-1.2 * x + 1.)).reshape(T1, 24); G[reg] = .15 * sun / sun.mean() + .10 * wind / wind.mean()
            s.ren[w] = np.minimum(G[reg], .75 * s.B[w][:T1])
        REN[0] = t_(s.ren)

    def load(s, d, f, trust): return super().load(d, np.clip(f - s.ren[:, d], .05, None), trust)


class NetEcho(EchoMethod):
    def z(s, D, ds):
        ds = torch.as_tensor(ds); i = ds[:, None] + torch.arange(-7, 0); z = D.z(ds); z['fh'] = z['fh'] - REN[0][:, i]; return z

    def fit(s, st, D, ds):
        L = lambda n, i: hub(n(s.z(D, i), D.F[:, i] - REN[0][:, i]), D.Y[:, i]); first = st is None
        if first: torch.manual_seed(s.seed); st = Echo(D.Y.shape[0], base=s.base, crowd=s.crowd, clean=s.clean, **s.kw)
        if s.mix and not first: n = int(ds[-1]) - T0 + 1; ds = np.concatenate([ds, np.repeat(ds[-n:], max(1, round(s.mix * len(ds) / n / (1 - s.mix))))])
        return fit(st, L, ds, s.steps if first else s.again, s.lr, groups=[dict(params=st.g.parameters(), lr=s.lr if first else 5e-4), dict(params=st.r.parameters(), lr=s.lr_r if first else 4e-3)], seed=s.seed if first else int(ds[-1]), wd=s.wd)

    @torch.no_grad()
    def predict(s, st, D, d):
        z = s.z(D, [d]); g = REN[0][:, d:d + 1]; q = st.base(z) - g; r = lambda f: st.r(f, z['c'], z['e'], z['m'])
        f = prox(st.r, q, z['c'], z['e'], z['m']) if isinstance(st.r, Crowd) else iterate(r, q, q + r(q), 100, .4)
        return (f + g)[:, 0].numpy()


class NetLinear(LinearPlugin):
    def fit(s, st, D, ds): F0 = D.F; D.F = F0 - REN[0]; o = super().fit(st, D, ds); D.F = F0; return o

    def predict(s, st, D, d):
        x, c = D.x([d]); b = torch.cat([x, c], -1)[:, 0].double(); a = torch.einsum('wi,wih->wh', b, st[:, :177]) + st[:, -1]; A = st[:, 177:201].transpose(1, 2); a = a - torch.einsum('whk,wk->wh', A, REN[0][:, d].double())
        return torch.linalg.solve(torch.eye(24).double() - A, a[..., None])[..., 0].numpy()


class NetNeural(NeuralPlugin):
    def fit(s, st, D, ds): F0 = D.F; D.F = F0 - REN[0]; o = super().fit(st, D, ds); D.F = F0; return o

    @torch.no_grad()
    def predict(s, st, D, d): x, c = D.x([d]); g = REN[0][:, d:d + 1]; return iterate(lambda f: st(x, c, f - g), 0., D.F[:, d - 1:d], 100, .4)[:, 0].numpy()


M['net ECHO'] = lambda: NetEcho(base=N, mix=.5, steps=1200); M['net Linear plug-in'] = NetLinear; M['net Neural plug-in'] = lambda: NetNeural(steps=400); M['net Inverse optimisation'] = lambda: NetEcho(base=N, crowd=HourlyResponse, solver='iterate')
def net(): go('x_net', [(r, .3, 0) for r in REGIONS], ['net ECHO', 'net Linear plug-in', 'net Neural plug-in', 'net Inverse optimisation', 'LightGBM', 'Damped updates', 'Chronos-2'], mk=NetWorlds)


if __name__ == '__main__':
    for a in sys.argv[1:]: globals()[a]()
