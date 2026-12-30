"""Additional closed loops: damped Chronos-2, earlier publication, other decision rules, missed broadcasts, repeated initializations. python extra2.py JOB [JOB ...]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extra import *


class DampedChronos(Chronos):
    def __init__(s, a, **k): super().__init__('amazon/chronos-2', ctx=1008, **k); s.a = a

    def predict(s, st, D, d): return s.a * super().predict(st, D, d) + (1 - s.a) * D.F[:, d - 1].numpy()


for a in (.1, .3, .5): M[f'Damped Chronos-2 {a}'] = (lambda a=a: DampedChronos(a))


class Hidden:
    """the last k hours of the preceding day are not yet observed when the forecast is computed: they are filled with the forecast published for them"""
    def __init__(s, m, k): s.m, s.k = m, k

    def hide(s, D, d):
        s.save = D.Y[:, d - 1].clone(), D.E[:, d - 1].clone(); y = D.Y[:, d - 1].clone(); y[:, 24 - s.k:] = D.F[:, d - 1, 24 - s.k:]; h = 24 - s.k; D.E[:, d - 1] = (y - D.F[:, d - 1])[:, :h].abs().mean(-1) / y[:, :h].mean(-1); D.Y[:, d - 1] = y

    def show(s, D, d): D.Y[:, d - 1], D.E[:, d - 1] = s.save

    def fit(s, st, D, ds): return s.m.fit(st, D, ds[:-1])

    def predict(s, st, D, d):
        s.hide(D, d); f = np.array(s.m.predict(st, D, d)); s.show(D, d); return f


HID = ('ECHO', 'Chronos-2', 'Linear plug-in', 'Inverse optimisation', 'Damped updates', 'Neural plug-in', 'LightGBM')
for n in HID:
    for k in (6, 12): M[f'{n} hidden {k}'] = (lambda n=n, k=k: Hidden(M[n](), k))


class RuleFleet(Fleet):
    """devices that do not minimize: 'three' picks at random among the three cheapest admissible starts, 'enough' takes the first start whose mean load is below a personal limit"""
    rule = 'three'

    def respond(s, f, trust, d, weekend, detail=False):
        q = s.draw(d, weekend); W = len(f); f = (f / f.mean(1, keepdims=True)).astype('float32'); r = np.random.default_rng([s.seed, 99, d]); v = r.random(s.M)
        if not hasattr(s, 'lim'): s.lim = np.random.default_rng(5000 + s.seed).uniform(.0, .25, s.M)
        P = np.concatenate([np.zeros((W, 1), 'float32'), f.cumsum(1)], 1); A = np.full((W, 25, 24), 1e3, 'float32')
        for l in range(1, 25): A[:, l, :25 - l] = (P[:, l:] - P[:, :25 - l]) / l
        go = q['u'][None] < s.foll[None] * trust[:, None]; L = np.zeros((W, 5, 25)); ln, pw = q['ln'], q['pw']; k = s.kind; w = np.arange(W)[:, None]
        cost = A[:, ln] - q['g'][None]; ch = cost + q['mask'][None]; ok = q['mask'] < 1
        def pick(c, ok, v, lim):
            if s.rule == 'three': o = c.argsort(2); n = np.minimum(ok.sum(1), 3)[None]; return np.take_along_axis(o, (v[None] * n).astype(int)[..., None], 2)[..., 0]
            good = c <= (1 - lim)[None, :, None]; return np.where(good.any(2), good.argmax(2), c.argmin(2))
        best = pick(ch, ok, v, s.lim); start = np.where(go, best, q['hab'][None]); bt = np.where(k == 4)[0]
        out = -cost[:, bt] + q['mask'][None, bt]; bo = pick(out, ok[bt], v[bt][::-1], s.lim[bt] - 2.) if s.rule == 'three' else np.where((cost[:, bt] >= (1 + s.lim[bt])[None, :, None]) & ok[None, bt], 1, 0).argmax(2)
        g = lambda x: np.take_along_axis(A[:, ln[bt]], x[..., None], 2)[..., 0]; act = np.where(go[:, bt], g(bo) - g(best[:, bt]) > s.tau[bt][None], True)
        P_ = np.broadcast_to(pw, (W, s.M)).copy(); P_[:, bt] *= act; so = np.where(go[:, bt], bo, s.hab_out[bt][None])
        def put(j, m, a, l, v_): L[:, j] += (np.bincount((w * 25 + a).ravel(), v_.ravel(), W * 25) - np.bincount((w * 25 + a + l[None]).ravel(), v_.ravel(), W * 25)).reshape(W, 25)
        for kk in (0, 2, 3, 4): m = np.where(k == kk)[0]; put(kk, m, start[:, m], ln[m], P_[:, m])
        put(4, bt, so, ln[bt], -.9 * P_[:, bt]); L = L.cumsum(2)[..., :24]; m = np.where(k == 1)[0]; hc = f[:, None] - q['g'][None, m] + q['hmask'][None, m]; h = np.arange(24)
        if s.rule == 'three': hc = hc + .06 * np.random.default_rng([s.seed, 98, d]).random((len(m), 24))[None]; rk = hc.argsort(2).argsort(2)
        else: good = hc <= (1 - s.lim[m])[None, :, None]; rk = np.where(good, h[None, None], 100 + hc.argsort(2).argsort(2)).argsort(2).argsort(2)
        on = np.where(go[:, m][..., None], rk < ln[m][None, :, None], (h >= q['hab'][m][:, None])[None] & (h < (q['hab'][m] + ln[m])[:, None])[None]); L[:, 1] = (on * pw[m][None, :, None]).sum(1); return L.sum(1)


class Enough(RuleFleet): rule = 'enough'


CORE7 = ['ECHO', 'Chronos-2', 'Linear plug-in', 'Inverse optimisation', 'Neural plug-in', 'LightGBM']
SPEC = lambda f: [(r, .3, f) for r in REGIONS]


def damp_dev(): go('dev', SETS['dev'], ['Damped Chronos-2 0.3', 'Damped Chronos-2 0.5', 'Damped Chronos-2 0.1'])
def damp0(): go('main0', SETS['main0'], [os.environ['BEST']])
def damp1(): go('main1', SETS['main1'], [os.environ['BEST']])
def damp2(): go('main2', SETS['main2'], [os.environ['BEST']])
def hidden6(): go('x_hidden', [(r, k, 0) for r in REGIONS for k in (.1, .2, .3, .4)], [f'{n} hidden 6' for n in ('ECHO', 'Linear plug-in', 'Inverse optimisation', 'Neural plug-in', 'LightGBM')])
def hidden12(): go('x_hidden', [(r, k, 0) for r in REGIONS for k in (.1, .2, .3, .4)], [f'{n} hidden 12' for n in ('ECHO', 'Linear plug-in', 'Inverse optimisation', 'Neural plug-in', 'LightGBM')])
def hidden_c2(): go('x_hidden', [(r, k, 0) for r in REGIONS for k in (.1, .2, .3, .4)], ['Chronos-2 hidden 12'])
def rules(names=CORE7):
    for t, C in (('three', RuleFleet), ('enough', Enough)): go(f'x_rule_{t}', [(r, .3, 3000) for r in REGIONS], names, mk=lambda sp, C=C: Worlds(sp, fleets={3000: C(0, users=ev_sessions())}))


def stale_prep(a):
    def prep(W): W.history(); W.rival = (a, lambda d: W.Fref[:, d - 1])
    return prep


def missed(names=CORE7):
    for a in (.1, .3): go(f'x_missed{a}', R6, names, prep=stale_prep(a))


def seeds():
    for q in (1, 2): M[f'ECHO init {q}'] = (lambda q=q: ours(seed=q))
    go('main0', SETS['main0'], ['ECHO init 1', 'ECHO init 2'])


if __name__ == '__main__':
    for a in sys.argv[1:]: globals()[a]()
