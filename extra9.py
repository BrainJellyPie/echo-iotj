"""Linear response with the pretrained forecaster in all cases, physically modeled devices at all shares, sharper devices, informed historical forecasts, damping by weekday. python extra9.py JOB"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extra8 import *
import extra3
L2 = 'Linear plug-in Chronos-2'; EC, DC = 'wrap Chronos-2', 'Damped Chronos-2 0.3'


class DampedWeekday(Chronos):
    """damping relative to the forecast published for the same weekday"""
    def __init__(s, a, **k): super().__init__('amazon/chronos-2', ctx=1008, **k); s.a = a
    def predict(s, st, D, d): return s.a * super().predict(st, D, d) + (1 - s.a) * D.F[:, d - 7].numpy()


for a in (.3, .5): M[f'Damped weekday Chronos-2 {a}'] = (lambda a=a: DampedWeekday(a))


class FreeFoundation(EchoFoundation):
    """unconstrained neural response, pretrained forecaster on the history without this response, fixed point by damped iteration"""
    @torch.no_grad()
    def predict(s, st, D, d):
        i = torch.arange(d - s.days, d); q = D.Y[:, i] - st.r(D.F[:, i], D.C[:, i], D.e(i), D.level(i)); z = D.z([d]); g = s.fm.run(q.flatten(1))[:, None]; f = g.clone()
        for _ in range(300): f = f + .3 * (g + st.r(f, z['c'], z['e'], z['m']) - f)
        return f[:, 0].numpy()


M['Neural Chronos-2'] = lambda: FreeFoundation('amazon/chronos-2', base=N, mix=.5, steps=1200, crowd=MLPResponse, solver='iterate')
SPP = [(r, k, 0) for r in REGIONS for k in (.1, .2, .4)]


def lin1(): go('main1', SETS['main1'], [L2])
def lin2(): go('main2', SETS['main2'], [L2])
def neural_c2(): go('main0', SETS['main0'], ['Neural Chronos-2'])
def phys_a(): go('x_physall', SPP, ['ECHO', EC, 'Linear plug-in', 'Neural plug-in', 'Inverse optimisation'], mk=PhysWorlds)
def phys_b(): go('x_physall', SPP, [DC, 'Chronos-2', 'LightGBM'], mk=PhysWorlds)
def phys_c(): go('x_physall', SPP, [L2], mk=PhysWorlds); go('x_phys', [(r, .3, 0) for r in REGIONS], [L2], mk=PhysWorlds)
SIX = ['ECHO', EC, DC, 'Chronos-2', 'Linear plug-in', L2, 'LightGBM']
def sharp(q=.25): go(f'x_sharp{q}', [(r, .3, 2000) for r in REGIONS], SIX, mk=lambda sp: Worlds(sp, fleets={2000: Fleet(0, users=ev_sessions(), noise_scale=q)}))


def informed(W, part=.5, jitter=.04, seed=0):
    """historical forecasts of an operator who knows a part of the deviation of the non-responsive load from the simple forecast in advance (weather, experience)"""
    r = np.random.default_rng(500 + seed); W.reset(); F, Y = np.zeros((W.W, T1, 24)), np.zeros((W.W, T1, 24)); W.tr = np.zeros((W.W, T1)); B = W.B
    for d in range(T0):
        if d < 8: f = B[:, 0] * (1 + W.kap[:, None])
        else: c = lambda Z: [Z[:, d - 1], Z[:, d - 7], .5 * (Z[:, d - 1] + Z[:, d - 7]), Z[:, d - 7:d].mean(1)]; k = r.integers(4); f = c(Y)[k] + part * (B[:, d] - c(B)[k])
        if jitter: f = f * (1 + jitter * np.stack([np.convolve(r.standard_normal(30), np.ones(4) / 2, 'same')[3:27] for _ in range(W.W)]))
        F[:, d] = f; W.tr[:, d] = W.trust; Y[:, d] = W.step(d, f)
    W.state0 = W.trust.copy(); W.F0, W.Y0 = F, Y; W.Yref = Y


def by_chronos(W):
    """historical forecasts published by the pretrained forecaster itself, without any random variation"""
    fm = Chronos('amazon/chronos-2', ctx=1008); r = np.random.default_rng(500); W.reset(); F, Y = np.zeros((W.W, T1, 24)), np.zeros((W.W, T1, 24)); W.tr = np.zeros((W.W, T1))
    for d in range(T0):
        if d < 8: f = W.B[:, 0] * (1 + W.kap[:, None])
        elif d < 42: f = Y[:, d - 7:d].mean(1)
        else: f = fm.run(torch.as_tensor(Y[:, max(0, d - 42):d], dtype=torch.float32).flatten(1)).numpy().astype(float)
        F[:, d] = f; W.tr[:, d] = W.trust; Y[:, d] = W.step(d, f)
    W.state0 = W.trust.copy(); W.F0, W.Y0 = F, Y; W.Yref = Y


def hist_informed(): go('x_informed', [(r, .3, 0) for r in REGIONS], SIX, prep=informed)
def hist_chronos(): go('x_histc2', [(r, .3, 0) for r in REGIONS], SIX, prep=by_chronos)
def damp_week(): go('dev', SETS['dev'], ['Damped weekday Chronos-2 0.3', 'Damped weekday Chronos-2 0.5'])
def fewer():
    for b in ('NLinear', 'DLinear', 'TSMixer', 'NBEATS', 'GRU', 'TimeMixer', 'iTransformer'): M[f't {b} 200'] = (lambda c=BACKBONES[b]: Net(c, steps=200))
    M['t PatchTST 200'] = lambda: Net(PatchTST, steps=200); M['t ModernTCN 200'] = lambda: Net(ModernTCN, steps=200); go('dev', SETS['dev'], [f't {b} 200' for b in ('NLinear', 'iTransformer', 'GRU', 'ModernTCN', 'TSMixer', 'NBEATS', 'DLinear', 'TimeMixer', 'PatchTST')])


if __name__ == '__main__':
    for a in sys.argv[1:]: t = time.time(); globals()[a](); print(a, 'finished', round(time.time() - t), 's', flush=True)
