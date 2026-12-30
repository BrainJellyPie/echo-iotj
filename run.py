"""python run.py TAG WORLDSET method[,method...]   one npz per method in out/TAG; finished methods are skipped
WORLDSET is a key of SETS below; example: python run.py quick quick ECHO"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
torch.set_num_threads(int(os.environ.get('NT', 1)))
from worlds import *; from methods import *; import models as MM
HERE = os.path.dirname(os.path.abspath(__file__))
SH = (.1, .2, .3, .4)
SETS = dict(
    dev=[(r, k, 100) for r in ('PT-1', 'PT-2', 'PT-3') for k in SH],
    quick=[('PT-1', .3, 0)],                               # one case for a first test
    main0=[(r, k, 0) for r in REGIONS for k in SH], main1=[(r, k, 1) for r in REGIONS for k in SH], main2=[(r, k, 2) for r in REGIONS for k in SH],
    passive=[(r, 0., 0) for r in REGIONS])

M = {'Yesterday': Yesterday, 'Last week': LastWeek, 'LightGBM': LGBM,
     **{n: (lambda c=c: Net(c)) for n, c in BACKBONES.items()},
     'Chronos-Bolt': lambda: Chronos(), 'Chronos-2': lambda: Chronos('amazon/chronos-2', ctx=1008),
     'Damped updates': lambda: Damped(ITransformer), 'PerfGD': lambda: PerfGD(ITransformer), 'FPS': FPS,
     'Linear plug-in': LinearPlugin, 'Neural plug-in': NeuralPlugin, 'Neural risk minimisation': lambda: NeuralPlugin('minimise'),
     'Inverse optimisation': lambda: EchoMethod(crowd=HourlyResponse, solver='iterate'),
     'ECHO': EchoMethod}


from functools import partial
# settings selected with the three Portuguese groups and device population 100 (tag dev), which is not used in the evaluation

N = NLinear


def ours(**k): return EchoMethod(**{**dict(base=N, mix=.5, steps=1200), **k})


M['ECHO'] = ours
FEW = dict(steps=500)                                      # selected in the same way among 500, 1500 and 4000 steps
for b in ('NLinear', 'DLinear', 'TSMixer', 'NBEATS', 'GRU', 'TimeMixer', 'iTransformer'): M[b] = (lambda c=BACKBONES[b]: Net(c, **FEW))
M['PatchTST'] = lambda: Net(PatchTST, **FEW); M['ModernTCN'] = lambda: Net(ModernTCN, **FEW); M['FPS'] = lambda: FPS(500)
M['Damped updates'] = lambda: Damped(ITransformer, a=.3, **FEW); M['PerfGD'] = lambda: PerfGD(ITransformer, eta=.1, lam=3., **FEW)
M['wrap Chronos-Bolt'] = lambda: EchoFoundation(base=N, mix=.5, steps=1200)
M['wrap Chronos-2'] = lambda: EchoFoundation('amazon/chronos-2', base=N, mix=.5, steps=1200)
M['Neural plug-in'] = lambda: NeuralPlugin(steps=400); M['Neural risk minimisation'] = lambda: NeuralPlugin('minimise', steps=400)
M['Inverse optimisation'] = lambda: EchoMethod(base=N, crowd=HourlyResponse, solver='iterate')
ABL = {'abl no equilibrium': lambda: ours(solver='none'), 'abl yesterday response': lambda: ours(solver='last'), 'abl quiet only': lambda: ours(solver='quiet'), 'abl no echo removal': lambda: ours(clean=False), 'abl no trust gate': lambda: ours(gate=False),
       'abl no run blocks': lambda: ours(block=False), 'abl no feed-in classes': lambda: ours(supply=0), 'abl unstructured response': lambda: ours(crowd=MLPResponse, solver='iterate'), 'abl uniform replay': lambda: ours(mix=0.),
       'abl K2': lambda: ours(K=2, supply=1), 'abl K4': lambda: ours(K=4, supply=1), 'abl K8': lambda: ours(K=8, supply=2), 'abl K24': lambda: ours(K=24, supply=6)}
M.update(ABL)
M.update({f'wrap {b}': (lambda c=c: ours(base=c)) for b, c in BACKBONES.items()})
TUNE = {**{f't lin {l}': (lambda l=l: LinearPlugin(l)) for l in (.1, .3, 1., 3., 10., 30.)}, **{f't npl {q}': (lambda q=q: NeuralPlugin(steps=q)) for q in (400, 1000, 2000, 4000)},
        **{f't damp {b} {a}': (lambda a=a, b=b: Damped(BACKBONES[b], a=a)) for a in (.1, .3, .5) for b in ('NLinear', 'TSMixer')}, **{f't pgd {b} {e} {l}': (lambda e=e, l=l, b=b: PerfGD(BACKBONES[b], eta=e, lam=l)) for e in (.03, .1, .3) for l in (.3, 3.) for b in ('NLinear',)},
        **{f't {b} {q}': (lambda b=b, q=q: Net(BACKBONES[b], steps=q)) for b in BACKBONES for q in (500, 1500, 4000)}, 't io n': lambda: EchoMethod(base=N, crowd=HourlyResponse, solver='iterate'), 't io mix': lambda: EchoMethod(base=N, crowd=HourlyResponse, solver='iterate', mix=.5),
        **{f't damp iTransformer {a}': (lambda a=a: Damped(ITransformer, a=a)) for a in (.1, .3)}, 't pgd iTransformer 0.1 3.0': lambda: PerfGD(ITransformer, eta=.1, lam=3.), 't FPS 500': lambda: FPS(500), 't FPS 1500': lambda: FPS(1500),
        **{f'n {a}': (lambda k=k: EchoMethod(base=N, **k)) for a, k in {'base': {}, 'K6': dict(K=6, supply=2), 'K20': dict(K=20, supply=4), 'lr1': dict(lr_r=1e-2), 'lr4': dict(lr_r=4e-2), 'L5': dict(L=5), '4000': dict(steps=4000), 'again500': dict(again=500), 'mix': dict(mix=.5)}.items()}, 'n blend': EchoMethod,
        'n K20 mix': lambda: ours(K=20, supply=4), 'n mix 1200': lambda: ours(steps=1200), 'n mix wd': lambda: ours(wd=1e-2), 'n mix K20 1200': lambda: ours(K=20, supply=4, steps=1200)}
M.update(TUNE)


def run(tag, wset, names, methods=M, prep=None, save=(), mk=None, **kw):
    os.makedirs(f'{HERE}/out/{tag}', exist_ok=True); W = None
    for n in names:
        p = f'{HERE}/out/{tag}/{n}.npz'
        if os.path.exists(p): continue
        if W is None:
            W = (mk or Worlds)(SETS[wset] if isinstance(wset, str) else wset); W.history() if prep is None else prep(W)
        W.reset(); o = loop(W, methods[n](), keep=n in save, **kw); m = metrics(o['F'], o['Y'], None, 0, o['F'].shape[1])
        np.savez_compressed(p, F=o['F'].astype('float32'), Y=o['Y'].astype('float32'), trust=o['trust'].astype('float32'), sec=o['sec'], spec=np.array([f'{a}|{b}|{c}' for a, b, c in W.spec]))
        if n in save: torch.save(o['state'], f'{HERE}/out/{tag}/{n}.pt')
        e = m['nmae'].mean(1); k = W.kap; print(f"{tag:8s} {n:28s} nmae {e.mean():6.3f} | " + ' '.join(f'{e[k == q].mean():6.2f}' for q in sorted(set(k))) + f" | trust {o['trust'].mean():.2f} {o['sec']:.0f}s", flush=True)


if __name__ == '__main__': run(sys.argv[1], sys.argv[2], sys.argv[3].split(','), save=('ECHO', 'Neural plug-in') if sys.argv[1] == 'main0' else ())
