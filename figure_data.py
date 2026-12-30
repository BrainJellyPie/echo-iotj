"""Collects the data of all figures from the stored runs -> figures/figure_data.npz. python figure_data.py
Keys: f2 two days of operation, f3 theory, f4 comparison, f5 households, f6 parts, f7 changed conditions, f8 consequences."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, worlds
from collect import *
from tables import AHEAD, correlations, flattening, js, npz
D = {}; T0, T1 = worlds.T0, worlds.T1; main = lambda n: load('main0', n); case = lambda o, r, k: [i for i, s in enumerate(o['spec']) if s[0] == r and np.isclose(s[1], k)][0]


def two_days(): o, e = main('Chronos-2'), main(EC); i = case(o, 'UK', .3); D.update(f2_Y_it=o['Y'][i], f2_F_it=o['F'][i], f2_Y_echo=e['Y'][i], f2_F_echo=e['F'][i], f2_base=worlds.load_base()['UK'][0][T0:T1], f2_day=108)


def theory():
    z, q, A = npz('theory/twelve/phase.npz'), npz('theory/crowd12_check.npz'), js('theory/agents.json'); D.update(f3_K=100 * z['UK_K'], f3_S=z['UK_S'], f3_amp=z['UK_amp'], f3_rho=z['UK_rho'], f3_agent_r=q['r'].ravel(), f3_agent_p=q['p'].ravel(), f3_r2=1 - ((q['r'] - q['p']) ** 2).mean() / ((q['r'] - q['r'].mean(0)) ** 2).mean())
    for r in ('UK', 'PT-1'): D.update({f'f3_{r}_K': 100 * np.array(A[r]['K']), f'f3_{r}_flip': np.array(A[r]['flip']), f'f3_{r}_eq': np.array(A[r]['honest']), f'f3_{r}_lineK': 100 * z[r + '_K'], f'f3_{r}_line': z[r + '_amp'][np.argmin(np.abs(z[r + '_S'] - 1))]})
    days, f = flattening()
    for m in ('ECHO', EC, DC, 'Chronos-2', 'Linear plug-in', 'iTransformer', 'LightGBM', 'Last week'): D['f3_flat_' + key(m)] = f(main(m)['Y'][:, days])
    N = [('previous day', 'Yesterday'), ('seven-day mean', 'Seven-day mean'), ('last week', 'Last week'), ('NLinear', 'NLinear'), ('iTransformer', 'iTransformer'), ('Chronos-2', 'Chronos-2'), ('ECHO', 'ECHO')]; D.update(f3_acf_names=np.array([a for a, _ in N]), f3_acf=np.stack([correlations(main(m), range(1, 17)) for _, m in N]))
    L = [('main0', npz('theory/solver.npz')['eig'][..., -1], 0)] + [(t, npz(f'{e}/ECHO_eig.npy'), k) for t, e, k in (('x_small', 'x_small', 0), ('rob_noise4.0', 'x_eig4', 1), ('rob_noise12.0', 'x_eig12', 1), ('x_phys', 'x_phys', 2))]       # curvature in the last 30 days
    D.update(f3_lam=np.concatenate([np.median(v, 1) for _, v, _ in L]), f3_gain2=np.concatenate([100 * (1 - err(load(t, EC)) / err(load(t, 'Chronos-2'))) for t, _, _ in L]), f3_kind=np.concatenate([np.full(len(v), k) for _, v, k in L]))


key = lambda m: {EC: 'ECHO + Chronos-2', DC: 'Damped Chronos-2', 'Damped updates': 'Damped iTransformer'}.get(m, m)


def comparison(): M = ['ECHO', EC] + ALTERNATIVES; S = sum([load(t, 'ECHO')['spec'] for t in MAIN], []); D.update(f4_err=np.stack([cases(MAIN, m)[0] for m in M], 1), f4_methods=np.array([key(m) for m in M]), f4_region=np.array([s[0] for s in S]), f4_share=np.array([s[1] for s in S]), f4_nobody2=daily(load('passive', 'Chronos-2')).mean())


def homes():
    z, J, m, Q = npz('realresponse.npz'), js('realresponse.json'), npz('monotone.npz'), js('monotone.json')
    D.update(f5_X=z['london|X'], f5_Y=z['london|Y'], f5_P=z['london|new days|Crowd layer'], f5_sig=z['iflex|sig'].astype('U8'), f5_w=z['iflex|w'], f5_iY=z['iflex|Y'], f5_iP=z['iflex|new signal|Crowd layer'], f5_iX=z['iflex|X'], f5_slope=m['london_slope'], f5_placebo=m['london_placebo'], f5_negative=Q['london']['negative'], f5_ceiling=Q['london']['ceiling'])
    D['f5_skill'] = np.array([J[f'london|new days|{q}']['skill'] for q in ('Crowd layer', 'LightGBM', 'Inverse optimisation', 'MLP response', 'Cross-price ridge', 'Hourly elasticity', 'Nearest signal')])


def parts():
    o = main('ECHO'); D.update(f6_share=share(o), f6_echo=err(o)); D.update({'f6_' + k: err(main(n)) for k, n in (('convexnet', 'convex net 0.04'), ('hourly', 'Inverse optimisation'), ('linear', 'Linear plug-in'), ('c2_classes', EC), ('c2_linear', LC), ('c2_neural', 'Neural Chronos-2 safe'))})
    for b in ('Chronos-2', 'Chronos-Bolt', 'iTransformer', 'GRU', 'NLinear', 'DLinear', 'TSMixer', 'TimeMixer', 'NBEATS'): D[f'f6_alone_{b}'], D[f'f6_with_{b}'] = err(main(b)), err(main('ECHO' if b == 'NLinear' else f'wrap {b}'))
    for n in ('no feed-in classes', 'no run blocks', 'no trust gate', 'uniform replay', 'no echo removal', 'unstructured response', 'yesterday response', 'no equilibrium', 'quiet only', 'K2', 'K4', 'K8', 'K24'): D[f'f6_abl_{n}'] = err(main(f'abl {n}'))
    r = torch.load(f'{HERE}/out/main0/ECHO.pt', weights_only=False).r; W = len(o['spec']); c = torch.zeros(W, 1, 9); c[..., 1] = 1                              # learned classes under a flat forecast, London, share 30%
    with torch.no_grad(): K, a, e, _, _ = r.parts(torch.ones(W, 1, 24), c, torch.full((W, 1, 14), .04), torch.ones(W, 1, 1)); j = case(o, 'UK', .3); D['f6_classes'] = ((torch.softmax(a, -1)[j, 0][:, :, None] * K[j]).sum(1) * e[j, 0][:, None] * r.sg[:, None]).numpy()


METHODS = ['LightGBM', 'Linear plug-in', 'Chronos-2', DC, EC, 'ECHO']
CONDITIONS = [('physically modeled devices', 'x_phys'), ('4× more sensitive', 'x_sharp0.25'), ('price cubic in load', 'rob_price'), ('price of net load', 'x_net'), ('one of three best hours', 'x_rule_three'), ('first acceptable hour', 'x_rule_enough'), ('normally distributed costs', 'x_rule_gauss'), ('4× less sensitive', 'rob_noise4.0'), ('12× less sensitive', 'rob_noise12.0'), ('400 devices', 'rob_fleet400'), ('100 devices', 'rob_fleet100'), ('trust unaffected by errors', 'rob_notrust'), ('anticipating forecasts', 'x_informed'), ('past forecasts by Chronos-2', 'x_histc2'), ('published 12 h earlier', 'x_hidden')]


def conditions():
    smooth = lambda v, k=9: np.array([v[max(0, i - k // 2):i + k // 2 + 1].mean() for i in range(len(v))]); at30 = lambda t, m: err(load(t, m))[np.isclose(share(load(t, m)), .3)].mean(); early = {'ECHO': 'ECHO early', EC: 'ECHO Chronos-2 early', 'Linear plug-in': 'Linear plug-in early'}; mean = lambda t, *n: next((daily(o).mean() for o in (load(t, x) for x in n) if o), np.nan)
    D['f7_world'] = np.array([a for a, _ in CONDITIONS])
    for m in METHODS:
        k = key(m); D[f'f7_growth_{k}'] = smooth(daily(load('rob_growth', m)).mean(0)); D[f'f7_mirror_{k}'] = smooth(daily(load('rob_mirror', early.get(m, m))).mean(0)); b = at30('main0', m)
        if m != EC: D[f'f7_rival_{k}'] = np.array([np.mean([at30(t, m) for t in ('main1', 'main2')])] + [mean(f'x_second{a}', 'ECHO two signals' if m == 'ECHO' else m) for a in (.25, .5, .75)])
        D[f'f7_missed_{k}'] = np.array([b] + [mean(f'x_missed{a}', m) for a in (.1, .3)]); D[f'f7_logs_{k}'] = np.full(4, b) if m in ('Chronos-2', DC) else np.array([mean(f'rob_logs{n}', m) for n in (60, 120, 240)] + [b])
        D[f'f7_world_{k}'] = np.array([mean(t, *(('net ' + m, m) if t == 'x_net' else (AHEAD.get(m, m),) if t == 'x_hidden' else (m,))) for _, t in CONDITIONS])
    D['f7_mirror_noearly'] = smooth(daily(load('rob_mirror', 'ECHO')).mean(0))


def consequences():
    c = npz('coordinate.npz'); days, kap = c['days'], c['kap']; K = lambda v: by_share(v.mean(1), kap); q = np.concatenate([np.linspace(.5, .99, 80), np.linspace(.9905, .9998, 60)]); J = js('outcomes_main0.json')['data']; D['f8_q'] = q
    def shape(k, y): m = y.mean(-1); D[f'f8_par_{k}'], D[f'f8_ramp_{k}'] = K(y.max(-1) / m), K(100 * np.abs(np.diff(y, axis=-1)).max(-1) / m)
    for m in METHODS + ['iTransformer']: o = main(m); s = share(o); r = 100 * (o['Y'] - o['F']) / o['Y'].mean(2, keepdims=True); k = key(m); D[f'f8_exceed_{k}'] = np.quantile(r[s >= .299].ravel(), q); D[f'f8_reserve_{k}'] = np.array([np.quantile(r[np.isclose(s, a)].ravel(), .99) for a in SHARES]); D[f'f8_cost_{k}'] = 100 * (np.array(J[m]).mean(0) - 1); shape(k, o['Y'][:, days])
    shape('habit', c['habit']); shape('central', c['central']); i, j = case(main('ECHO'), 'UK', .4), int(np.argmin(np.abs(days - 84))); D.update(f8_dayindex=days[j], f8_day_baseline=c['base'][i][j], f8_day_habit=c['habit'][i][j], f8_day_central=c['central'][i][j], **{f'f8_day_{m}': main(m)['Y'][i, days[j]] for m in ('ECHO', 'Chronos-2')})


if __name__ == '__main__':
    for f in (two_days, theory, comparison, homes, parts, conditions, consequences): f(); print(f.__name__, 'collected', flush=True)
    os.makedirs(HERE + '/figures', exist_ok=True); np.savez_compressed(HERE + '/figures/figure_data.npz', **D)
