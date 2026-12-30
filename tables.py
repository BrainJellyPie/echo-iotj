"""All result tables of the article and the supplement from the stored closed loops -> tables/*.tex (rows) and tables/text_values.txt (values in the text).
python tables.py [NAME ...]   without an argument all tables are written; a table whose runs are missing is reported and skipped"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect import *
OUT = HERE + '/tables'; TAKES = {DC, 'Damped updates', 'Linear plug-in', 'Inverse optimisation', 'Neural plug-in', 'PerfGD', 'FPS'}      # methods that take the response into account
PHYS, SIX = ('x_physall', 'x_phys'), ['Chronos-2', DC, 'LightGBM', 'Linear plug-in', 'Neural plug-in', 'Inverse optimisation']
AHEAD = {**{m: m + ' hidden 12' for m in ('ECHO', 'LightGBM', 'Linear plug-in', 'Neural plug-in', 'Inverse optimisation')}, EC: 'ECHO Chronos-2 ahead', DC: 'Damped Chronos-2 ahead', 'Chronos-2': 'Chronos-2 ahead', LC: 'Linear Chronos-2 ahead'}
COLS = ['ECHO', EC, DC, 'Chronos-2', 'Linear plug-in', 'Inverse optimisation', 'Neural plug-in', 'LightGBM']
nm = lambda m: ('\\quad with linear response$^\\ddagger$' if m == LC else show(m)) + ('$^\\dagger$' if m in TAKES else ''); minus = lambda x, d=1: f'{round(float(x), d) + 0.:.{d}f}'.replace('-', '$-$'); variance = lambda Y: Y.var(-1)
npz = lambda f: np.load(f'{HERE}/out/{f}', allow_pickle=True); js = lambda f: json.load(open(f'{HERE}/out/{f}'))


def write(name, rows): os.makedirs(OUT, exist_ok=True); open(f'{OUT}/{name}.tex', 'w').write('\n'.join(rows) + '\n'); print(f'--- {name}', *rows, sep='\n')


def reduction(a, e, g):
    """decrease of the mean error from e to a in percent, with the 95% interval from resampling the customer groups"""
    r = sorted(set(g)); A, B = [np.array([x[g == q].mean() for q in r]) for x in (a, e)]; i = np.random.default_rng(0).integers(0, len(r), (10000, len(r))); return 100 * (1 - a.mean() / e.mean()), *np.quantile(100 * (1 - A[i].mean(1) / B[i].mean(1)), (.025, .975))


def block(tags, methods, names=lambda m: m):
    G = {m: cases(tags, names(m)) for m in methods}; a = G[EC][0]; V = {m: np.r_[by_share(e, s), e.mean()] for m, (e, s, _) in G.items()}; lo = np.min(list(V.values()), 0); f = lambda z: f'{abs(z):.0f}' if round(z) == 0 else minus(z, 0); L = []
    for m, (e, _, g) in G.items(): x = reduction(a, e, g); L.append(f'{nm(m)} & ' + ' & '.join(f'\\textbf{{{q:.2f}}}' if q == l else f'{q:.2f}' for q, l in zip(V[m], lo)) + ' & ' + ('' if m == EC else f'{f(x[0])} [{f(x[1])}, {f(x[2])}]') + ' \\\\')
    return L


def ranking(): return sorted(ALTERNATIVES, key=lambda m: cases(MAIN, m)[0].mean())


def table_main():
    """Table III and, with all alternatives, Table S-IV"""
    M = {m: cases(MAIN, m) for m in ['ECHO', EC] + ALTERNATIVES}; s, g = M[EC][1:]; best = np.min([M[m][0] for m in ALTERNATIVES], 0); x = reduction(M[EC][0], best, g); last = 'Best alternative & ' + ' & '.join(f'{v:.2f}' for v in np.r_[by_share(best, s), best.mean()]) + f' & {x[0]:.0f} [{x[1]:.0f}, {x[2]:.0f}] \\\\'
    write('main', block(MAIN, ['ECHO', EC, LC, DC, 'Chronos-2', 'Damped updates', 'Linear plug-in', 'Inverse optimisation', 'Neural plug-in', 'LightGBM', 'iTransformer']) + [last, '\\midrule'] + block(PHYS, ['ECHO', EC, LC, DC, 'Chronos-2', 'Linear plug-in']) + ['\\midrule'] + block(('x_hidden',), ['ECHO', EC, LC, DC, 'Chronos-2', 'Linear plug-in'], AHEAD.get))
    write('s_share', block(MAIN, ['ECHO', EC] + ranking()) + [last]); write('s_phys', block(PHYS, ['ECHO', EC, LC, DC, 'Chronos-2', 'Linear plug-in', 'Neural plug-in', 'Inverse optimisation', 'LightGBM']))


def table_region():
    """Tables S-V and S-VI"""
    L, K = [], []
    for m in ['ECHO', EC] + ranking():
        e, _, g = cases(MAIN, m); v = [e[g == r].mean() for r in REGIONS]; L.append(f'{nm(m)} & ' + ' & '.join(f'{x:.2f}' for x in v + [np.mean(v[3:])]) + ' \\\\')
        q = [stats(load(t, m)) for t in MAIN]; q = {k: np.mean([x[k] for x in q]) for k in ('nrmse', 'peak', 'par', 'ramp', 'trust')}; K.append(f"{nm(m)} & {q['nrmse']:.2f} & {q['peak']:.2f} & {q['par']:.2f} & {q['ramp']:.1f} & {q['trust']:.2f} \\\\")
    write('s_region', L); write('s_other', K)


def table_parts():
    """Tables S-VII and S-VIII"""
    e = err(load('main0', 'ECHO')); L = []
    for t, n in PARTS:
        if n is None: L.append('\\midrule'); continue
        v = err(load('main0', n)); L.append(f'{t} & {v.mean():.2f} & {minus(100 * (v.mean() / e.mean() - 1))} & {(v > e).sum()} \\\\')
    write('s_parts', L); L = []
    for m in ('Chronos-2', 'Chronos-Bolt', 'iTransformer', 'GRU', 'NLinear', 'DLinear', 'TSMixer', 'TimeMixer', 'NBEATS'): a, b = err(load('main0', m)).mean(), err(load('main0', 'ECHO' if m == 'NLinear' else 'wrap ' + m)).mean(); L.append(f'{show(m)} & {a:.2f} & {b:.2f} & {100 * (1 - b / a):.0f} \\\\')
    write('s_wrap', L)


PARTS = [("Previous day's response", 'abl yesterday response'), ('One correction step', 'abl no equilibrium'), ('Response ignored', 'abl quiet only'), ('No returned energy', 'abl no feed-in classes'), ('Only single hours', 'abl no run blocks'), ('Fixed share of followers', 'abl no trust gate'), ('Response left in past loads', 'abl no echo removal'), ('Equal weight of all days', 'abl uniform replay'), ('', None),
         ('Inverse optimization', 'Inverse optimisation'), ('Linear response', 'Linear plug-in'), ('Convex network', 'convex net 0.04'), ('Neural network', 'abl unstructured response'), ('', None), ('2 classes', 'abl K2'), ('4 classes', 'abl K4'), ('8 classes', 'abl K8'), ('24 classes', 'abl K24')]


def table_conditions():
    """Table S-X"""
    def mean(tag, n): o = load(tag, n); return None if o is None else daily(o).mean()
    def at30(m): o = load('main0', m); return err(o)[np.isclose(share(o), .3)].mean()
    base = {m: at30(m) for m in COLS}; same = {m: base[m] for m in (DC, 'Chronos-2')}; row = lambda t, tag, f=lambda m: m, **k: (t, {**{m: mean(tag, f(m)) for m in COLS}, **k})
    R = [('Main comparison, share 30\\%, first population', base), row('Share grows from 5\\% to 40\\%', 'rob_growth'), row('Devices replaced on day 91, monthly updates only', 'rob_mirror'),
         row('Devices replaced on day 91, early updates', 'rob_mirror', lambda m: {'ECHO': 'ECHO early', EC: 'ECHO Chronos-2 early', DC: DC, 'Chronos-2': 'Chronos-2'}.get(m, m + ' early'))]
    R += [row(f'{100 * a:.0f}\\% read a second provider', f'x_second{a}', lambda m: 'ECHO two signals' if m == 'ECHO' else m) for a in (.25, .5, .75)] + [row(f'{100 * a:.0f}\\% miss the forecast of the day', f'x_missed{a}') for a in (.1, .3)]
    R += [row(t, g) for t, g in (('Physically modeled devices', 'x_phys'), ('Devices 4 times more sensitive', 'x_sharp0.25'), ('Responsive shares of 2 and 5\\%', 'x_small'), ('Price rises with the cube of the load', 'rob_price'))]
    R += [('Price of the load net of wind and solar', {m: mean('x_net', 'net ' + m) or mean('x_net', m) for m in COLS})]
    R += [row(t, g) for t, g in (('One of the three best hours at random', 'x_rule_three'), ('First hour below a personal limit', 'x_rule_enough'), ('Normally distributed individual costs', 'x_rule_gauss'), ('Devices 4 times less sensitive', 'rob_noise4.0'), ('Devices 12 times less sensitive', 'rob_noise12.0'), ('400 devices', 'rob_fleet400'), ('100 devices', 'rob_fleet100'), ('Trust does not depend on past errors', 'rob_notrust'))]
    R += [row('Publication 12 hours earlier, all shares', 'x_hidden', AHEAD.get)] + [row(f'{n} days of historical data', f'rob_logs{n}', **same) for n in (60, 120, 240)] + [row(t, f'rob_refit{n}', **same) for n, t in ((7, 'Update interval of 7 days'), (90, 'Update interval of 90 days'), (0, 'Without updates'))]
    R += [row(t, g) for t, g in (('Historical forecasts by Chronos-2$^*$', 'x_histc2'), ('Historical forecasts that anticipate deviations', 'x_informed'), ('Historical forecasts of last week', 'rob_var_week_0.04'), ('Historical forecasts of last week$^*$', 'rob_var_week_0.0'), ('Historical forecasts of the previous day', 'rob_var_yesterday_0.04'), ('Historical forecasts of the previous day$^*$', 'rob_var_yesterday_0.0'))]
    L = []
    for t, v in R: lo = min(x for x in v.values() if x is not None); L.append(t + ' & ' + ' & '.join('-' if v[m] is None else f'\\textbf{{{v[m]:.2f}}}' if v[m] == lo else f'{v[m]:.2f}' for m in COLS) + ' \\\\')
    write('s_cond', L)


def table_homes():
    """Table S-XI"""
    J = js('realresponse.json'); q = lambda m, k: J[f'{k}|{m}']['skill']; f = lambda x: f'${x:.1f}$' if x < 0 else f'{x:.1f}'
    write('s_homes', [f'{t} & ' + ' & '.join(f(q(m, k)) for k in ('london|new days', 'iflex|new signal', 'iflex|new shape')) + ' \\\\' for t, m in (('ECHO', 'Crowd layer'), ('LightGBM', 'LightGBM'), ('Inverse optimization', 'Inverse optimisation'), ('Neural network', 'MLP response'), ('Cross-price regression', 'Cross-price ridge'), ('Hourly elasticity', 'Hourly elasticity'), ('Similar past signals', 'Nearest signal'), ('One elasticity', 'One elasticity'), ('Mean of past events', 'Mean of past events'))])


def reserve(o, base=None): r = 100 * (o['Y'] - o['F']) / (o['Y'] if base is None else base).mean(2, keepdims=True); return [np.quantile(r[np.isclose(share(o), k)], .99) for k in SHARES]


def table_value():
    """Table S-XII"""
    J = js('outcomes_main0.json')['data']; write('s_value', [f'{nm(m)} & ' + ' & '.join(f'{x:.1f}' for x in reserve(load('main0', m))) + ' & ' + ' & '.join(minus(x) for x in 100 * (np.array(J[m]).mean(0)[:3] - 1)) + ' \\\\' for m in ['ECHO', EC] + ranking()])


def correlations(o, lags):
    """correlation of the signed errors of each day with those of later days, after the mean error of each hour has been subtracted"""
    e = (o['Y'] - o['F']) / o['Y'].mean(2, keepdims=True); e = e - e.mean(1, keepdims=True); e = e[np.isclose(share(o), .4)]
    return np.array([np.mean([(a[l:] * a[:len(a) - l]).sum() / np.sqrt((a[l:] ** 2).sum() * (a[:len(a) - l] ** 2).sum()) for a in e]) for l in lags])


def table_period():
    """Table S-XIII"""
    write('s_period', [f'{show(m)} & ' + ' & '.join(minus(x, 2) for x in correlations(load('main0', m), (1, 2, 7, 8, 14))) + ' \\\\' for m in ('Yesterday', 'Seven-day mean', 'Last week', 'NLinear', 'iTransformer', 'Chronos-2', 'Damped updates', DC, 'ECHO', EC)])


def flattening():
    """decrease of the within-day variance in percent of the decrease that the coordinator reaches, by responsive share"""
    c = npz('coordinate.npz'); K = lambda Y: by_share(variance(Y).mean(1), c['kap']); h, b = K(c['habit']), K(c['central']); return c['days'], lambda Y: 100 * (h - K(Y)) / (h - b)


def table_flattening():
    """Tables II and S-XIV"""
    days, f = flattening(); F = {m: f(load('main0', m)['Y'][:, days]) for m in ['ECHO', EC] + ALTERNATIVES}; p = npz('protocol.npz'); n = by_share(p['participants'].mean(1), p['kap']); L = []; q = lambda x: f'{int(round(x, -1 if x < 1000 else -2)):,}'
    for i, r in enumerate(p['rounds']):
        if r not in (1, 3, 5, 10): continue
        G = np.array([f(p['Y'][j, i].astype(float)) for j in range(len(p['rho']))]); a = G.argmax(0); s = p['rho'][a] * n * r; L.append(f'{r} round{"s" if r > 1 else ""} of exchange & {r} & {q(s.min())}' + ('' if q(s.min()) == q(s.max()) else f'--{q(s.max())}') + ' & ' + ' & '.join(f'{x:.1f}' for x in G.max(0)) + ' \\\\')
    write('protocol', L + [f'{nm(m)} & 1 & none & ' + ' & '.join(f'{x:.1f}' for x in F[m]) + ' \\\\' for m in (DC, 'ECHO', EC)]); write('s_flat', [f'{nm(m)} & ' + ' & '.join(f'{x:.1f}' for x in F[m]) + ' \\\\' for m in ['ECHO', EC] + sorted(ALTERNATIVES, key=lambda m: -F[m].mean())])


def table_more():
    """Table S-XV; the first two blocks need the prepared loads"""
    import worlds; B = worlds.load_base(); base = lambda o: np.stack([B[r][0][worlds.T0:worlds.T1] for r, _, _ in o['spec']]); row = lambda m, v: f'{show(m)} & ' + ' & '.join(f'{x:.1f}' for x in v) + ' \\\\'; L = []
    for m in ('ECHO', EC, DC, 'Chronos-2'): O = [load(t, m) for t in MAIN]; L.append(row(m, by_share(np.concatenate([(100 * np.abs(o['F'] - o['Y']).mean(2) / base(o).mean(2)).mean(1) for o in O]), np.concatenate([share(o) for o in O]))))
    L += ['\\midrule'] + [row(m, reserve(load('main0', m), base(load('main0', m)))) for m in ('ECHO', DC)] + ['\\midrule'] + [row(m, reserve(load('x_hidden', AHEAD[m]))) for m in (EC, DC)]; z = npz('theory/solver.npz'); write('s_more', L + ['\\midrule', row('ECHO', [np.median(z['eig'][np.isclose(z['kap'], k)][..., -1]) for k in SHARES])])


def table_classes():
    """Table S-XVI"""
    J = {a: 100 * b for a, b, _ in js('theory/expressive.json')}; write('s_classes', ['Response model & ' + ' & '.join(f'{J[str(k)]:.1f}' for k in (1, 2, 4, 8, 12, 16, 24, 32)) + ' \\\\', f"only single hours, 24 classes & {J['no blocks']:.1f} \\\\", f"no returned energy, 24 classes & {J['no supply']:.1f} \\\\"])


def table_margin():
    """Table S-XVII"""
    L = []
    for t, tags, alt, f in (('Main comparison', MAIN, ALTERNATIVES, lambda m: m), ('Physically modeled devices', PHYS, SIX, lambda m: m), ('Publication 12 hours earlier', ('x_hidden',), SIX, AHEAD.get)):
        b = np.min([cases(tags, f(m))[0] for m in alt], 0); L.append(f'\\emph{{{t}, {len(alt)} alternatives}} \\\\')
        for m in ('ECHO', EC): e = cases(tags, f(m))[0]; x = 100 * (1 - e / b); g = lambda v: f'${v:.1f}$' if v < 0 else f'{v:.1f}'; L.append(f'{show(m)} & {(e < b).sum()} of {len(e)} & {g(x.min())} & {g(np.median(x))} \\\\')
    write('s_margin', L)


def text_values():
    """values that the text of the article and the supplement gives outside the tables"""
    L = []; say = lambda *a: L.append(' '.join(str(x) for x in a)); E = lambda t, m: err(load(t, m)); r2 = lambda x: round(float(x), 2)
    say('mean error by device population, ECHO:', [r2(E(t, 'ECHO').mean()) for t in MAIN], ' further initializations:', [r2(E('main0', f'ECHO init {i}').mean()) for i in (1, 2)])
    D = np.concatenate([daily(load(t, 'ECHO')) for t in MAIN]); say('mean error of ECHO in periods of 30 days:', [r2(D[:, a:a + 30].mean()) for a in range(0, 180, 30)])
    say('without responsive devices:', {m: r2(E('passive', m).mean()) for m in ('Chronos-2', 'Chronos-Bolt', 'NLinear', 'iTransformer', 'LightGBM')}, ' reserve of Chronos-2:', r2(np.quantile(100 * (lambda o: (o['Y'] - o['F']) / o['Y'].mean(2, keepdims=True))(load('passive', 'Chronos-2')), .99)))
    say('damping weights 0.2, 0.3, 0.5, first population:', [r2(E('main0', f'Damped Chronos-2 {a}').mean()) for a in (.2, .3, .5)], ' Portuguese groups:', [r2(E('dev', f'Damped Chronos-2 {a}').mean()) for a in (.1, .15, .2, .3, .5)], ' by weekday, 0.3 and 0.5:', [r2(E('dev', f'Damped weekday Chronos-2 {a}').mean()) for a in (.3, .5)])
    say('networks with 200 steps, Portuguese groups:', {b: r2(E('dev', f't {b} 200').mean()) for b in ('NLinear', 'iTransformer', 'GRU', 'ModernTCN', 'TSMixer', 'NBEATS', 'DLinear', 'TimeMixer', 'PatchTST')})
    o = load('main0', 'Chronos-2'); s = np.isclose(share(o), .3); say('six cases with a share of 30%: Chronos-2 with the published forecast as input', r2(E('x_cov', 'Chronos-2 covariate').mean()), {show(m): r2(E('main0', m)[s].mean()) for m in ('Chronos-2', DC, EC)}, 'median remaining difference, percent', r2(100 * np.median(npz('cov_gap.npy'))))
    say('pretrained forecaster with linear and neural response, 24 cases:', r2(E('main0', LC).mean()), r2(E('main0', 'Neural Chronos-2 safe').mean()), ' Chronos-Bolt with 42 days:', r2(E('main0', 'Chronos-Bolt 42').mean()))
    say('neural response, damped iteration and gradient descent on the predicted error, by device population:', [(r2(E(t, 'Neural plug-in').mean()), r2(E(t, 'Neural risk minimisation').mean())) for t in MAIN])
    import worlds; B = worlds.load_base(); o = load('main0', 'ECHO terms'); q = np.stack([B[g][0][worlds.T0:worlds.T1] for g in region(o)]); R = npz('terms_main0.npy').astype(float); m = o['Y'].mean(2, keepdims=True); mae = lambda x: r2(100 * np.abs(x / m).mean())
    say('errors of the two estimates of ECHO, mean absolute value in percent of the load: non-responsive load', mae(o['F'] - R - q), 'response', mae(R - (o['Y'] - q)), 'sum', mae(o['F'] - o['Y']))
    g = npz('neural_c2_gap.npz'); say('days on which the iteration of the neural response diverged, by case:', g['div'].sum(1).tolist())
    for n in ('ECHO', 'ECHO early', 'ECHO Chronos-2 early', DC, 'Chronos-2'): d = daily(load('rob_mirror', n)); say(f'replacement on day 91, {n}: days 1-90, 91-120, 121-150', [r2(d[:, a:b].mean()) for a, b in ((0, 90), (90, 120), (120, 150))])
    for a in (.25, .5, .75): say(f'second provider, share {a}, ECHO without its forecast:', r2(E(f'x_second{a}', 'ECHO').mean()))
    say('trust that does not depend on errors, reserve:', {show(m): round(float(np.quantile((lambda o: 100 * (o['Y'] - o['F']) / o['Y'].mean(2, keepdims=True))(load('rob_notrust', m)), .99)), 1) for m in ('ECHO', EC, DC)})
    days, f = flattening(); say('earlier publication, flattening:', {show(m): f(load('x_hidden', AHEAD[m])['Y'][:, days]).round(1).tolist() for m in (EC, DC)})
    M = js('monotone.json'); say('pairs with a negative response slope:', {k: {a: np.round(v[a], 3).tolist() for a in ('pairs', 'negative', 'ci', 'placebo', 'ceiling')} for k, v in M.items()}, ' curvature of the fitted household response:', js('homes_lambda.json')); say('symmetric and unrestricted linear response of the households:', js('symmetry.json'))
    for n, t in (('change_main0', 'main population'), ('change_phys', 'physically modeled devices'), ('change_informed', 'historical forecasts that anticipate a part of the load')):
        v = npz(n + '.npy').astype(float); q = lambda p, t_: (round(float(1 - ((p - t_) ** 2).sum() / (t_ ** 2).sum()), 3), round(float((p * t_).sum() / (t_ ** 2).sum()), 3)); say(f'learned change of the device load, {t}: explained share and projection', q(v[:, 0], v[:, 1]), 'correlation', round(np.corrcoef(v[:, 0].ravel(), v[:, 1].ravel())[0, 1], 2), 'before the first update', q(v[:3, 0], v[:3, 1]))
    v = npz('change_main0.npy').astype(float)[:, :, :, 2::4]; say('   main population, share 30%:', q(v[:, 0], v[:, 1]), 'before the first update', q(v[:3, 0], v[:3, 1]))
    z = npz('theory/twelve/phase.npz'); say('map with twelve classes, share of combinations in which alternation agrees with an eigenvalue above one:', {r: float(((z[r + '_amp'] > .05) == (z[r + '_rho'] > 1)).mean()) for r in ('PT-1', 'UK')}); a = js('theory/agents.json'); say('simulated devices, day-to-day change at shares of 1, 2, 3, 5%:', {r: [round(a[r]['flip'][a[r]['K'].index(k)], 2) for k in (.01, .02, .03, .05)] for r in ('UK', 'PT-1')}, ' largest remaining difference of the self-consistent forecast:', {r: round(max(a[r]['honest']), 2) for r in ('UK', 'PT-1')})
    s = npz('theory/solver.npz'); say('solver: steps to 0.01% (median, 99%):', np.quantile((s['prox'] > .01).sum(0), (.5, .99)).tolist(), 'spread over 24 starts', r2(s['echo_spread'].max() * 10) / 10, 'smallest curvature', r2(s['eig'][..., -1].min()), 'effect of a disturbance (median, largest):', np.quantile(s['amplify'], (.5, 1)).round(2).tolist(), 'linear response:', np.quantile(s['amplify_lin'], (.5, 1)).round(2).tolist())
    say('solver: largest difference in percent of the load:', {n: round(float(npz(f'solver_{n}.npz')['gap'].max()), 3) for n in ('linear', 'c2')}); q = js('sequential.json'); say('devices reply one after another, flattening by share after one reply per device:', {k: v['1.0'] for k, v in q.items()})
    os.makedirs(OUT, exist_ok=True); open(f'{OUT}/text_values.txt', 'w').write('\n'.join(L) + '\n'); print('--- text_values', *L, sep='\n')


ALL = dict(main=table_main, region=table_region, parts=table_parts, conditions=table_conditions, homes=table_homes, value=table_value, period=table_period, flattening=table_flattening, more=table_more, classes=table_classes, margin=table_margin, text=text_values)
if __name__ == '__main__':
    for n in sys.argv[1:] or ALL:
        try: ALL[n]()
        except (TypeError, FileNotFoundError, KeyError) as x: print(f'--- {n}: stored runs are missing or incomplete ({type(x).__name__}: {x})')
