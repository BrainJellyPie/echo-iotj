"""Reads the stored closed loops; tables.py and figure_data.py take all errors from here."""
import os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
EC, DC, LC = 'wrap Chronos-2', 'Damped Chronos-2 0.3', 'Linear plug-in Chronos-2'
ALTERNATIVES = ['Chronos-2', DC, 'Damped updates', 'Linear plug-in', 'Inverse optimisation', 'Neural plug-in', 'PerfGD', 'FPS', 'Chronos-Bolt', 'LightGBM', 'iTransformer', 'ModernTCN', 'GRU', 'NLinear', 'DLinear', 'TSMixer', 'TimeMixer', 'NBEATS', 'PatchTST', 'Yesterday', 'Last week', 'Seven-day mean']
# names in the article for the names of the stored files
SHOW = {EC: 'ECHO + Chronos-2', LC: 'ECHO + Chronos-2 with linear response', DC: 'Damped Chronos-2', 'Damped updates': 'Damped iTransformer', 'Linear plug-in': 'Linear response', 'Neural plug-in': 'Neural response', 'Inverse optimisation': 'Inverse optimization', 'NBEATS': 'N-BEATS', 'Yesterday': 'Previous day', 'Last week': 'Same day last week'}
show = lambda n: SHOW.get(n, n)
REGIONS, SHARES, MAIN = ['PT-1', 'PT-2', 'PT-3', 'UK', 'CH', 'AU'], (.1, .2, .3, .4), ('main0', 'main1', 'main2')


def load(tag, n):
    p = f'{HERE}/out/{tag}/{n}.npz'
    if not os.path.exists(p): return None
    z = np.load(p); return dict(F=z['F'].astype(float), Y=z['Y'].astype(float), trust=z['trust'], sec=float(z['sec']), spec=[(a, float(b), int(c)) for a, b, c in (s.split('|') for s in z['spec'])])


def daily(o): return 100 * np.abs(o['F'] - o['Y']).mean(2) / o['Y'].mean(2)


def stats(o):
    F, Y = o['F'], o['Y']; m = Y.mean(2); return dict(nmae=daily(o).mean(1), nrmse=(100 * np.sqrt(((F - Y) ** 2).mean(2)) / m).mean(1), peak=(100 * np.abs(F.max(2) - Y.max(2)) / m).mean(1), par=(Y.max(2) / m).mean(1), ramp=(100 * np.abs(np.diff(Y, axis=2)).max(2) / m).mean(1), trust=o['trust'].mean(1), sd=(100 * Y.std(2) / m).mean(1))


err = lambda o: daily(o).mean(1)                           # one value per case
share = lambda o: np.array([s[1] for s in o['spec']])
region = lambda o: np.array([s[0] for s in o['spec']])


def cases(tags, n):
    """errors, shares and regions of a method in all cases of several tags"""
    O = [load(t, n) for t in tags]
    return None if any(o is None for o in O) else tuple(np.concatenate([f(o) for o in O]) for f in (err, share, region))


by_share = lambda e, s: np.array([e[np.isclose(s, k)].mean() for k in SHARES])
