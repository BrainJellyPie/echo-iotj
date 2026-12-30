"""Closed-loop worlds: real regional load plus a fleet of flexible devices that reads the published day-ahead forecast.

A forecast day runs from 12:00 to 12:00. Hour index h = 0..23 therefore means clock hour (12 + h) mod 24, and an overnight
charging window is one contiguous piece. No forecasting method sees anything in this file except the published forecasts,
the realised total load and the calendar.
"""
import os, copy
import numpy as np, pandas as pd

CACHE = os.environ.get('ECHO_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))          # prepared data, see README.md
REGIONS = ['PT-1', 'PT-2', 'PT-3', 'UK', 'CH', 'AU']
T0, T1 = 420, 600                      # 420 days of logs, 180 days of closed-loop operation
SHARES = dict(ev=.45, heat=.25, wet=.15, batt=.15)


def load_base():
    """region -> (load[600, 24] with mean 1 over the logs, day of week, day of year, number of meters)"""
    out = {}
    z = np.load(CACHE + '/base_partial.npz')
    for r in ('PT-1', 'PT-2', 'PT-3', 'AU'):
        t = pd.date_range(str(z[r + '_start']), periods=600, freq='D')
        out[r] = (z[r], t.dayofweek.values, t.dayofyear.values, int(z[r + '_n']))
    for r, f in (('CH', 'base_ch.npz'), ('UK', 'base_uk.npz')):
        if os.path.exists(f'{CACHE}/{f}'):
            z = np.load(f'{CACHE}/{f}')
            out[r] = (z['b'], z['dow'], z['doy'], int(z['n']))
    return {k: ((v[0] / v[0][:T0].mean()).astype('float64'),) + v[1:] for k, v in out.items()}


def ev_sessions():
    """real residential charging sessions -> per user: arrival hour, departure hour, hours needed, energy, weekend, daily probability"""
    e = pd.read_csv(CACHE + '/raw/ev1.csv', sep=';', decimal=',')
    s = pd.read_csv(CACHE + '/raw/ev3.csv', sep=';', decimal=',')[['session_id', 'charging_time']]
    e = e.merge(s, on='session_id', how='inner').dropna(subset=['charging_time', 'plugin_time', 'plugout_time'])
    a, b = pd.to_datetime(e.plugin_time), pd.to_datetime(e.plugout_time)
    day = (a - pd.Timedelta('12h')).dt.normalize() + pd.Timedelta('12h')
    lo = np.floor((a - day) / pd.Timedelta('1h')).astype(int)
    hi = np.clip(np.floor((b - day) / pd.Timedelta('1h')), None, 24).astype(int)
    need = np.ceil(e.charging_time).astype(int)
    keep = (hi - lo >= 1) & (e.energy_session > .5)
    q = pd.DataFrame(dict(u=e.user_id, lo=lo, hi=hi, n=np.minimum(need, hi - lo), en=e.energy_session, day=day,
                          we=(day.dt.dayofweek >= 4) & (day.dt.dayofweek <= 5)))[keep]
    users = []
    for u, g in q.groupby('u'):
        if len(g) < 20: continue
        span = (g.day.max() - g.day.min()).days + 1
        users.append(dict(lo=g.lo.values, hi=g.hi.values, n=g.n.values, en=g.en.values, we=g.we.values, p=min(1., g.day.nunique() / span)))
    return users


class Fleet:
    """M devices with their own windows, run lengths, habits, noise and willingness to follow; the draws of a day depend only on (seed, day)"""
    KIND = ('ev', 'evi', 'heat', 'wet', 'batt')

    def __init__(s, seed, M=1500, users=None, noise_scale=1., mirror=False):
        s.seed, s.M, s.mirror = seed, M, mirror
        r = s.r0 = np.random.default_rng(1000 + seed)
        n = [int(M * .2), int(M * .2), int(M * .27), int(M * .17)]; n.append(M - sum(n))
        s.kind = np.repeat(np.arange(5), n)
        s.users = users or ev_sessions()
        s.uid = r.integers(len(s.users), size=M)
        s.foll = r.beta(5, 2, M)
        s.sig = noise_scale * np.array([.01, .01, .02, .05, .01])[s.kind] * r.gamma(2., 1., M)
        s.pw = r.gamma(4, .25, M)
        k = s.kind
        s.ln = np.where(k == 2, r.integers(1, 4, M), r.integers(2, 4, M))
        night = r.random(M) < .5
        s.lo = np.where(k == 2, np.where(night, 9, 0), np.where(k == 3, np.where(night, 8, 5), 0))
        s.hi = np.where(k == 2, np.where(night, 19, 24), np.where(k == 3, np.where(night, 20, 12), 24))
        hab = np.where(k == 2, np.where(night, r.integers(9, 16, M), np.where(r.random(M) < .6, r.integers(6, 9, M), r.integers(0, 21, M))), r.integers(7, 10, M))
        hab = np.where(k == 4, r.integers(13, 17, M), hab)
        s.hab = np.clip(hab, s.lo, s.hi - s.ln)
        s.hab_out = r.integers(6, 9, M)
        s.tau = r.uniform(.03, .15, M)
        s.cache = {}
        s.scale = np.ones(M)
        en = np.zeros(5)                                   # scale every kind so that its expected daily energy matches SHARES
        for d in range(70):
            q = s.draw(d + 100000, d % 7 in (4, 5), keep=False)
            en += np.bincount(k, q['pw'] * q['ln'], 5)
        en /= 70
        tgt = np.array([SHARES['ev'] * en[0] / (en[0] + en[1]), SHARES['ev'] * en[1] / (en[0] + en[1]), SHARES['heat'], SHARES['wet'], SHARES['batt']])
        s.scale = (tgt / en)[k] * 24                       # the whole fleet consumes 24 per day, a mean load of 1; the world multiplies by the share
        s.cache = {}

    def draw(s, d, weekend, keep=True):
        if (d, bool(weekend)) in s.cache: return s.cache[(d, bool(weekend))]
        r = np.random.default_rng([s.seed, 77, d]); M = s.M
        lo, hi, ln, pw, hab = s.lo.copy(), s.hi.copy(), s.ln.copy(), s.pw * s.scale, s.hab.copy()
        pw = np.where((s.kind == 3) & (r.random(M) > .6), 0., pw)
        pick, on = r.random(M), r.random(M)
        for i in np.where(s.kind < 2)[0]:
            u = s.users[s.uid[i]]
            pool = np.where(u['we'] == weekend)[0]
            if len(pool) < 5: pool = np.arange(len(u['lo']))
            j = pool[int(pick[i] * len(pool))]
            lo[i], hi[i], ln[i] = u['lo'][j], u['hi'][j], u['n'][j]
            pw[i] = u['en'][j] / u['n'][j] * s.scale[i] * (on[i] < u['p']); hab[i] = lo[i]
        if s.mirror: lo, hi, hab = 24 - hi, 24 - lo, 24 - hab - ln       # devices of a different life: the day is read backwards
        q = dict(lo=lo, hi=hi, ln=ln, pw=pw, hab=np.clip(hab, 0, 23), u=r.random(M), g=(r.gumbel(size=(M, 24)) * s.sig[:, None]).astype('float32'))
        st = np.arange(24)[None]
        q['mask'] = np.where((st >= lo[:, None]) & (st + ln[:, None] <= hi[:, None]), 0., 1e3).astype('float32')
        q['hmask'] = np.where((st >= lo[:, None]) & (st < hi[:, None]), 0., 1e3).astype('float32')
        if keep: s.cache[(d, bool(weekend))] = q
        return q

    def respond(s, f, trust, d, weekend, detail=False):
        """f[W, 24]: published signal, trust[W]; returns the fleet load[W, 24] for a flexible share of one"""
        q = s.draw(d, weekend); W = len(f); f = (f / f.mean(1, keepdims=True)).astype('float32')
        P = np.concatenate([np.zeros((W, 1), 'float32'), f.cumsum(1)], 1)
        A = np.full((W, 25, 24), 1e3, 'float32')
        for l in range(1, 25): A[:, l, :25 - l] = (P[:, l:] - P[:, :25 - l]) / l
        go = q['u'][None] < s.foll[None] * trust[:, None]
        L = np.zeros((W, 5, 25)); ln, pw = q['ln'], q['pw']
        cost = A[:, ln] - q['g'][None]
        ch = (cost + q['mask'][None])
        best = ch.argmin(2)
        start = np.where(go, best, q['hab'][None])
        k = s.kind; w = np.arange(W)[:, None]
        # contiguous blocks: ev, heat, wet, battery charging
        bt = np.where(k == 4)[0]
        out = -(cost[:, bt]) + q['mask'][None, bt]
        bo = out.argmin(2)
        spread = np.take_along_axis(A[:, ln[bt]], bo[..., None], 2)[..., 0] - np.take_along_axis(A[:, ln[bt]], best[:, bt][..., None], 2)[..., 0]
        act = np.where(go[:, bt], spread > s.tau[bt][None], True)
        P_ = np.broadcast_to(pw, (W, s.M)).copy(); P_[:, bt] *= act
        so = np.where(go[:, bt], bo, s.hab_out[bt][None])
        for kk in (0, 2, 3, 4):
            m = np.where(k == kk)[0]; key = (w * 25 + start[:, m]).ravel(); key2 = (w * 25 + start[:, m] + ln[m][None]).ravel(); v = P_[:, m].ravel()
            L[:, kk] += (np.bincount(key, v, W * 25) - np.bincount(key2, v, W * 25)).reshape(W, 25)
        m = bt; key = (w * 25 + so).ravel(); key2 = (w * 25 + so + ln[m][None]).ravel(); v = .9 * P_[:, m].ravel()
        L[:, 4] -= (np.bincount(key, v, W * 25) - np.bincount(key2, v, W * 25)).reshape(W, 25)
        L = L.cumsum(2)[..., :24]
        # interruptible chargers take the cheapest hours of their window
        m = np.where(k == 1)[0]
        hc = f[:, None] - q['g'][None, m] + q['hmask'][None, m]
        rk = hc.argsort(2).argsort(2)
        on = np.where(go[:, m][..., None], rk < ln[m][None, :, None], (np.arange(24) >= q['hab'][m][:, None])[None] & (np.arange(24) < (q['hab'][m] + ln[m])[:, None])[None])
        L[:, 1] = (on * pw[m][None, :, None]).sum(1)
        return (L, start) if detail else L.sum(1)


class Worlds:
    """a batch of closed loops that differ in region, flexible share and fleet"""
    def __init__(s, spec, base=None, fleets=None, trust_on=True, M=1500, noise_scale=1.):
        s.spec = spec; base = base or load_base(); users = ev_sessions() if fleets is None else None
        s.fleets = fleets or {f: Fleet(f, M, users, noise_scale) for f in sorted({x[2] for x in spec})}
        s.B = np.stack([base[r][0] for r, _, _ in spec]); s.dow = np.stack([base[r][1] for r, _, _ in spec]); s.doy = np.stack([base[r][2] for r, _, _ in spec])
        s.kap = np.array([k for _, k, _ in spec], float); s.W = len(spec); s.fid = np.array([f for _, _, f in spec]); s.trust_on = trust_on
        s.kap_t = None                                     # optional share that changes over the days [W, T]
        s.swap = None                                      # optional (day, fleet) from which another fleet takes over
        s.we = np.isin(s.dow, (4, 5))
        s.cal = np.concatenate([np.eye(7)[s.dow], np.sin(2 * np.pi * s.doy / 365)[..., None], np.cos(2 * np.pi * s.doy / 365)[..., None]], -1).astype('float32')
        s.signal = None                                    # optional map from published load to the signal that devices optimise
        s.rival = None                                     # optional (share, function of the day -> [W, 24]) for devices that read somebody else

    def load(s, d, f, trust):
        """expected-share-weighted fleet load for one day"""
        y = np.zeros((s.W, 24))
        for k, fl in s.fleets.items():
            if s.swap is not None and d >= s.swap[0]: fl = s.swap[1]
            for we in (False, True):
                m = np.where((s.fid == k) & (s.we[:, d] == we))[0]
                if len(m) == 0: continue
                x = f[m] if s.signal is None else s.signal(f[m], m)
                y[m] = fl.respond(x, trust[m], d, we)
                if s.rival is not None:
                    a, G = s.rival; y[m] = (1 - a) * y[m] + a * fl.respond(np.clip(G(d)[m], .05, None), trust[m], d + 5000, we)
        kap = s.kap if s.kap_t is None else s.kap_t[:, d]
        return y * kap[:, None]

    def reset(s, trust=.9): s.trust = np.full(s.W, trust)

    def step(s, d, f):
        y = s.B[:, d] + s.load(d, np.clip(f, .05, None), s.trust if s.trust_on else np.full(s.W, .9))
        e = np.abs(f - y).mean(1) / y.mean(1)
        s.trust = .8 * s.trust + .2 * np.exp(-3 * e)
        return y

    def history(s, seed=0, days=T0, rule='mixed', jitter=.04):
        """logs: the operator has published simple in-house forecasts"""
        r = np.random.default_rng(500 + seed); s.reset(); F, Y = np.zeros((s.W, T1, 24)), np.zeros((s.W, T1, 24)); s.tr = np.zeros((s.W, T1))
        for d in range(days):
            if d < 8: f = s.B[:, 0] * (1 + s.kap[:, None])
            else:
                c = [Y[:, d - 1], Y[:, d - 7], .5 * (Y[:, d - 1] + Y[:, d - 7]), Y[:, d - 7:d].mean(1)]
                f = c[r.integers(4)] if rule == 'mixed' else c[{'yesterday': 0, 'week': 1, 'blend': 2, 'mean': 3}[rule]]
            if jitter: f = f * (1 + jitter * np.stack([np.convolve(r.standard_normal(30), np.ones(4) / 2, 'same')[3:27] for _ in range(s.W)]))
            F[:, d] = f; s.tr[:, d] = s.trust; Y[:, d] = s.step(d, f)
        s.state0 = s.trust.copy(); s.F0, s.Y0 = F, Y; s.Yref = Y
        return F, Y


def metrics(F, Y, B, a=T0, b=T1):
    f, y = F[:, a:b], Y[:, a:b]; m = y.mean(2, keepdims=True); e = f - y
    return dict(nmae=100 * (np.abs(e).mean(2) / m[..., 0]), nrmse=100 * np.sqrt((e ** 2).mean(2)) / m[..., 0], bias=100 * e.mean(2) / m[..., 0],
                peak=100 * np.abs(f.max(2) - y.max(2)) / m[..., 0], par=y.max(2) / m[..., 0], ramp=100 * np.abs(np.diff(y, axis=2)).max(2) / m[..., 0], var=y.std(2) / m[..., 0])
