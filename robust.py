"""Robustness of the closed loop. python robust.py EXPERIMENT ; all methods keep the settings of run.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import *
import run as RN
CORE = ['ECHO', 'Linear plug-in', 'Inverse optimisation', 'Neural plug-in', 'LightGBM']
R6 = [(r, .3, 0) for r in REGIONS]


def growth(names=CORE):
    """the share of listening devices grows from 5% to 40% during operation"""
    def prep(W): W.kap_t = np.concatenate([np.full(T0, .05), np.linspace(.05, .4, T1 - T0)])[None].repeat(W.W, 0); W.kap[:] = .05; W.history()
    run('rob_growth', [(r, .05, f) for r in REGIONS for f in (0, 1)], names, prep=prep)


def shift(names=CORE):
    """half way through, the fleet is replaced by devices whose windows and habits are mirrored in time"""
    def prep(W): W.history(); W.swap = (T0 + 90, Fleet(50, users=ev_sessions(), mirror=True))
    run('rob_mirror', [(r, .3, f) for r in REGIONS for f in (0, 1)], names, prep=prep)


def rival(names=CORE):
    """a part of the devices reads another provider that publishes last week's load"""
    for a in (.25, .5, .75):
        def prep(W): W.history(); W.rival = (a, lambda d: W.Yref[:, d - 7]); W.rival_from = T0
        run(f'rob_rival{a}', R6, names, prep=prep)


def rival2(names=('ECHO two signals',)):
    """the forecast of the other provider is public, so the crowd layer may read it as a second signal"""
    M['ECHO two signals'] = lambda: ours(rival=True); rival(list(names))


def logs(names=CORE):
    """shorter logs before the first day of operation"""
    for n in (60, 120, 240):
        def prep(W): W.history(); W.first = T0 - n
        run(f'rob_logs{n}', R6, names, prep=prep)


def variety(names=CORE):
    """logs that hold the broadcasts of one single rule, with and without small variations"""
    for rule in ('week', 'yesterday'):
        for j in (0., .04): run(f'rob_var_{rule}_{j}', R6, names, prep=lambda W: W.history(rule=rule, jitter=j))


def cubic(f, m=None): z = f / f.mean(1, keepdims=True); return .25 + .75 * z ** 3


def price(names=CORE):
    """devices minimise a price that rises with the cube of the published load"""
    def prep(W): W.signal = cubic; W.history()
    run('rob_price', [(r, k, 0) for r in REGIONS for k in (.1, .3)], names, prep=prep)


def refit(names=CORE):
    for n in (7, 90, 0): run(f'rob_refit{n}', R6, names, refit=n)


def fleet(names=CORE):
    """fleet size: small fleets are noisier"""
    for m in (100, 400):
        run(f'rob_fleet{m}', [(r, .3, 1000 + m) for r in REGIONS], names, prep=None, mk=lambda sp: Worlds(sp, fleets={1000 + m: Fleet(0, M=m, users=ev_sessions())}))


def notrust(names=CORE):
    """devices keep listening whatever the past errors were"""
    def prep(W): W.trust_on = False; W.history()
    run('rob_notrust', R6, names, prep=prep)


def picky(names=CORE):
    """less and more price sensitive devices"""
    for q in (4., 12.): run(f'rob_noise{q}', [(r, .3, 2000 + int(q)) for r in REGIONS], names, mk=lambda sp: Worlds(sp, fleets={2000 + int(q): Fleet(0, users=ev_sessions(), noise_scale=q)}))


C2 = ['Chronos-2']                                         # it is never trained, so that the update interval and the length of the logs do not apply
def foundation_a(): price(C2); growth(C2)
def foundation_b(): rival(C2); shift(C2)
def foundation_c(): fleet(C2); notrust(C2); picky(C2)
def foundation_d(): variety(C2)
def wrapped_a(): fleet(['wrap Chronos-2'])
def wrapped_b(): picky(['wrap Chronos-2'])


if __name__ == '__main__':
    for a in sys.argv[1:]: globals()[a]()
