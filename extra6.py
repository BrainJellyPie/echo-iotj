"""ECHO + Chronos-2 and damped Chronos-2 under changed conditions, generic convex potentials with larger learning rates. python extra6.py JOB"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extra5 import *
import robust as RB
DC = ['Damped Chronos-2 0.3']
RB.M.update(M)
for lr in (2e-2, 4e-2): M[f'convex net {lr}'] = (lambda lr=lr: ours(crowd=ConvexNet, lr_r=lr))
def cnet_dev2(): go('dev', SETS['dev'], ['convex net 0.02', 'convex net 0.04'])
def dc_a(): RB.growth(DC); RB.shift(DC)
def dc_b(): RB.rival(DC); RB.notrust(DC)
def dc_c(): RB.fleet(DC); RB.picky(DC); RB.price(DC)
def dc_d(): rules(DC); go('x_rule_gauss', [(r, .3, 3000) for r in REGIONS], DC, mk=lambda sp: Worlds(sp, fleets={3000: Gauss(0, users=ev_sessions())})); go('x_net', [(r, .3, 0) for r in REGIONS], DC, mk=NetWorlds)
def dc_e(): missed(DC); second(DC)
def damp0(): go('main0', SETS['main0'], DC)
def damp1(): go('main1', SETS['main1'], DC)
def damp2(): go('main2', SETS['main2'], DC)
M['Damped Chronos-2 0.3 hidden 12'] = lambda: Hidden(M['Damped Chronos-2 0.3'](), 12)
def dc_f(): go('x_hidden', [(r, k, 0) for r in REGIONS for k in (.1, .2, .3, .4)], ['Damped Chronos-2 0.3 hidden 12'])

C2E = ['wrap Chronos-2']
def ce_a(): rules(C2E); go('x_rule_gauss', [(r, .3, 3000) for r in REGIONS], C2E, mk=lambda sp: Worlds(sp, fleets={3000: Gauss(0, users=ev_sessions())}))
def ce_b(): RB.growth(C2E); RB.price(C2E); missed(C2E)
def ce_c(): RB.logs(C2E); RB.notrust(C2E)
class NetFoundation(NetEcho):
    def __init__(s, days=42, **k): super().__init__(**k); s.fm = Chronos('amazon/chronos-2'); s.days = days

    @torch.no_grad()
    def predict(s, st, D, d):
        i = torch.arange(d - s.days, d); q = D.Y[:, i] - st.r(D.F[:, i] - REN[0][:, i], D.C[:, i], D.e(i), D.level(i)); z = s.z(D, [d]); g = REN[0][:, d:d + 1]
        return (prox(st.r, s.fm.run(q.flatten(1))[:, None] - g, z['c'], z['e'], z['m']) + g)[:, 0].numpy()
M['net wrap Chronos-2'] = lambda: NetFoundation(base=N, mix=.5, steps=1200); M['wrap Chronos-2 hidden 12'] = lambda: Hidden(M['wrap Chronos-2'](), 12)
def ce_d(): go('x_net', [(r, .3, 0) for r in REGIONS], ['net wrap Chronos-2'], mk=NetWorlds)
def ce_e(): go('x_hidden', [(r, k, 0) for r in REGIONS for k in (.1, .2, .3, .4)], ['wrap Chronos-2 hidden 12'])

def cn_main(): go('main0', SETS['main0'], ['convex net 0.04'])

if __name__ == '__main__':
    for a in sys.argv[1:]: globals()[a]()
