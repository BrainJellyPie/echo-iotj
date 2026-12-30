"""Additional closed loops: generic convex network, linear response with Chronos-2, normally distributed costs, second provider. python extra3.py JOB [JOB ...]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extra2 import *


class ConvexNet(Crowd):
    """generic input convex potential: nonnegative sum of softplus units of affine functions of the forecast, the calendar and the recent error; no windows, blocks, signs or habits"""
    def __init__(s, W, J=96):
        nn.Module.__init__(s); s.w = nn.Parameter(torch.randn(W, J, 24) * .5); s.b0 = nn.Parameter(torch.randn(W, J)); s.c0 = nn.Parameter(torch.zeros(W, J, 9)); s.u0 = nn.Parameter(torch.zeros(W, J)); s.a0 = nn.Parameter(torch.full((W, J), -5.)); s.o = nn.Parameter(torch.zeros(W, 24))

    def act(s, f, c, eh, m): return torch.einsum('wbh,wjh->wbj', f / m - 1, s.w) + s.b0[:, None] + torch.einsum('wbd,wjd->wbj', c, s.c0) + s.u0[:, None] * eh.mean(-1, keepdim=True)

    def forward(s, f, c, eh, m): return -m * (torch.einsum('wbj,wjh->wbh', torch.sigmoid(s.act(f, c, eh, m)) * F.softplus(s.a0)[:, None], s.w) + s.o[:, None])

    def potential(s, f, c, eh, m): return (m[..., 0] ** 2) * ((F.softplus(s.act(f, c, eh, m)) * F.softplus(s.a0)[:, None]).sum(-1) + (s.o[:, None] * f / m).sum(-1))

    def curvature(s, f, c, eh, m): p = torch.sigmoid(s.act(f, c, eh, m)); return torch.einsum('wbj,wjh,wji->wbhi', p * (1 - p) * F.softplus(s.a0)[:, None], s.w, s.w)


for lr in (3e-3, 1e-2): M[f'convex net {lr}'] = (lambda lr=lr: ours(crowd=ConvexNet, lr_r=lr))


class LinearFoundation(LinearPlugin):
    """linear response from the plug-in regression, the pretrained forecaster on the history without this response, solved for the fixed point"""
    def __init__(s, lam=3., days=42): super().__init__(lam); s.fm = Chronos('amazon/chronos-2', ctx=1008); s.days = days

    @torch.no_grad()
    def predict(s, st, D, d):
        A = st[:, 177:201].transpose(1, 2).float(); i = torch.arange(d - s.days, d); q = D.Y[:, i] - torch.einsum('whk,wbk->wbh', A, D.F[:, i]); g = s.fm.run(q.flatten(1)); return torch.linalg.solve(torch.eye(24) - A, g[..., None])[..., 0].numpy()


M['Linear plug-in Chronos-2'] = LinearFoundation


class WeekMean:
    fit = lambda s, st, D, ds: 0
    predict = lambda s, st, D, d: D.Y[:, d - 7:d].mean(1).numpy()


M['Seven-day mean'] = WeekMean


class Gauss(Fleet):
    """the usual devices with normally instead of Gumbel distributed individual noise of the same spread"""
    def draw(s, d, weekend, keep=True):
        new = (d, bool(weekend)) not in s.cache; q = super().draw(d, weekend, keep)
        if new and keep: q['g'] = (np.random.default_rng([s.seed, 55, d]).standard_normal((s.M, 24)) * 1.2825 * s.sig[:, None]).astype('float32')
        return q


def gauss(): go('x_rule_gauss', [(r, .3, 3000) for r in REGIONS], CORE7, mk=lambda sp: Worlds(sp, fleets={3000: Gauss(0, users=ev_sessions())}))
def cnet_dev(): go('dev', SETS['dev'], ['convex net 0.003', 'convex net 0.01'])
def cnet(): go('main0', SETS['main0'], [os.environ['CN']])
def linc2(): go('main0', SETS['main0'], ['Linear plug-in Chronos-2'])
def week(): [go(f'main{i}', SETS[f'main{i}'], ['Seven-day mean']) for i in range(3)]
def rules_damp(): [go(t, [(r, .3, 3000) for r in REGIONS], ['Damped updates'], mk=lambda sp, C=C: Worlds(sp, fleets={3000: C(0, users=ev_sessions())})) for t, C in (('x_rule_three', RuleFleet), ('x_rule_enough', Enough), ('x_rule_gauss', Gauss))]


M['ECHO two signals'] = lambda: ours(rival=True)
def second(names=('ECHO two signals', 'ECHO', 'Linear plug-in', 'Inverse optimisation', 'Neural plug-in', 'LightGBM')):
    """the test of the second public forecast on two device populations that were not used when the variant was specified"""
    for a in (.25, .5, .75):
        def prep(W): W.history(); W.rival = (a, lambda d: W.Yref[:, d - 7]); W.rival_from = T0
        go(f'x_second{a}', [(r, .3, f) for r in REGIONS for f in (1, 2)], names, prep=prep)
def second_c2(): second(('Chronos-2',))


if __name__ == '__main__':
    for a in sys.argv[1:]: globals()[a]()
