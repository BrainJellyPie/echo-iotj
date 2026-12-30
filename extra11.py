"""The learned response and the predicted other load in operation; forecasts 36 hours ahead for earlier publication; the pretrained forecaster with the published forecast as a covariate. python extra11.py JOB"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extra9 import *


class RecTerms:
    """records the learned response to the published forecast on each day of operation"""
    def __init__(s, m, file): s.m, s.file, s.v = m, file, []
    def fit(s, st, D, ds): return s.m.fit(st, D, ds)

    @torch.no_grad()
    def predict(s, st, D, d):
        f = s.m.predict(st, D, d); z = D.z([d]); s.v.append(st.r(t_(f)[:, None], z['c'], z['e'], z['m'])[:, 0].numpy())
        if d == T1 - 1: np.save(s.file, np.stack(s.v, 1))
        return f


def ahead(fm, x):
    q = fm.model().predict_quantiles(x[:, :-12][:, None], prediction_length=36, quantile_levels=[.5])[0]; q = torch.stack([a.reshape(36) for a in q]) if isinstance(q, (list, tuple)) else q.reshape(len(x), 36); return q[:, 12:].float()


class C36(Chronos):
    def __init__(s, a=1.): super().__init__('amazon/chronos-2', ctx=1008); s.a = a
    @torch.no_grad()
    def predict(s, st, D, d): f = ahead(s, D.Y[:, max(8, d - 42):d].flatten(1)).numpy(); return s.a * f + (1 - s.a) * D.F[:, d - 1].numpy()


class E36(EchoFoundation):
    @torch.no_grad()
    def predict(s, st, D, d):
        i = torch.arange(d - s.days, d); q = D.Y[:, i] - st.r(D.F[:, i], D.C[:, i], D.e(i), D.level(i)); z = D.z([d]); return prox(st.r, ahead(s.fm, q.flatten(1))[:, None], z['c'], z['e'], z['m'])[:, 0].numpy()


class L36(LinearFoundation):
    @torch.no_grad()
    def predict(s, st, D, d):
        A = st[:, 177:201].transpose(1, 2).float(); i = torch.arange(d - s.days, d); q = D.Y[:, i] - torch.einsum('whk,wbk->wbh', A, D.F[:, i]); return torch.linalg.solve(torch.eye(24) - A, ahead(s.fm, q.flatten(1))[..., None])[..., 0].numpy()


class Covariate(Chronos):
    """reads the past loads together with the past published forecasts and searches for the forecast that agrees with its own prediction"""
    def __init__(s, it=6): super().__init__('amazon/chronos-2', ctx=1008); s.it = it

    def cond(s, y, g, f): return torch.stack([a.reshape(24) for a in s.model().predict_quantiles([dict(target=y[j], past_covariates=dict(published=g[j]), future_covariates=dict(published=f[j])) for j in range(len(y))], prediction_length=24, quantile_levels=[.5])[0]]).float()

    @torch.no_grad()
    def predict(s, st, D, d):
        a = max(8, d - 42); y, g = D.Y[:, a:d].flatten(1).float(), D.F[:, a:d].flatten(1).float(); f = s.run(y); best, bg = f, torch.full((len(y),), 1e9)
        for _ in range(s.it):
            n = s.cond(y, g, f); gap = (n - f).abs().mean(1); best = torch.where((gap < bg)[:, None], f, best); bg = torch.minimum(bg, gap); f = .5 * f + .5 * n
            if bg.max() < .01: break
        GP.append(bg.numpy()); return best.numpy()


GP = []; M['Chronos-2 ahead'] = lambda: Hidden(C36(), 12); M['Damped Chronos-2 ahead'] = lambda: Hidden(C36(.3), 12); M['ECHO Chronos-2 ahead'] = lambda: Hidden(E36('amazon/chronos-2', base=N, mix=.5, steps=1200), 12); M['Linear Chronos-2 ahead'] = lambda: Hidden(L36(), 12); M['Chronos-2 covariate'] = lambda: Covariate()
def terms():
    M['ECHO terms'] = lambda: RecTerms(ours(), f'{HERE}/out/terms_main0.npy'); go('main0', SETS['main0'], ['ECHO terms'])
    M['ECHO terms'] = lambda: RecTerms(ours(), f'{HERE}/out/terms_phys.npy'); go('x_physterms', SETS['main0'], ['ECHO terms'], mk=PhysWorlds)
def ahead_a(): go('x_hidden', SETS['main0'], ['ECHO Chronos-2 ahead'])
def ahead_b(): go('x_hidden', SETS['main0'], ['Damped Chronos-2 ahead', 'Chronos-2 ahead'])
def ahead_c(): go('x_hidden', SETS['main0'], ['Linear Chronos-2 ahead'])
def covariate(): go('x_cov', [(r, .3, 0) for r in REGIONS], ['Chronos-2 covariate']); np.save(f'{HERE}/out/cov_gap.npy', np.stack(GP, 1))
if __name__ == '__main__':
    for a in sys.argv[1:]: t = time.time(); globals()[a](); print(a, 'finished', round(time.time() - t), 's', flush=True)
