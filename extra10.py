"""Neural response with the pretrained forecaster and the search that keeps the best curve, as the other methods use it; the remaining distance of the returned forecast is recorded. python extra10.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extra9 import *
GAP = []


class FreeSafe(EchoFoundation):
    @torch.no_grad()
    def predict(s, st, D, d):
        i = torch.arange(d - s.days, d); q = D.Y[:, i] - st.r(D.F[:, i], D.C[:, i], D.e(i), D.level(i)); z = D.z([d]); g = s.fm.run(q.flatten(1))[:, None]; r = lambda f: st.r(f, z['c'], z['e'], z['m']); f = iterate(r, g, g + r(g), 300, .3); GAP.append((g + r(f) - f).abs().mean((1, 2)).numpy()); last = g + r(g)
        for _ in range(300): last = last + .3 * (g + r(last) - last)
        DIV.append((~torch.isfinite(last) | (last.abs() > 1e3)).any(-1)[:, 0].numpy()); return f[:, 0].numpy()


DIV = []; M['Neural Chronos-2 safe'] = lambda: FreeSafe('amazon/chronos-2', base=N, mix=.5, steps=1200, crowd=MLPResponse, solver='iterate')
if __name__ == '__main__':
    go('main0', SETS['main0'], ['Neural Chronos-2 safe']); np.savez(f'{HERE}/out/neural_c2_gap.npz', gap=np.stack(GAP, 1), div=np.stack(DIV, 1)); print('days with a diverging plain iteration', np.stack(DIV, 1).sum(1), 'largest gap', np.stack(GAP, 1).max(1).round(4))
