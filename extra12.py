"""Change of the device load between the published forecast and other forecasts of the same day, in the simulator and in the response learned during operation. python extra12.py"""
import os, sys, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extra11 import *
CUR = {}


class Change:
    def __init__(s, m, file): s.m, s.file, s.v = m, file, []
    def fit(s, st, D, ds): return s.m.fit(st, D, ds)

    @torch.no_grad()
    def predict(s, st, D, d):
        f = s.m.predict(st, D, d); w = CUR['w']
        if (d - T0) % 10 == 5:
            z = D.z([d]); r = lambda g: st.r(t_(g)[:, None], z['c'], z['e'], z['m'])[:, 0].numpy(); Y = D.Y.numpy()
            def true(g): S = copy.deepcopy(getattr(w, 'S', None)); y = w.load(d, np.clip(g, .05, None).astype(float), w.trust); S is not None and setattr(w, 'S', S); return y
            alt = [Y[:, d - 1], Y[:, d - 7], Y[:, d - 7:d].mean(1), np.roll(f, 3, 1), np.roll(f, -3, 1), .5 * f + .5 * f.mean(1, keepdims=True)]; s.v.append([[r(g) - r(f) for g in alt], [true(g) - true(f) for g in alt], [np.asarray(g) - f for g in alt]])
        if d == T1 - 1: np.save(s.file, np.array(s.v, 'float32'))
        return f


def run(tag, cls, file):
    def mk(spec): CUR['w'] = cls(spec); return CUR['w']
    M['ECHO change'] = lambda: Change(ours(), file); go(tag, SETS['main0'], ['ECHO change'], mk=mk); v = np.load(file); p, t = v[:, 0], v[:, 1]; print(tag, v.shape, 'explained variance of the change', round(float(1 - ((p - t) ** 2).sum() / (t ** 2).sum()), 3), 'by forecast', [round(float(1 - ((p[:, i] - t[:, i]) ** 2).sum() / (t[:, i] ** 2).sum()), 3) for i in range(p.shape[1])], 'by share', [round(float(1 - ((p[:, :, j::4] - t[:, :, j::4]) ** 2).sum() / (t[:, :, j::4] ** 2).sum()), 3) for j in range(4)], 'slope', round(float((p * t).sum() / (p * p).sum()), 3))


if __name__ == '__main__':
    run('x_change', Worlds, f'{HERE}/out/change_main0.npy'); run('x_changephys', PhysWorlds, f'{HERE}/out/change_phys.npy')
