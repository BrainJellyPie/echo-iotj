"""Newton steps and remaining gap of the equilibrium solver on all days of operation. python extra13.py JOB"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extra11 import *
import methods, extra11
LOG = []


@torch.no_grad()
def traced(r, q, c, eh, m, f0=None, it=40, tol=1e-6, trace=None):
    tr = []; f = prox(r, q, c, eh, m, f0, it, tol, tr); gap = (f - q - r(f, c, eh, m)).abs().mean(-1) / f.mean(-1); LOG.append((torch.stack(tr)[..., 0].numpy(), 100 * gap[:, 0].numpy(), f.min().item())); return f


def job(tag, spec, name, src, file, mk=None):
    LOG.clear(); methods.prox = traced; extra11.prox = traced; new = name + ' traced'; M[new] = M[name]; go(tag, spec, [new], mk=mk)
    a, b = load_npz(tag, new), load_npz(src, name); steps = np.array([len(x[0]) - 1 for x in LOG]); gap = np.stack([x[1] for x in LOG], 1); np.savez(f'{HERE}/out/{file}.npz', steps=steps, gap=gap, low=np.array([x[2] for x in LOG]), norms=np.array([np.pad(x[0], ((0, 41 - len(x[0])), (0, 0)), constant_values=np.nan) for x in LOG]))
    print(file, 'same forecasts as before: largest difference', np.abs(a - b).max(), '| batches', len(LOG), 'batch steps max', steps.max(), 'at the limit', (steps >= 40).sum(), '| gap % of load: max', gap.max(), 'median', np.median(gap), flush=True)


def load_npz(tag, n): return np.load(f'{HERE}/out/{tag}/{n}.npz')['F']


if __name__ == '__main__':
    j = sys.argv[1]
    if j == 'linear': job('x_solver', SETS['main0'], 'ECHO', 'main0', 'solver_linear')
    if j == 'c2': job('x_solver', SETS['main0'], 'wrap Chronos-2', 'main0', 'solver_c2')
