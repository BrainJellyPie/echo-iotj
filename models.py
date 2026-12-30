"""Batched forecasters: one independent copy of every model per world, trained side by side with bmm."""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

t_ = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)


# ------------------------------------------------------------------ batched layers, tensors are [W, B, ...]
class Lin(nn.Module):
    def __init__(s, W, i, o, scale=1.):
        super().__init__(); b = scale / math.sqrt(i); s.w = nn.Parameter(torch.empty(W, i, o).uniform_(-b, b)); s.b = nn.Parameter(torch.empty(W, 1, o).uniform_(-b, b))

    def forward(s, x):
        sh = x.shape; return torch.baddbmm(s.b, x.reshape(sh[0], -1, sh[-1]), s.w).reshape(*sh[:-1], -1)


class Nrm(nn.Module):
    def __init__(s, W, h): super().__init__(); s.a = nn.Parameter(torch.ones(W, 1, h)); s.b = nn.Parameter(torch.zeros(W, 1, h))

    def forward(s, x):
        sh = x.shape; x = F.layer_norm(x, (sh[-1],)).reshape(sh[0], -1, sh[-1]); return (x * s.a + s.b).reshape(sh)


_pool = torch.rand(2 ** 22, generator=torch.Generator().manual_seed(1)); _ri = np.random.default_rng(0)


def drop(x, p, on):
    """dropout that reads its random numbers from a fixed pool at a random offset"""
    if not on or p <= 0: return x
    n = x.numel(); reps = n // (2 ** 22 - 4096) + 1
    u = _pool if reps == 1 else _pool.repeat(reps + 1); o = int(_ri.integers(len(u) - n)); return x * (u[o:o + n].view(x.shape) >= p) / (1 - p)


class Enc(nn.Module):
    """pre-norm transformer encoder layer"""
    def __init__(s, W, h, heads=4, ff=96, drop=.1): super().__init__(); s.h = heads; s.q = Lin(W, h, 3 * h); s.o = Lin(W, h, h); s.f1, s.f2 = Lin(W, h, ff), Lin(W, ff, h); s.n1, s.n2 = Nrm(W, h), Nrm(W, h); s.d = drop

    def forward(s, x):
        W, B, N, H = x.shape; q, k, v = s.q(s.n1(x)).reshape(W * B, N, 3, s.h, H // s.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, dropout_p=0.).transpose(1, 2).reshape(W, B, N, H)
        x = x + drop(s.o(a), s.d, s.training)
        return x + drop(s.f2(F.gelu(s.f1(s.n2(x)))), s.d, s.training)


def smooth(x, k=25):
    W, B, L = x.shape; return F.avg_pool1d(F.pad(x.reshape(-1, 1, L), (k // 2, k // 2), mode='replicate'), k, 1).reshape(W, B, L)


# ------------------------------------------------------------------ ordinary day-ahead forecasters: x[W, B, 168] past load, c[W, B, 9] calendar
class NLinear(nn.Module):
    def __init__(s, W): super().__init__(); s.a = Lin(W, 168, 24, .2); s.c = Lin(W, 9, 24, .2)

    def forward(s, x, c): l = x[..., -24:].mean(-1, keepdim=True); return s.a(x - l) + l + s.c(c)


class DLinear(nn.Module):
    def __init__(s, W): super().__init__(); s.a, s.b = Lin(W, 168, 24, .2), Lin(W, 168, 24, .2); s.c = Lin(W, 9, 24, .2)

    def forward(s, x, c): m = x.mean(-1, keepdim=True); t = smooth(x - m); return s.a(t) + s.b(x - m - t) + s.c(c) + m


class PatchTST(nn.Module):
    def __init__(s, W, h=48, p=12): super().__init__(); s.p, s.n = p, 168 // p; s.i, s.c = Lin(W, p, h), Lin(W, 9, h); s.e = nn.Parameter(torch.randn(W, 1, s.n + 1, h) * .02); s.t = nn.ModuleList([Enc(W, h) for _ in range(2)]); s.o = Lin(W, h * (s.n + 1), 24)

    def forward(s, x, c):
        m = x.mean(-1, keepdim=True); z = torch.cat([s.i((x - m).unflatten(-1, (s.n, s.p))), s.c(c)[:, :, None]], 2) + s.e
        for l in s.t: z = l(z)
        return s.o(z.flatten(2)) + m


class ITransformer(nn.Module):
    """inverted attention: each hour of the day is one variate token that carries its last seven days"""
    def __init__(s, W, h=48): super().__init__(); s.i, s.c = Lin(W, 7, h), Lin(W, 9, h); s.e = nn.Parameter(torch.randn(W, 1, 24, h) * .02); s.t = nn.ModuleList([Enc(W, h) for _ in range(2)]); s.o = Lin(W, h, 1)

    def forward(s, x, c):
        m = x.mean(-1, keepdim=True); z = s.i((x - m).unflatten(-1, (7, 24)).transpose(2, 3)) + s.e + s.c(c)[:, :, None]
        for l in s.t: z = l(z)
        return s.o(z)[..., 0] + m


class NBEATS(nn.Module):
    def __init__(s, W, h=96, n=3): super().__init__(); s.b = nn.ModuleList([nn.ModuleList([Lin(W, 177, h), Lin(W, h, h), Lin(W, h, 192)]) for _ in range(n)])

    def forward(s, x, c):
        m = x.mean(-1, keepdim=True); r, o = x - m, 0
        for a, b, d in s.b: z = d(F.relu(b(F.relu(a(torch.cat([r, c], -1)))))); r = r - z[..., :168]; o = o + z[..., 168:]
        return o + m


class ModernTCN(nn.Module):
    """large-kernel depthwise convolution over hours (evaluated in the frequency domain) followed by pointwise mixing"""
    def __init__(s, W, h=32, k=25): super().__init__(); s.k = k; s.i = Lin(W, 1, h); s.d = nn.ParameterList([nn.Parameter(torch.randn(W, 1, k, h) / k) for _ in range(2)]); s.p = nn.ModuleList([nn.ModuleList([Lin(W, h, 2 * h), Lin(W, 2 * h, h)]) for _ in range(2)]); s.o = Lin(W, h * 7 + 9, 24)

    def forward(s, x, c):
        m = x.mean(-1, keepdim=True); z = s.i((x - m)[..., None]); L = z.shape[2]; n = 192
        for d, (a, b) in zip(s.d, s.p): q = torch.fft.irfft(torch.fft.rfft(z, n, 2) * torch.fft.rfft(d, n, 2), n, 2)[:, :, s.k // 2:s.k // 2 + L]; z = z + b(F.gelu(a(q)))
        return s.o(torch.cat([z.unflatten(2, (7, 24)).mean(3).flatten(2), c], -1)) + m


class TSMixer(nn.Module):
    """alternating mixing across the seven days and across the 24 hours"""
    def __init__(s, W, h=64, n=2): super().__init__(); s.b = nn.ModuleList([nn.ModuleList([Nrm(W, 24), Lin(W, 7, 7), Nrm(W, 24), Lin(W, 24, h), Lin(W, h, 24)]) for _ in range(n)]); s.o = Lin(W, 168 + 9, 24, .3)

    def forward(s, x, c):
        m = x.mean(-1, keepdim=True); z = (x - m).unflatten(-1, (7, 24))
        for n1, a, n2, b, d in s.b: z = z + F.gelu(a(n1(z).transpose(2, 3))).transpose(2, 3); z = z + d(drop(F.gelu(b(n2(z))), .1, s.training))
        return s.o(torch.cat([z.flatten(2), c], -1)) + m


class TimeMixer(nn.Module):
    """season mixes from fine to coarse, trend from coarse to fine, one predictor per scale"""
    def __init__(s, W, L=(168, 84, 42)):
        super().__init__(); s.L = L; n = len(L); s.d = nn.ModuleList([nn.ModuleList([Lin(W, L[i], L[i + 1]), Lin(W, L[i + 1], L[i + 1])]) for i in range(n - 1)]); s.u = nn.ModuleList([nn.ModuleList([Lin(W, L[i + 1], L[i]), Lin(W, L[i], L[i])]) for i in range(n - 1)]); s.o = nn.ModuleList([Lin(W, l, 24, .3) for l in L]); s.c = Lin(W, 9, 24, .3)

    def forward(s, x, c):
        m = x.mean(-1, keepdim=True); xs = [x - m]
        for _ in s.L[1:]: xs.append(xs[-1].unflatten(-1, (-1, 2)).mean(-1))
        tr = [smooth(q, k) for q, k in zip(xs, (25, 13, 7))]; se = [q - t for q, t in zip(xs, tr)]
        for i, (a, b) in enumerate(s.d): se[i + 1] = se[i + 1] + b(F.gelu(a(se[i])))
        for i in reversed(range(len(s.u))): a, b = s.u[i]; tr[i] = tr[i] + b(F.gelu(a(tr[i + 1])))
        return sum(o(q + a + b) for o, q, a, b in zip(s.o, xs, se, tr)) / len(s.L) + s.c(c) + m


class GRUCell(nn.Module):
    def __init__(s, W, i, h): super().__init__(); s.h = h; s.g, s.n = Lin(W, i + h, 2 * h), Lin(W, i + h, h)

    def forward(s, xs):                                    # xs[W, B, steps, i]
        z = torch.zeros(*xs.shape[:2], s.h)
        for k in range(xs.shape[2]):
            x = xs[:, :, k]; u, r = torch.sigmoid(s.g(torch.cat([x, z], -1))).chunk(2, -1); z = (1 - u) * z + u * torch.tanh(s.n(torch.cat([x, r * z], -1)))
        return z


class GRU(nn.Module):
    def __init__(s, W, h=64): super().__init__(); s.g = GRUCell(W, 24, h); s.o = Lin(W, h + 9, 24)

    def forward(s, x, c): m = x.mean(-1, keepdim=True); return s.o(torch.cat([s.g((x - m).unflatten(-1, (7, 24))), c], -1)) + m


class Blend(nn.Module):
    """quiet-load forecaster: learned mix of a linear and an inverted-attention forecaster"""
    def __init__(s, W, parts=(NLinear, ITransformer)): super().__init__(); s.g = nn.ModuleList([p(W) for p in parts]); s.a = nn.Parameter(torch.zeros(W, len(parts)))

    def forward(s, x, c): w = torch.softmax(s.a, 1); return sum(w[:, i, None, None] * g(x, c) for i, g in enumerate(s.g))


BACKBONES = dict(NLinear=NLinear, DLinear=DLinear, PatchTST=PatchTST, iTransformer=ITransformer, NBEATS=NBEATS, ModernTCN=ModernTCN, TSMixer=TSMixer, TimeMixer=TimeMixer, GRU=GRU)


# ------------------------------------------------------------------ the convex crowd
class Crowd(nn.Module):
    """Fleet response as minus the gradient of a convex potential of the published forecast.

    Class k holds a block kernel K_k (rows: start hours and the choice of not running, columns: hours), sharpness b_k, energy e_k and a window w_k.
    sign +1 consumes at cheap hours, sign -1 feeds back at expensive hours. With z = sign * f,
        phi_k(f) = (e_k / b_k) * logsumexp(-b_k K_k z + w_k),   response_k = -grad phi_k = sign * e_k K_k^T softmax(-b_k K_k z + w_k).
    """
    def __init__(s, W, K=12, supply=3, L=8, block=True, gate=True, idle=False):
        super().__init__(); s.K, s.L, s.block, s.gate, s.idle = K, L, block, gate, idle; S = 24 + idle
        s.register_buffer('sg', torch.tensor([1.] * (K - supply) + [-1.] * supply))
        w = torch.randn(W, K, S) * .3
        if idle: w[..., -1] = -6.
        s.w = nn.Parameter(w); s.b = nn.Parameter(torch.cat([torch.linspace(1., 4., K - supply), torch.linspace(2., 4., supply)] if supply else [torch.linspace(1., 4., K)]).repeat(W, 1))
        s.e = nn.Parameter(torch.cat([torch.full((K - supply,), -3.5), torch.full((supply,), -5.)]).repeat(W, 1)); s.ec = nn.Parameter(torch.zeros(W, K, 7))
        s.k = nn.Parameter(torch.randn(W, K, L) * .2 - torch.arange(L) * .4); s.h = nn.Parameter(torch.randn(W, K, S) * .1)
        s.t = nn.Parameter(torch.tensor([1.5, -6.]).repeat(W, 1)); s.r = nn.Parameter(torch.full((W, 1), 1.))
        i = torch.arange(24); s.register_buffer('lag', (i[None] - i[:, None]))

    def kernel(s):                                         # [W, K, start, hour]; blocks end at the edge of the day
        if not s.block: M = torch.eye(24)[None, None].expand(s.w.shape[0], s.K, 24, 24)
        else: k = torch.softmax(s.k, -1); ok = (s.lag >= 0) & (s.lag < s.L); M = k[..., s.lag.clamp(0, s.L - 1)] * ok; M = M / M.sum(-1, keepdim=True)
        return F.pad(M, (0, 0, 0, 1)) if s.idle else M     # the extra row is the choice of not running at all

    def energy(s, c): return F.softplus(s.e[:, None] + torch.einsum('wbd,wkd->wbk', c[..., :7], s.ec))

    def follow(s, eh):                                     # eh[W, B, J]: relative errors of the last J days, newest first
        if not s.gate: return torch.full(eh.shape[:2] + (1,), .85)
        p = torch.sigmoid(s.r)[:, None] ** torch.arange(eh.shape[-1])[None, None]; e = (eh * p).sum(-1) / p.sum(-1); return torch.sigmoid(s.t[:, :1] + s.t[:, 1:] * e)[..., None]

    def parts(s, f, c, eh, m):
        M = s.kernel(); W, B, _ = f.shape; b = torch.exp(s.b)[:, None, :, None]; z = (f / m)
        cost = torch.bmm(z, M.reshape(W, -1, 24).transpose(1, 2)).reshape(W, B, s.K, -1) * s.sg[None, None, :, None]
        a = -b * cost + s.w[:, None]; return M, a, s.energy(c), s.follow(eh), b

    def forward(s, f, c, eh, m):                           # f[W, B, 24], c calendar, eh recent errors, m[W, B, 1] load level that is known in advance
        M, a, e, g, _ = s.parts(f, c, eh, m); W, B, _ = f.shape
        p = g[..., None] * torch.softmax(a, -1) + (1 - g[..., None]) * torch.softmax(s.w + s.h, -1)[:, None]
        return m * torch.bmm((p * (e * s.sg)[..., None]).reshape(W, B, -1), M.reshape(W, -1, 24))

    def potential(s, f, c, eh, m):                         # response = -d potential / d f
        M, a, e, g, b = s.parts(f, c, eh, m); hab = torch.softmax(s.w + s.h, -1)[:, None]
        cost = -(a - s.w[:, None]) / b
        return (m[..., 0] ** 2) * (g * e / b[..., 0] * torch.logsumexp(a, -1) - (1 - g) * e * (hab * cost).sum(-1)).sum(-1)

    def curvature(s, f, c, eh, m):                         # Hessian of the potential, [W, B, 24, 24]
        M, a, e, g, b = s.parts(f, c, eh, m); p = torch.softmax(a, -1); q = p * (g * e * b[..., 0])[..., None]
        W, B = f.shape[:2]; Mx = M[:, None].expand(W, B, *M.shape[1:]); r = torch.einsum('wbks,wbksh->wbkh', p, Mx)
        return torch.einsum('wbks,wbksh,wbksj->wbhj', q, Mx, Mx) - torch.einsum('wbk,wbkh,wbkj->wbhj', (g * e * b[..., 0]), r, r)


class MLPResponse(nn.Module):
    """unstructured response with the same inputs"""
    def __init__(s, W, h=96): super().__init__(); s.a, s.b, s.c = Lin(W, 24 + 9 + 1, h), Lin(W, h, h), Lin(W, h, 24, .1)

    def forward(s, f, c, eh, m): return m * s.c(F.silu(s.b(F.silu(s.a(torch.cat([f / m - 1, c, eh.mean(-1, keepdim=True)], -1))))))


class HourlyResponse(nn.Module):
    """price-responsive load in the style of inverse optimisation: each hour has blocks of demand with their own marginal utilities, hours do not exchange energy"""
    def __init__(s, W, K=6): super().__init__(); s.e = nn.Parameter(torch.full((W, K, 24), -3.)); s.u = nn.Parameter(torch.linspace(.5, 1.6, K)[None, :, None].repeat(W, 1, 24)); s.b = nn.Parameter(torch.full((W, K, 1), 2.))

    def forward(s, f, c, eh, m): return m * (F.softplus(s.e)[:, None] * torch.sigmoid(torch.exp(s.b)[:, None] * (s.u[:, None] - (f / m)[:, :, None]))).sum(2)


class Echo(nn.Module):
    """quiet-load forecaster + crowd; `clean` removes the echo of past broadcasts from the history"""
    def __init__(s, W, base=Blend, crowd=Crowd, clean=True, **kw): super().__init__(); s.g = base(W); s.r = crowd(W, **kw); s.clean = clean

    def quiet(s, z):
        if not s.clean: return z['yh'].flatten(2)
        W, B, D, _ = z['yh'].shape; fl = lambda a: a.reshape(W, B * D, *a.shape[3:]); return (z['yh'] - s.r(fl(z['fh']), fl(z['ch']), fl(z['eh']), fl(z['mh'])).reshape(W, B, D, 24)).flatten(2)

    def base(s, z): return s.g(s.quiet(z), z['c'])

    def forward(s, z, f): return s.base(z) + s.r(f, z['c'], z['e'], z['m'])


class EchoTwo(Echo):
    """part a of the crowd reads the public forecast g of another provider from its first day on: response = (1 - a) R(f) + a R(g)"""
    def __init__(s, W, **kw): super().__init__(W, **kw); s.al = nn.Parameter(torch.full((W, 1), -3.))

    def share(s, on): return torch.sigmoid(s.al)[:, :, None] * on

    def mixed(s, f, g, on, c, e, m): a = s.share(on); return (1 - a) * s.r(f, c, e, m) + a * s.r(g, c, e, m)

    def quiet(s, z):
        W, B, D, _ = z['yh'].shape; fl = lambda a: a.reshape(W, B * D, *a.shape[3:]); return (z['yh'] - s.mixed(fl(z['fh']), fl(z['gh']), fl(z['onh']), fl(z['ch']), fl(z['eh']), fl(z['mh'])).reshape(W, B, D, 24)).flatten(2)

    def forward(s, z, f): return s.base(z) + s.mixed(f, z['g'], z['on'], z['c'], z['e'], z['m'])


class Scaled(nn.Module):
    """a crowd with all energies multiplied by a known factor: still convex"""
    def __init__(s, r, k): super().__init__(); s.r0, s.k = r, k

    def forward(s, *a): return s.k * s.r0(*a)

    def potential(s, *a): return s.k[..., 0] * s.r0.potential(*a)

    def curvature(s, *a): return s.k[..., None] * s.r0.curvature(*a)


# ------------------------------------------------------------------ equilibrium: the published forecast is the proximal point of the quiet load
@torch.no_grad()
def prox(r, q, c, eh, m, f0=None, it=40, tol=1e-6, trace=None):
    """argmin_f 1/2 |f - q|^2 + potential(f); Newton with backtracking, strongly convex so the answer is unique"""
    f = (q + r(q, c, eh, m)).clamp(min=.05) if f0 is None else f0.clone(); I = torch.eye(24)
    J = lambda f: .5 * ((f - q) ** 2).sum(-1) + r.potential(f, c, eh, m)
    j = J(f)
    for k in range(it):
        gr = f - q - r(f, c, eh, m)
        if trace is not None: trace.append(gr.norm(dim=-1).clone())
        if gr.abs().max() < tol: break
        d = torch.linalg.solve(I + r.curvature(f, c, eh, m), gr[..., None])[..., 0]; st = torch.ones(f.shape[:2]); sl = (gr * d).sum(-1)
        for _ in range(14):
            n = f - st[..., None] * d; jn = J(n); bad = jn > j - 1e-4 * st * sl + 1e-7
            if not bad.any(): break
            st = torch.where(bad, st * .5, st)
        f = f - st[..., None] * d; j = J(f)
    return f


@torch.no_grad()
def iterate(h, q, f0, it=80, damp=.5):
    """damped fixed-point search f <- (1 - damp) f + damp (q + h(f)); keeps the iterate with the smallest gap"""
    f = f0; best, bg = f, torch.full(f.shape[:2], 1e9)
    for _ in range(it): n = q + h(f); gap = (n - f).abs().mean(-1); best = torch.where((gap < bg)[..., None], f, best); bg = torch.minimum(gap, bg); f = (1 - damp) * f + damp * n
    return best


# ------------------------------------------------------------------ data access and training
class Data:
    """loads Y, broadcasts F and calendars C of all worlds; batches never touch days after `end`"""
    J = 14

    def __init__(s, Y, Fc, C): s.Y, s.F, s.C = t_(Y), t_(Fc), t_(C); s.err()

    def err(s): s.E = ((s.Y - s.F).abs().mean(-1) / s.Y.mean(-1).clamp(min=1e-3))

    def put(s, d, y=None, f=None):
        if f is not None: s.F[:, d] = t_(f)
        if y is not None: s.Y[:, d] = t_(y); s.E[:, d] = (s.Y[:, d] - s.F[:, d]).abs().mean(-1) / s.Y[:, d].mean(-1)

    def x(s, ds): i = torch.as_tensor(ds)[:, None] + torch.arange(-7, 0); return s.Y[:, i].flatten(2), s.C[:, ds]

    def e(s, i): j = (i[..., None] - 1 - torch.arange(s.J)).clamp(min=8); return s.E[:, j]

    def level(s, i): return s.Y[:, (i[..., None] - torch.arange(1, 8)).clamp(min=0)].mean((-1, -2))[..., None]

    def z(s, ds):
        ds = torch.as_tensor(ds); i = ds[:, None] + torch.arange(-7, 0)
        z = dict(yh=s.Y[:, i], fh=s.F[:, i], ch=s.C[:, i], eh=s.e(i), mh=s.level(i), c=s.C[:, ds], e=s.e(ds), m=s.level(ds)); r0 = getattr(s, 'rival_from', None)
        if r0 is not None: W = len(s.Y); on = lambda k: (k >= r0).float()[None, ..., None].expand(W, *k.shape, 1); z.update(gh=s.Y[:, (i - 7).clamp(min=0)], g=s.Y[:, ds - 7], onh=on(i), on=on(ds))
        return z


def fit(net, loss_fn, ds, steps, lr, groups=None, bs=32, wd=1e-3, seed=0, clip=1., recent=None):
    """AdamW with cosine decay; the loss is summed over worlds, so every world is trained on its own; gradients are clipped per world"""
    gen = torch.Generator().manual_seed(seed); op = torch.optim.AdamW(groups or net.parameters(), lr, weight_decay=wd); sch = torch.optim.lr_scheduler.CosineAnnealingLR(op, steps); net.train(); ds = torch.as_tensor(ds)
    ps = [p for p in net.parameters()]; W = ps[0].shape[0]
    for _ in range(steps):
        i = ds[torch.randint(len(ds), (bs,), generator=gen)]; l = loss_fn(net, i); op.zero_grad(); l.backward()
        if clip:
            n = torch.zeros(W)
            for p in ps:
                if p.grad is not None and p.shape[0] == W: n += p.grad.reshape(W, -1).pow(2).sum(1)
            k = (clip / (n.sqrt() + 1e-6)).clamp(max=1.)
            for p in ps:
                if p.grad is not None and p.shape[0] == W: p.grad *= k.reshape(-1, *[1] * (p.dim() - 1))
        op.step(); sch.step()
    net.eval(); return net


hub = lambda p, y: F.smooth_l1_loss(p, y, beta=.05, reduction='none').mean((1, 2)).sum()
