"""The eight figures at print size (7.16 in wide). python figures.py [1 2 ... 8]  -> figures/fig*.pdf
Reads figures/figure_data.npz (written by figure_data.py) and fonts/Inter-*.ttf. Fig. 2, the overview of the method, uses no data."""
import os, sys, itertools, numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt, matplotlib.font_manager as fm, matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb, to_hex
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon, PathPatch, FancyArrowPatch, Arc
from matplotlib.path import Path
from matplotlib.textpath import TextPath
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); W = 7.16; D = np.load(HERE + '/figures/figure_data.npz') if os.path.exists(HERE + '/figures/figure_data.npz') else None
fm.fontManager.ttflist = [e for e in fm.fontManager.ttflist if e.name != 'Inter']
for w_ in ('Regular', 'Italic', 'SemiBold', 'Bold'): fm.fontManager.addfont(f'{HERE}/fonts/Inter-{w_}.ttf')
INK, NAVY, BRICK, OCHRE, TEAL, PLUM, SLATE, STONE, SKY, OLIVE = '#22262B', '#1F3A5F', '#A23B2A', '#BF8526', '#2F7571', '#6B4A6E', '#5C6B80', '#9C9588', '#7396BC', '#74824A'
SAND, GRID, SPINE = '#F4ECDB', '#E6E3DC', '#4A4F57'
BASE, SMALL, TICK, BIG = 8.7, 8., 7.8, 10.
mpl.rcParams.update({'font.family': 'Inter', 'font.size': BASE, 'axes.labelsize': BASE, 'legend.fontsize': SMALL, 'xtick.labelsize': TICK, 'ytick.labelsize': TICK, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Inter', 'mathtext.it': 'Inter:italic', 'mathtext.bf': 'Inter:bold', 'mathtext.cal': 'Inter:italic',
    'axes.edgecolor': SPINE, 'axes.linewidth': .7, 'xtick.color': '#33383F', 'ytick.color': '#33383F', 'text.color': INK, 'axes.labelcolor': INK, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8, 'axes.labelpad': 1.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.axisbelow': True, 'hatch.linewidth': .5, 'savefig.dpi': 600})
# one colour, line pattern and marker per method in every figure
ST = {'ECHO': (BRICK, '-', 'o', 2.), 'ECHO + Chronos-2': ('#5E1D16', (0, (6, 1.1)), 'h', 1.6), 'Damped Chronos-2': ('#2E6FA3', (0, (2.6, 1.1)), 'X', 1.4), 'Linear plug-in': (OCHRE, (0, (5, 1.4)), 's', 1.3), 'Inverse optimisation': (TEAL, (0, (1.3, 1.1)), '^', 1.4), 'Neural plug-in': (PLUM, (0, (5, 1.2, 1.2, 1.2)), 'D', 1.25), 'LightGBM': (SKY, (0, (8, 1.6)), 'v', 1.3), 'Chronos-2': (OLIVE, '-', 'P', 1.2), 'iTransformer': (SLATE, '-', '<', 1.2), 'Last week': (STONE, (0, (2.6, 1.3)), 'p', 1.3)}
NM = {'Damped Chronos-2': 'damped Chronos-2', 'Inverse optimisation': 'inverse optimization', 'Neural plug-in': 'neural', 'Linear plug-in': 'linear response', 'Last week': 'last week'}


def mix(a, b, t): a, b = np.array(to_rgb(a)), np.array(to_rgb(b)); return to_hex(a * (1 - t) + b * t)
def light(c, t=.8): return mix(c, '#FFFFFF', t)
def dark(c, t=.28): return mix(c, '#000000', t)
def cmap(*c): return LinearSegmentedColormap.from_list('c', c)
SEQ = cmap('#FBF8F1', '#EAD9B5', '#D9AE6C', '#BE6B45', '#8C2F2B', '#4F1A2B'); BLUE = cmap('#D3DFEA', '#86A6C4', '#3F6A96', '#1F3A5F'); DIV = cmap('#16304F', '#3F6A96', '#A9C0D6', '#F8F5EE', '#E3B7A6', '#B4533F', '#7A1F1C')
def at(fig, x, y, w, h, **k): a, b = fig.get_size_inches(); return fig.add_axes([x / a, y / b, w / a, h / b], **k)
def tx(fig, x, y, s, size=BASE, **k): a, b = fig.get_size_inches(); return fig.text(x / a, y / b, s, fontsize=size, **k)
def letter(fig, x, y, s): return tx(fig, x, y, f'({s})', BIG, fontweight='bold', va='baseline')
def grid(ax, axis='y'): ax.grid(axis=axis, color=GRID, lw=.6, zorder=0)


def fade(ax, x, y, c, lo, a=.3, n=60):
    p = Polygon(np.r_[np.c_[x, y], [[x[-1], lo], [x[0], lo]]], closed=True, fc='none', ec='none', transform=ax.transData); ax.add_patch(p); r = np.ones((n, 1, 4)); r[..., :3] = to_rgb(c); r[..., 3] = np.linspace(0, a, n)[:, None]
    lim = ax.get_xlim(), ax.get_ylim(); im = ax.imshow(r, extent=[min(x), max(x), lo, np.nanmax(y)], origin='lower', aspect='auto', zorder=.7, interpolation='bicubic'); im.set_clip_path(p); ax.set_xlim(lim[0]); ax.set_ylim(lim[1])


def line(ax, x, y, m, every=1, ms=3.6, **k): c, ls, mk, lw = ST[m]; ax.plot(x, y, color=c, ls=ls, lw=lw, marker=mk, markevery=every, ms=ms, mfc='white', mec=c, mew=.9, zorder=6 if m == 'ECHO' else 3, **k)


def legend(fig, ms, x, y, gap=.9, hl=2.7):
    H = [Line2D([], [], color=ST[m][0], ls=ST[m][1], lw=ST[m][3], marker=ST[m][2], ms=3.8, mfc='white', mec=ST[m][0], mew=.9) for m in ms]; w, h = fig.get_size_inches()
    L = fig.legend(H, [NM.get(m, m) for m in ms], loc='center left', bbox_to_anchor=(x / w, y / h), ncol=len(ms), columnspacing=gap, handlelength=hl, handletextpad=.4, borderaxespad=0, borderpad=0)
    for t, m in zip(L.get_texts(), ms): t.set_color(dark(ST[m][0])); t.set_fontweight('semibold' if m == 'ECHO' else 'normal')


def ink(t, r):
    """box of the drawn glyphs, without the empty line height"""
    b = t.get_window_extent(r); s = t.get_text(); k = r.points_to_pixels(1.)
    if '$' in s or '\n' in s or round(t.get_rotation()) % 90: return b.x0, b.y0, b.x1, b.y1
    e = TextPath((0, 0), s, size=t.get_fontsize(), prop=t.get_fontproperties()).get_extents(); d = r.get_text_width_height_descent('lp', t.get_fontproperties(), False)[2]
    return (b.x0, b.y0 + d + k * e.y0, b.x1, b.y0 + d + k * e.y1) if round(t.get_rotation()) == 0 else (b.x1 - d - k * e.y1, b.y0, b.x1 - d - k * e.y0, b.y1)


def check(fig, name, pad=.3):
    """texts that touch, leave the canvas, or fall outside 7.5 to 10 pt"""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); T = []; out = []; w, h = fig.canvas.get_width_height()
    for t in fig.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text().strip() and (t.axes is None or t.axes.get_visible()) and t.get_window_extent(r).width >= 1: T.append((t.get_text().replace('\n', ' ')[:28], ink(t, r), t.get_fontsize()))
    for i, (s, b, z) in enumerate(T):
        if b[0] < 0 or b[1] < 0 or b[2] > w or b[3] > h: out.append(('outside', s))
        if not 7.45 < z < 10.05: out.append(('size', s, z))
        out += [('overlap', s, u) for u, c, _ in T[i + 1:] if min(b[2], c[2]) - max(b[0], c[0]) > pad and min(b[3], c[3]) - max(b[1], c[1]) > pad]
    a, b = fig.get_size_inches(); print(f'{name}: {a:.2f} x {b:.2f} in, ratio {a / b:.2f},', out or 'clean')


def save(fig, name): check(fig, name); os.makedirs(HERE + '/figures', exist_ok=True); fig.savefig(f'{HERE}/figures/{name}.pdf'); plt.close(fig)


# ====================================================================== Fig. 2, method
def fig2():
    H = 2.66; rng = np.random.default_rng(3); fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W * 100); ax.set_ylim(0, H * 100); ax.axis('off'); hrs = np.arange(24); CL = ['#1F3A5F', '#3F6A96', '#6E8FB0', '#6B4A6E', '#BF8526']; FE = ['#2F7571', '#6FA39F']

    def text(x, y, s, size=SMALL, c=INK, ha='left', va='center', w='normal', **k): return ax.text(x, y, s, fontsize=size, color=c, ha=ha, va=va, fontweight=w, **k)
    def box(x, y, w, h, c): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=5', fc='white', ec=c, lw=.9, zorder=2))
    def band(y, h, c): ax.add_patch(FancyBboxPatch((1, y), 714, h, boxstyle='round,pad=0,rounding_size=6', fc=c, ec='none', zorder=0))

    def arrow(pts, c, lw=1.3, ls='-', head=6., r=5.):
        P = [np.array(p, float) for p in pts]; v, k = [P[0]], [Path.MOVETO]
        for a, b, d in zip(P[:-2], P[1:-1], P[2:]): u1, u2 = (b - a) / np.linalg.norm(b - a), (d - b) / np.linalg.norm(d - b); q = min(r, np.linalg.norm(b - a) / 2, np.linalg.norm(d - b) / 2); v += [b - u1 * q, b, b + u2 * q]; k += [Path.LINETO, Path.CURVE3, Path.CURVE3]
        v.append(P[-1]); k.append(Path.LINETO); ax.add_patch(FancyArrowPatch(path=Path(v, k), arrowstyle=f'-|>,head_length={head * .55},head_width={head * .3}', mutation_scale=1, color=c, lw=lw, ls=ls, zorder=6, capstyle='round', joinstyle='round', shrinkA=0, shrinkB=0))

    def curve(x, y, w, h, v, c, lw=1.2, fill=None, z=4, lo=None, hi=None):
        v = np.asarray(v, float); lo = v.min() if lo is None else lo; hi = v.max() if hi is None else hi; xs = x + np.linspace(0, w, len(v)); ys = y + (v - lo) / (hi - lo) * h
        if fill: ax.fill_between(xs, y, ys, color=fill, lw=0, zorder=z - .5, alpha=.9)
        ax.plot(xs, ys, color=c, lw=lw, zorder=z, solid_capstyle='round'); return xs, ys

    def link(a, b, c, lw=.6, al=.5, bend=.5, z=3): (x0, y0), (x1, y1) = a, b; m = x0 + (x1 - x0) * bend; ax.add_patch(PathPatch(Path([(x0, y0), (m, y0), (m, y1), (x1, y1)], [1, 4, 4, 4]), fc='none', ec=c, lw=lw, alpha=al, zorder=z, capstyle='round'))

    day = 1 + .28 * np.sin((hrs - 3) / 24 * 2 * np.pi + 1.2) + .13 * np.sin(hrs / 24 * 4 * np.pi + .3); week = np.concatenate([day * (1 + .04 * rng.standard_normal()) + .02 * rng.standard_normal(24) for _ in range(7)]); rush = .42 * np.exp(-.5 * ((hrs - 15) / 1.8) ** 2) + .16 * np.exp(-.5 * ((hrs - 3) / 2.2) ** 2)
    zb, zt, yb, yt = 17, 113, 138, 246; band(yb - 5, H * 100 - yb + 4, '#EFF3F7'); band(1, zt + 4, '#F8F3E8')

    def pair(x, y, a, b, c): t = text(x, y, a, BASE, c, w='bold'); fig.canvas.draw(); e = t.get_window_extent().transformed(ax.transData.inverted()); text(e.x1 + 5, y, b, BASE, c)
    pair(9, 258.4, 'Each day at noon', 'the operator computes the forecast that agrees with the response it has learned', NAVY); pair(9, 9, 'During the day', 'the devices read the forecast, move, and create the load from which the operator learns', '#735417')
    tt, th = yt - 8, zt - 8.3
    # last seven days
    box(8, yb, 94, yt - yb, NAVY); text(55, tt, 'Past days', BASE, NAVY, 'center', w='semibold'); echo = np.concatenate([rush * a for a in (1, .7, 1.1, .5, .9, 1.2, .8)]); y7 = week + echo; f7 = week + np.roll(echo, 5) * .8; miss = np.abs(y7 - f7)
    for k, (s, v, c, fl) in enumerate((('load $y$', y7, NAVY, light(NAVY, .84)), ('forecast $f$', f7, BRICK, light(BRICK, .86)), ('error $e$', miss, dark(OCHRE, .2), None))):
        y0 = 143 + (2 - k) * 29.7; ax.add_patch(Rectangle((12, y0), 86, 17.8, fc='#F8F9FA', ec='none', zorder=2.5)); text(12, y0 + 23.2, s, SMALL, c)
        if k < 2: curve(12, y0 + .8, 86, 16.4, v, c, 1., fl)
        else: q = miss.reshape(-1, 6).mean(1); q /= q.max(); ax.bar(12 + (np.arange(28) + .5) * 86 / 28, q * 16.4, 86 / 28 * .72, y0 + .8, color=OCHRE, zorder=4, lw=0)
        for d in range(1, 7): ax.plot([12 + 86 * d / 7] * 2, [y0, y0 + 17.8], color='white', lw=.8, zorder=4.5)
    # response model
    X0 = 120; box(X0, yb, 232, yt - yb, PLUM); text(X0 + 6, tt, 'Convex response model', BASE, PLUM, w='semibold'); text(X0 + 227, tt, r'$R(f)=-\nabla\Phi(f)$', BASE, PLUM, 'right'); cx = dict(win=X0 + 27, run=X0 + 89, cho=X0 + 116, en=X0 + 163); wins = [np.exp(-.5 * ((hrs - m) / s) ** 2) for m, s in ((15, 3), (4, 3), (11, 7), (17, 2.4), (8, 3), (6, 1.8), (20, 2.5))]; hy = yt - 20.3
    for s, x in (('permitted', cx['win'] + 27), ('time', cx['run'] + 11), ('start', cx['cho'] + 19), ('size', cx['en'] + 6)): text(x, hy, s, SMALL, SLATE, 'center')
    cols = CL + FE; ry = [214.6 - 10.85 * i - (4 if i > 4 else 0) for i in range(7)]; Rx, Ry0, Rh = X0 + 197, 142, 77; tot = np.zeros(24); sz = (4.4, 3.3, 4.8, 2.7, 3.9, 3.1, 3.7)
    for i, (y, c, w_) in enumerate(zip(ry, cols, wins)):
        ax.imshow(w_[None], extent=[cx['win'], cx['win'] + 54, y - 4.1, y + 4.1], cmap=cmap(light(c, .9), c), aspect='auto', zorder=3)
        for g in range(1, 24): ax.plot([cx['win'] + 54 * g / 24] * 2, [y - 4.1, y + 4.1], color='white', lw=.35, zorder=3.5)
        n = (3, 2, 4, 1, 3, 2, 2)[i]
        for j in range(4): ax.add_patch(Rectangle((cx['run'] + j * 4.6, y - 3.2), 3.8, 6.4, fc=c if j < n else light(c, .84), ec='none', zorder=3))
        p = w_ * np.exp(-3.5 * day * (1 if i < 5 else -1)); p /= p.max(); curve(cx['cho'], y - 4.1, 46, 8.6, p, c, 1., fill=light(c, .72)); ax.add_patch(Circle((cx['en'] + 7, y), sz[i], fc=c, ec='none', zorder=5)); v = np.convolve(p, np.ones(n) / n, 'same') * (4.6, 3.4, 5., 2.8, 4., 3.2, 3.8)[i] * (1 if i < 5 else -.55); tot += v
        for h in range(24):
            if abs(v[h]) > .35: link((cx['en'] + 12, y), (Rx, Ry0 + (h + .5) * Rh / 24), c, .3 + .13 * abs(v[h]), .42, .55)
    text(X0 + 9, np.mean(ry[:5]) + 5.5, 'consume', SMALL, CL[0], 'center', rotation=90); text(X0 + 9, np.mean(ry[5:]) + 5.5, 'return', SMALL, FE[0], 'center', rotation=90)
    for y0, y1, c in ((ry[4] - 4.4, ry[0] + 4.4, CL[0]), (ry[6] - 4.4, ry[5] + 4.4, FE[0])): ax.plot([X0 + 20, X0 + 17, X0 + 17, X0 + 20], [y0, y0, y1, y1], color=c, lw=.9, zorder=4)
    zero = Rx + 6; ax.plot([zero, zero], [Ry0, Ry0 + Rh], color=SLATE, lw=.7, zorder=5)
    for h in range(24): ax.barh(Ry0 + (h + .5) * Rh / 24, tot[h] * 1.75, Rh / 24 * .74, zero, color=PLUM if tot[h] > 0 else FE[0], zorder=5, lw=0)
    text(Rx + 17, hy - 1.2, '$R(f)$', SMALL, PLUM, 'center')
    # past loads without the response, calendar
    X1 = 370; box(X1, yb, 87, yt - yb, TEAL); text(X1 + 43.5, tt, 'Subtraction', BASE, TEAL, 'center', w='semibold'); a, b = curve(X1 + 6, 194, 75, 36, y7[:72], STONE, .9, lo=.55, hi=1.95); c_, d_ = curve(X1 + 6, 194, 75, 36, week[:72], TEAL, 1.4, lo=.55, hi=1.95, z=5); ax.fill_between(a, d_, b, color=light(PLUM, .62), lw=0, zorder=3)
    text(X1 + 43.5, 188.6, r'$\tilde q=y-R(f)$', SMALL, TEAL, 'center'); ax.plot([X1 + 6, X1 + 81], [181.8, 181.8], color='#D9DDE2', lw=.7, zorder=4); text(X1 + 43.5, 175, 'calendar $c$', SMALL, SLATE, 'center')
    for i in range(7): ax.add_patch(FancyBboxPatch((X1 + 7 + i * 10.6, 160.5), 8.8, 7.6, boxstyle='round,pad=0,rounding_size=1.4', fc=OCHRE if i == 2 else light(OCHRE, .8), ec='none', zorder=4))
    s_ = np.linspace(0, 2 * np.pi, 60); ax.plot(X1 + 7 + s_ / (2 * np.pi) * 73, 149.6 + 6 * np.sin(s_), color=OCHRE, lw=1.1, zorder=4); ax.plot(X1 + 7 + s_ / (2 * np.pi) * 73, 149.6 + 6 * np.cos(s_), color=OCHRE, lw=1.1, ls=(0, (2, 1.4)), zorder=4)
    # forecaster
    X2 = 475; box(X2, yb, 100, yt - yb, NAVY); text(X2 + 50, tt, 'Base forecaster', BASE, NAVY, 'center', w='semibold'); lay = [(X2 + 9, 11), (X2 + 30, 8), (X2 + 51, 8), (X2 + 72, 11)]; pos = [[(x, 142.5 + (i + .5) * 88 / n) for i in range(n)] for x, n in lay]
    for q0, q1, c in zip(pos[:-1], pos[1:], (TEAL, SKY, BRICK)):
        for u in q0:
            for v in q1: ax.plot([u[0], v[0]], [u[1], v[1]], color=c, lw=.35, alpha=float(rng.uniform(.12, .55)), zorder=3)
    for q, c in zip(pos, (TEAL, NAVY, NAVY, BRICK)):
        for u in q: ax.add_patch(Circle(u, 2.5, fc=light(c, float(rng.uniform(.1, .7))), ec=c, lw=.6, zorder=5))
    vv = np.interp(np.linspace(0, 23, 11), hrs, day); vv = (vv - vv.min()) / np.ptp(vv)
    for u, v in zip(pos[-1], vv): ax.barh(u[1], 4 + 15 * v, 5.2, u[0] + 4, color=light(BRICK, .35), lw=0, zorder=4)
    # equilibrium solver
    X3 = 593; box(X3, yb, 116, yt - yb, BRICK); text(X3 + 58, tt, 'Equilibrium solver', BASE, BRICK, 'center', w='semibold'); gx, gy = np.meshgrid(np.linspace(-1, 1, 220), np.linspace(-1, 1, 160)); an = .55; u, v = (gx - .28) * np.cos(an) + (gy + .12) * np.sin(an), -(gx - .28) * np.sin(an) + (gy + .12) * np.cos(an); J = u ** 2 * .9 + v ** 2 * 3.2 + .35 * np.log(np.exp(2.2 * u) + np.exp(-3 * v) + 1); e0, e1 = 159, 230.5; ext = [X3 + 4, X3 + 112, e0, e1]; lv = np.quantile(J, np.linspace(0, 1, 12)); X_, Y_ = np.linspace(ext[0], ext[1], 220), np.linspace(e0, e1, 160)
    ax.contourf(X_, Y_, J, levels=lv, cmap=cmap('#FFFFFF', '#F8ECE5', '#F1DACE', '#E9CABB'), zorder=2.6); ax.contour(X_, Y_, J, levels=lv[1:-1], colors=[mix(BRICK, '#FFFFFF', .5)], linewidths=.5, zorder=2.7); m_ = lambda y: e0 + (y - 181) * (e1 - e0) / 87; ij = np.unravel_index(J.argmin(), J.shape); star = (X_[ij[1]], Y_[ij[0]])
    pth = np.array([(X3 + 17, m_(258)), (X3 + 41, m_(246)), (X3 + 57, m_(228)), (X3 + 67, m_(222)), star]); ax.plot(*pth.T, color=INK, lw=1.2, zorder=6); ax.scatter(*pth[:3].T, s=13, fc='white', ec=INK, lw=1., zorder=7); ax.scatter(*star, s=80, marker='*', fc=BRICK, ec='white', lw=.6, zorder=8)
    osc = np.array([(X3 + 17, m_(258)), (X3 + 100, m_(199)), (X3 + 20, m_(238)), (X3 + 104, m_(212)), (X3 + 17, m_(217))]); ax.plot(*osc.T, color=SLATE, lw=.8, ls=(0, (2, 2)), zorder=5); text(X3 + 7.5, 211.5, r'$\hat q$', BASE, INK, 'left'); text(star[0] + 7, star[1] + 4.5, r'$f$', BIG, BRICK, 'left', zorder=9); text(X3 + 109, 164.6, 'repeated corrections', SMALL, dark(SLATE, .15), 'right', zorder=9).set_path_effects([pe.withStroke(linewidth=2.4, foreground='#FAF1EC')]); text(X3 + 58, 149, r'$\min\;\frac{1}{2}\|f-\hat q\|^2+\Phi(f)$', BASE, INK, 'center')
    # broadcast
    Y5 = 607; box(Y5, zb, 102, zt - zb, BRICK); text(Y5 + 51, th, 'Broadcast', BASE, BRICK, 'center', w='semibold'); fst = day + .5 * rush; curve(Y5 + 36, 22, 60, 56, fst, BRICK, 1.9, light(BRICK, .84), lo=.45); text(Y5 + 66, 88, r'forecast $f$', SMALL, BRICK, 'center'); mx, my, mh = Y5 + 18, 22, 48; ax.plot([mx - 6, mx, mx + 6], [my, my + mh, my], color=INK, lw=1.2, zorder=5, solid_joinstyle='round')
    for q in (.25, .5, .75): ax.plot([mx - 6 * (1 - q), mx + 6 * (1 - q)], [my + mh * q] * 2, color=INK, lw=.9, zorder=5)
    for s in (-1, 1): ax.plot([mx + 4.5 * s, mx - 3 * s], [my + mh / 4, my + mh / 2], color=INK, lw=.7, zorder=5)
    ax.add_patch(Circle((mx, my + mh + 2), 2.6, fc=BRICK, ec='none', zorder=6))
    for r_ in (6, 10, 14): [ax.add_patch(Arc((mx, my + mh + 2), 2 * r_, 2 * r_, theta1=t0, theta2=t1, color=BRICK, lw=1.1, alpha=1 - r_ / 22, zorder=5)) for t0, t1 in ((115, 245), (-50 if r_ > 7 else -65, 65))]
    # devices
    Y4 = 379; box(Y4, zb, 204, zt - zb, OCHRE); text(Y4 + 102, th, 'Devices use their cheapest hours', BASE, '#805712', 'center', w='semibold'); lanes = [('ev', 3, 17, 11, 3, CL[1]), ('ev', 6, 20, 15, 4, CL[0]), ('tank', 9, 19, 14, 2, CL[4]), ('tank', 0, 24, 16, 2, CL[4]), ('wash', 5, 12, 5, 3, PLUM), ('wash', 8, 20, 17, 2, PLUM), ('batt', 0, 24, 14, 3, FE[0])]; lx, lw_, lh, l0, hh = Y4 + 27, 171, 11.45, 92.3, 4.2; ly = [l0 - i * lh for i in range(7)]; mid = ly[3]
    for y, (ic, a0, a1, s0, n, c) in zip(ly, lanes):
        ax.add_patch(Rectangle((lx, y - hh), lw_, 2 * hh, fc='#F6F4EF', ec='none', zorder=2.5)); ax.add_patch(FancyBboxPatch((lx + a0 * lw_ / 24, y - hh), (a1 - a0) * lw_ / 24, 2 * hh, boxstyle='round,pad=0,rounding_size=2', fc=light(c, .74), ec='none', zorder=3))
        for g in range(1, 24): ax.plot([lx + g * lw_ / 24] * 2, [y - hh, y + hh], color='white', lw=.4, zorder=3.4)
        ax.add_patch(FancyBboxPatch((lx + s0 * lw_ / 24, y - hh), n * lw_ / 24, 2 * hh, boxstyle='round,pad=0,rounding_size=2', fc=c, ec='white', lw=.5, zorder=4)); ix = Y4 + 13; k = dict(ec=c, fc=light(c, .8), lw=.9, zorder=5)
        if ic == 'batt': ax.add_patch(FancyBboxPatch((lx + 7 * lw_ / 24, y - hh), 2 * lw_ / 24, 2 * hh, boxstyle='round,pad=0,rounding_size=2', fc='white', ec=c, lw=.9, hatch='////', zorder=4))
        if ic == 'ev':
            ax.add_patch(Polygon([(ix - 7, y - 2.4), (ix - 7, y + .6), (ix - 4, y + 1.2), (ix - 2, y + 4.2), (ix + 3, y + 4.2), (ix + 5, y + 1.2), (ix + 7, y + .6), (ix + 7, y - 2.4)], joinstyle='round', **k))
            for o in (-3.8, 3.8): ax.add_patch(Circle((ix + o, y - 2.7), 1.7, fc='white', ec=c, lw=.9, zorder=6))
        elif ic == 'tank': ax.add_patch(FancyBboxPatch((ix - 3.6, y - 4.2), 7.2, 8.4, boxstyle='round,pad=0,rounding_size=2.6', **k)); ax.plot([ix - 1.8, ix - .6, ix + .6, ix + 1.8], [y - 1, y + 1, y - 1, y + 1], color=c, lw=.8, zorder=6)
        elif ic == 'wash': ax.add_patch(FancyBboxPatch((ix - 4.2, y - 4.2), 8.4, 8.4, boxstyle='round,pad=0,rounding_size=1.2', **k)); ax.add_patch(Circle((ix, y - .8), 2.4, fc='white', ec=c, lw=.9, zorder=6)); ax.plot([ix - 3, ix - 1], [y + 2.9] * 2, color=c, lw=.8, zorder=6)
        else: ax.add_patch(FancyBboxPatch((ix - 6, y - 3.4), 11, 6.8, boxstyle='round,pad=0,rounding_size=1.2', **k)); ax.add_patch(Rectangle((ix + 5.2, y - 1.5), 1.4, 3, fc=c, ec='none', zorder=6)); ax.add_patch(Rectangle((ix - 4.6, y - 2), 5.6, 4, fc=c, ec='none', zorder=6, alpha=.75))
        link((Y5 - 5, mid), (Y4 + 205, y), BRICK, .9, .65, .5, 6); ax.add_patch(Polygon([(Y4 + 204, y), (Y4 + 208.5, y + 2.1), (Y4 + 208.5, y - 2.1)], fc=BRICK, ec='none', alpha=.85, zorder=6.5))
    # actual load
    Y3 = 249; box(Y3, zb, 108, zt - zb, NAVY); text(Y3 + 54, th, 'Actual load', BASE, NAVY, 'center', w='semibold'); xs = Y3 + 7 + np.arange(24) * 94 / 23; bs = lambda v: 21 + (v - .3) * 53; st = [rush * .55 * w_ for w_ in (.45, .3, .25)]; cum = day.copy(); ax.fill_between(xs, bs(.3), bs(cum), color='#DBE2EA', lw=0, zorder=3)
    for s_, c in zip(st, (CL[1], CL[4], PLUM)): ax.fill_between(xs, bs(cum), bs(cum + s_), color=c, alpha=.8, lw=0, zorder=3); cum = cum + s_
    ax.plot(xs, bs(cum), color=NAVY, lw=1.2, zorder=4); ax.plot(xs, bs(day + .5 * rush), color=BRICK, lw=1.7, ls=(0, (3, 1.6)), zorder=5); text(Y3 + 54, 29, 'other load', SMALL, SLATE, 'center', zorder=6); text(Y3 + 101, 91.5, r'$y\approx f$', SMALL, NAVY, 'right'); text(Y3 + 78, 77.5, 'devices', SMALL, CL[1], 'center')
    for y, (*_, c) in zip(ly, lanes): link((Y4, y), (Y3 + 114, mid), c, .9, .7, .5, 6)
    ax.add_patch(Polygon([(Y3 + 108, mid), (Y3 + 114, mid + 3), (Y3 + 114, mid - 3)], fc=NAVY, ec='none', zorder=7))
    # participation
    Y2 = 129; box(Y2, zb, 104, zt - zb, OCHRE); text(Y2 + 52, th, 'Followers', BASE, '#805712', 'center', w='semibold'); e_ = np.linspace(0, 1, 60); a, b = curve(Y2 + 20, 34, 77, 50, 1 / (1 + np.exp(9 * (e_ - .45))), OCHRE, 1.8, light(OCHRE, .78), lo=0, hi=1); ax.plot([Y2 + 20, Y2 + 20, Y2 + 98], [90, 34, 34], color='#6B6F76', lw=.8, zorder=4); q = 17; ax.scatter(a[q], b[q], s=26, fc=BRICK, ec='white', lw=.8, zorder=7); ax.plot([a[q], a[q], Y2 + 20], [34, b[q], b[q]], color=BRICK, lw=.8, ls=(0, (2, 1.6)), zorder=6)
    for k in range(15): ax.add_patch(Circle((Y2 + 64 + 7.2 * (k % 5), 91.2 - 7.2 * (k // 5)), 2.6, fc=OCHRE if k in (0, 1, 2, 4, 5, 7, 8, 10, 11, 13) else 'white', ec=OCHRE, lw=.8, zorder=6))
    text(Y2 + 58, 25.6, 'recent error $e$', SMALL, SLATE, 'center'); text(Y2 + 10, 63, 'share $g$', SMALL, SLATE, 'center', rotation=90)
    # monthly update
    Y1 = 9; box(Y1, zb, 104, zt - zb, TEAL); text(Y1 + 52, th, 'Monthly update', BASE, TEAL, 'center', w='semibold')
    for k in range(9):
        for x, c in ((Y1 + 7, SLATE), (Y1 + 57, BRICK)): ax.add_patch(FancyBboxPatch((x + k * 1.9, 57 - k * 2.8), 25, 24, boxstyle='round,pad=0,rounding_size=1.6', fc='white', ec=light(c, .25), lw=.7, zorder=3 + k * .1))
    for x, c, v in ((Y1 + 22.2, SLATE, day + np.roll(rush, 4)), (Y1 + 72.2, BRICK, day + .5 * rush)): curve(x + 2.5, 37, 20, 17, v, c, 1.1, light(c, .8), 5)
    text(Y1 + 22, 91, 'all days', SMALL, SLATE, 'center'); text(Y1 + 69, 91, 'operation', SMALL, BRICK, 'center'); text(Y1 + 52, 25.6, 'half each', SMALL, SLATE, 'center')
    # wires
    g1, g2, g3 = 129, 125.4, 121.8; arrow([(102, 200), (120, 200)], BRICK); text(111, 207.6, '$f$', SMALL, BRICK, 'center'); arrow([(352, 214), (370, 214)], PLUM); text(361, 221.6, '$R$', SMALL, PLUM, 'center'); arrow([(457, 214), (475, 214)], TEAL); arrow([(457, 158), (475, 158)], OCHRE); arrow([(575, 195), (593, 195)], BRICK); text(584, 203.6, r'$\hat q$', SMALL, BRICK, 'center')
    arrow([(657, yb), (657, zt)], BRICK, 2.2, head=8.5); text(666, 125.2, 'publish', SMALL, BRICK); arrow([(94, yb), (94, g1), (413, g1), (413, yb)], NAVY, 1.2, r=4); arrow([(303, zt), (303, g3), (80, g3), (80, yb)], NAVY, 1.6, r=4); arrow([(249, 47), (233, 47)], OCHRE); arrow([(181, zt), (181, yb)], OCHRE, 1.5); arrow([(38, yb), (38, zt)], SLATE, 1.2)
    arrow([(113, 97), (121, 97), (121, g2), (236, g2), (236, yb)], TEAL, 1.2, (0, (3, 1.6)), r=4); arrow([(236, g2), (525, g2), (525, yb)], TEAL, 1.2, (0, (3, 1.6)), r=4); ax.add_patch(Circle((236, g2), 1.6, fc=TEAL, ec='none', zorder=8)); arrow([(310, yt), (310, yt + 4), (650, yt + 4), (650, yt)], PLUM, 1.4, r=3); text(640, yt + 11.9, r'potential $\Phi$', SMALL, PLUM, 'right')
    save(fig, 'fig2_method')


# ====================================================================== Fig. 1, two days of operation
def fig1():
    H = 2.49; fig = plt.figure(figsize=(W, H)); base = D['f2_base']; R = [(D['f2_Y_it'], D['f2_F_it']), (D['f2_Y_echo'], D['f2_F_echo'])]; E = [100 * (y - f) / y.mean(1, keepdims=True) for y, f in R]; hx = np.arange(24); share = .3; h0, rows = .89, (1.43, .37); d0 = int(D['f2_day'])
    for k, (e, y0, nm, c) in enumerate(zip(E, rows, ('Chronos-2 alone', 'Chronos-2 inside ECHO'), (NAVY, BRICK))):
        a = at(fig, .46, y0, 2.5, h0); im = a.pcolormesh(np.arange(181), np.arange(25), e.T, cmap=DIV, vmin=-40, vmax=40, rasterized=True); a.set_yticks([0, 6, 12, 18, 24], ['12', '18', '0', '6', '12']); a.set_xticks(range(0, 181, 30), [''] * 7 if k == 0 else [str(v) for v in range(0, 181, 30)]); a.set_ylabel('Hour'); letter(fig, .04, y0 + h0 + .045, 'ab'[k]); tx(fig, .46, y0 + h0 + .045, f'{nm}, mean error {np.abs(e).mean():.1f}%', color=c, va='baseline')
    a.set_xlabel('Day of operation'); c = at(fig, 3.02, rows[1], .075, rows[0] + h0 - rows[1]); cb = fig.colorbar(im, cax=c, ticks=[-40, -20, 0, 20, 40]); cb.outline.set_visible(False); c.set_yticklabels(['−40', '−20', '0', '20', '40']); tx(fig, 3.44, (rows[1] + rows[0] + h0) / 2, 'Actual minus forecast (%)', rotation=90, ha='center', va='center')
    for r, ((Y, F), y0) in enumerate(zip(R, rows)):
        for q in range(2):
            a = at(fig, 3.9 + q * .86, y0, .81, h0); b, y, f, xx = base[d0 + q], Y[d0 + q], F[d0 + q], hx + .5; a.fill_between(xx, 0, np.minimum(b, y), color='#DBE2EA', lw=0); a.fill_between(xx, b, y, where=y >= b - 1e-9, color=OCHRE, alpha=.9, lw=0, interpolate=True); a.fill_between(xx, y, b, where=y < b, color=TEAL, alpha=.85, lw=0, interpolate=True); a.plot(xx, f, color=BRICK, lw=1.8, ls=(0, (3.2, 1.5)), zorder=5)
            a.set_xlim(.5, 23.5); a.set_ylim(0, 2.08); a.set_yticks([0, 1, 2], ['0', '1', '2'] if q == 0 else [''] * 3); a.set_xticks([.5, 6.5, 12.5, 18.5], [[''] * 4, [['12', '18', '0', '6'], ['', '18', '0', '6']][q]][r]); a.text(.5, .05, f'day {d0 + q + 1}', transform=a.transAxes, ha='center', va='bottom', fontsize=SMALL, color='#4A5563')
            if q == 0: a.set_ylabel('Load'); letter(fig, 3.57, y0 + h0 + .045, 'cd'[r])
            if r == 1 and q == 0: a.set_xlabel('Hour of day', x=1.03)
    fig.legend([Rectangle((0, 0), 1, 1, fc='#DBE2EA'), Rectangle((0, 0), 1, 1, fc=OCHRE), Line2D([], [], color=BRICK, lw=1.8, ls=(0, (2.2, 1.2)))], ['other', 'devices', 'forecast'], loc='lower left', bbox_to_anchor=(3.88 / W, (rows[0] + h0 + .035) / H), ncol=3, columnspacing=.4, handlelength=.85, handletextpad=.25, borderaxespad=0, borderpad=0)
    ang = 2 * np.pi * ((12 + hx) % 24 + .5) / 24; dev = [(Y - base) / share for Y, _ in R]; rmax = 1.02 * max(np.clip(v[30:], 0, None).max() for v in dev); dm = .94
    for r, (v, y0, c) in enumerate(zip(dev, (rows[0] - .03, rows[1] - .015), (NAVY, BRICK))):
        a = at(fig, 5.97, y0, dm, dm, projection='polar'); a.set_theta_zero_location('N'); a.set_theta_direction(-1)
        for d in range(30, 180): q = np.clip(v[d], 0, None); a.plot(np.r_[ang, ang[0]], np.r_[q, q[0]], color=c, lw=.35, alpha=.18)
        a.bar(ang, np.clip(v[30:].mean(0), 0, None), 2 * np.pi / 24 * .86, color=light(c, .45), lw=0, zorder=2); a.set_ylim(0, rmax); a.set_yticks([1, 2, 3], [''] * 3); a.set_xticks(np.arange(0, 2 * np.pi, np.pi / 2), [''] * 4); a.grid(color='#DAD7CE', lw=.5); a.spines['polar'].set_color('#B9B4A9'); a.spines['polar'].set_linewidth(.6); xc, yc = 5.97 + dm / 2, y0 + dm / 2; letter(fig, 5.69, rows[r] + h0 + .045, 'ef'[r])
        for dx, dy, s, ha, va in ((-dm / 2 - .03, 0, '18', 'right', 'center'), (dm / 2 + .03, 0, '6', 'left', 'center')) + (((0, dm / 2 + .02, '0 h', 'center', 'bottom'),) if r == 0 else ((0, -dm / 2 - .025, '12', 'center', 'top'),)): tx(fig, xc + dx, yc + dy, s, TICK, ha=ha, va=va, color='#33383F')
    save(fig, 'fig1_rush')


# ====================================================================== Fig. 3, theory
def fig3():
    H = 2.56; fig = plt.figure(figsize=(W, H)); K, S, A, R = D['f3_K'], D['f3_S'], D['f3_amp'], D['f3_rho']; y2, y1, h0 = 1.64, .37, .73; ha = y2 + h0 - y1
    a = at(fig, .5, y1, 1.98, ha); pc = a.pcolormesh(K, S, np.clip(A, 0, 40), cmap=SEQ, vmin=0, vmax=40, shading='gouraud', rasterized=True); a.contour(K, S, A, levels=[5, 10, 15, 20, 25, 30, 35], colors='white', linewidths=.45, alpha=.7); a.contour(K, S, R, levels=[1.], colors=[INK], linewidths=1.8); a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(.4, K[-1]); a.set_ylim(.03, S[-1])
    cl = a.contour(K, S, R, levels=[.03, .1, .3], colors=[mix(NAVY, '#FFFFFF', .3)], linewidths=.9, linestyles='--'); a.clabel(cl, fmt={.03: '0.03', .1: '0.1', .3: '0.3'}, fontsize=TICK, inline_spacing=2, manual=[(.62, .135), (.85, .36), (2.35, .33)]); a.set_xticks([.5, 1, 2, 5, 10, 20, 50], ['0.5', '1', '2', '5', '10', '20', '50']); a.set_yticks([.05, .1, .2, .5, 1, 2], ['0.05', '0.1', '0.2', '0.5', '1', '2']); a.minorticks_off(); a.set_xlabel('Responsive share (%)'); a.set_ylabel('Price sensitivity of the devices')
    fl = D['f3_UK_flip']; a.scatter(D['f3_UK_K'], np.ones(len(fl)), c=np.clip(fl, 0, 40), cmap=SEQ, vmin=0, vmax=40, s=22, ec=INK, lw=.8, zorder=6, clip_on=False); a.text(.5, .036, 'settles'); a.text(9.5, 1.45, 'oscillates', ha='center', va='center'); a.annotate(r'$\lambda_{\max}(\nabla^2\Phi)=1$', xy=(15.5, .148), xytext=(1.0, .055), va='center', bbox=dict(fc='#FBF8F1', ec='none', pad=1.), arrowprops=dict(arrowstyle='-', color=INK, lw=.8, shrinkA=2, shrinkB=1))
    c = at(fig, 2.53, y1, .07, ha); cb = fig.colorbar(pc, cax=c, ticks=[0, 10, 20, 30, 40]); cb.outline.set_visible(False); c.set_yticklabels(['0', '10', '20', '30', '≥40']); tx(fig, 2.95, y1 + ha / 2, 'Day-to-day change (%)', rotation=90, ha='center', va='center'); LY = (y2 + h0 + .06, y1 + h0 + .055); letter(fig, .04, LY[0], 'a')
    b = at(fig, 3.5, y2, .93, h0); lt = 0
    for r, col, mk, ls in (('UK', BRICK, 'o', '-'), ('PT-1', OCHRE, 's', (0, (4, 1.4)))): b.plot(D[f'f3_{r}_lineK'], D[f'f3_{r}_line'], color=col, lw=1.2, ls=ls, zorder=2); b.scatter(D[f'f3_{r}_K'], D[f'f3_{r}_flip'], s=26 if mk == 'o' else 7, marker=mk, fc='white' if mk == 'o' else col, ec=col, lw=1.1 if mk == 'o' else 0, zorder=4 + (mk == 's')); b.plot(D[f'f3_{r}_K'], D[f'f3_{r}_eq'], color=NAVY, lw=1.4, ls=ls, zorder=3); lt = max(lt, D[f'f3_{r}_line'].max(), D[f'f3_{r}_flip'].max())
    b.set_xlim(0, 53); b.set_ylim(-11, 1.05 * lt); b.set_xticks([0, 20, 40]); b.set_yticks([0, 20, 40]); b.set_xlabel('Responsive share (%)', x=.42); b.set_ylabel('Error (%)'); grid(b); b.text(2, .93 * lt, 'previous day', color=BRICK, fontsize=SMALL, va='center'); b.text(52, -5.8, 'self-consistent', color=NAVY, fontsize=SMALL, ha='right', va='center'); letter(fig, 3.11, LY[0], 'b')
    d = at(fig, 4.88, y2, .9, h0); d.hexbin(D['f3_agent_r'], D['f3_agent_p'], gridsize=38, bins='log', cmap=BLUE, mincnt=1, linewidths=0, extent=(-1.2, 6.2, -1.2, 6.2), rasterized=True); d.plot([-1.2, 6.2], [-1.2, 6.2], color=BRICK, lw=.9); d.set_xlim(-1.2, 6.2); d.set_ylim(-1.2, 6.2); d.set_xticks([0, 3, 6]); d.set_yticks([0, 3, 6]); d.set_xlabel('Devices'); d.set_ylabel('Model'); d.text(.05, .97, f"{100 * float(D['f3_r2']):.1f}%", transform=d.transAxes, va='top', fontsize=SMALL, color=BRICK); letter(fig, 4.55, LY[0], 'c')
    g = at(fig, 6.2, y2, .9, h0); X, V, K_ = D['f3_lam'], D['f3_gain2'], D['f3_kind']; g.axvline(1, color=BRICK, lw=1.1, zorder=2); g.axhline(0, color='#8A8F96', lw=.7, zorder=1)
    for k, c_, mk in ((0, '#3F6A96', 'o'), (1, OCHRE, 'D'), (2, TEAL, '^')): g.scatter(X[K_ == k], V[K_ == k], s=11 if k == 0 else 13, marker=mk, color=c_, ec='white', lw=.35, zorder=4)
    g.set_xscale('log'); g.set_xlim(.5, 20); g.set_xticks([1, 3, 10], ['1', '3', '10']); g.minorticks_off(); g.set_ylim(-9, 72); g.set_yticks([0, 30, 60]); g.set_xlabel(r'$\lambda_{\max}(\nabla^2\Phi)$'); g.set_ylabel('Reduction (%)', y=.46); grid(g); letter(fig, 5.8, LY[0], 'd')
    C = D['f3_acf']; nm_ = [str(v) for v in D['f3_acf_names']]; per = {'previous day': 2, 'seven-day mean': 8, 'last week': 14}; n = len(nm_); q = at(fig, 3.98, y1, 1.42, h0); q.imshow(C, cmap=DIV, vmin=-1, vmax=1, aspect='auto', extent=[.5, C.shape[1] + .5, n, 0]); q.set_yticks(np.arange(n) + .5, nm_); q.tick_params(axis='y', length=0, pad=2); q.set_xticks([2, 8, 14]); q.set_xlabel('Days between errors'); [v.set_visible(False) for v in q.spines.values()]
    for y in range(1, n): q.axhline(y, color='white', lw=1.)
    for x_ in range(1, C.shape[1]): q.axvline(x_ + .5, color='white', lw=.4)
    for t_, d_ in per.items(): q.add_patch(Rectangle((d_ - .5, nm_.index(t_)), 1, 1, fc='none', ec=INK, lw=1.3, zorder=6, clip_on=False))
    for t_ in q.get_yticklabels(): t_.set_fontsize(SMALL); t_.get_text() == 'ECHO' and (t_.set_color(BRICK), t_.set_fontweight('semibold'))
    letter(fig, 3.11, LY[1], 'e'); q = at(fig, 5.82, y1, .5, h0); xs = [10, 20, 30, 40]; ms = ['Last week', 'iTransformer', 'Linear plug-in', 'Chronos-2', 'Damped Chronos-2', 'ECHO']; q.axhline(100, color=INK, lw=1.3); end = []
    for m in ms: v = D[f'f3_flat_{m}']; line(q, xs, v, m, ms=2.9); end.append((v[-1], m))
    q.set_xlim(6, 44); q.set_ylim(30, 107); q.set_yticks([40, 70, 100]); q.set_xticks([10, 40]); grid(q); q.set_xlabel('Share (%)'); q.set_ylabel('Flattening (%)', y=.44); letter(fig, 5.44, LY[1], 'f'); q.text(46.5, 109, 'coordinator', color=INK, fontsize=SMALL, va='center', clip_on=False)
    for (_, m), y in zip(sorted(end, reverse=True), (97.3, 85.6, 73.9, 62.2, 50.5, 38.8)): q.text(46.5, y, {'Damped Chronos-2': 'damped Chr.-2', 'Linear plug-in': 'linear resp.'}.get(m, NM.get(m, m)), color=dark(ST[m][0]), fontsize=TICK, va='center', fontweight='semibold' if m == 'ECHO' else 'normal', clip_on=False)
    save(fig, 'fig3_theory')


# ====================================================================== Fig. 4, comparison
def fig4():
    H = 2.56; fig = plt.figure(figsize=(W, H)); M = [str(m) for m in D['f4_methods']]; E = {m: D['f4_err'][:, j] for j, m in enumerate(M)}; reg, sh = D['f4_region'], D['f4_share']; rng = np.random.default_rng(0); SH = {.1: '#A9BFD4', .2: '#7396BC', .3: '#3F6A96', .4: '#1F3A5F'}; RG = ['PT-1', 'PT-2', 'PT-3', 'UK', 'CH', 'AU']; OURS = ('ECHO', 'ECHO + Chronos-2'); alt = [m for m in M if m not in OURS]
    AW = {'Linear plug-in', 'Inverse optimisation', 'Neural plug-in', 'Damped iTransformer', 'Damped Chronos-2', 'PerfGD', 'FPS'}; SN = {'Inverse optimisation': 'Inverse optimization', 'Linear plug-in': 'Linear response', 'Neural plug-in': 'Neural response', 'NBEATS': 'N-BEATS', 'Seven-day mean': 'Seven-day mean'}; nm = lambda m: SN.get(m, m) + ('†' if m in AW else ''); part = sorted(M, key=lambda m: E[m].mean())[:12]; y0, ph, n = .36, 2.0, 12; e0 = E['ECHO'].mean(); a = at(fig, 1.36, y0, 1.72, ph)
    for i, m in enumerate(part):
        y = n - 1 - i; v = E[m]; hi = m in OURS
        if hi or i % 2 == 0: a.axhspan(y - .5, y + .5, color='#F8E9E3' if hi else '#F6F5F1', lw=0, zorder=0)
        a.scatter(v, y + rng.uniform(-.28, .28, len(v)), s=8, c=[SH[round(float(q), 1)] for q in sh], lw=0, alpha=.95, zorder=3); a.plot([v.mean()] * 2, [y - .42, y + .42], color=BRICK if hi else INK, lw=2., zorder=4, solid_capstyle='butt')
    a.plot([e0, e0], [n - .48, -.52], color=BRICK, lw=.8, ls=(0, (3, 2)), zorder=2); a.set_xscale('log'); a.set_xlim(1.93, 20); a.set_xticks([2, 3, 5, 10, 20], ['2', '3', '5', '10', '20']); a.minorticks_off(); a.set_ylim(-.52, n - .48); a.set_yticks([n - 1 - i for i in range(n)], [nm(m) for m in part]); a.tick_params(axis='y', length=0); a.set_xlabel('Forecast error (%)'); a.grid(axis='x', color='#DEDBD2', lw=.6); a.spines['left'].set_visible(False)
    for t, m in zip(a.get_yticklabels(), part): t.set_color(BRICK if m in OURS else '#7A530F' if m in AW else INK); t.set_fontweight('semibold' if m in OURS else 'normal')
    top = y0 + ph + .06; fig.legend([Line2D([], [], marker='o', ls='', color=SH[q], ms=4.) for q in SH], ['10', '20', '30', '40% share'], loc='lower left', bbox_to_anchor=(1.3 / W, (top - .012) / H), ncol=4, columnspacing=.7, handletextpad=0, handlelength=1., borderaxespad=0, borderpad=0); letter(fig, .04, top, 'a')
    b = at(fig, 3.52, y0, .78, ph); pick = ['iTransformer', 'LightGBM', 'Linear plug-in', 'Chronos-2', 'Damped Chronos-2', 'ECHO', 'ECHO + Chronos-2']; S = [.1, .2, .3, .4]; end = []
    for m in pick: g = [E[m][sh == s] for s in S]; b.fill_between([10, 20, 30, 40], [np.quantile(q, .25) for q in g], [np.quantile(q, .75) for q in g], color=ST[m][0], alpha=.12, lw=0); line(b, [10, 20, 30, 40], [q.mean() for q in g], m, ms=3.4); end.append((g[-1].mean(), m))
    b.axhline(float(D['f4_nobody2']), color=TEAL, lw=1.1, ls=(0, (3, 2))); b.text(41, float(D['f4_nobody2']) - .15, 'no devices', color=TEAL, fontsize=SMALL, va='top', ha='right'); b.set_xlim(8, 42); b.set_ylim(2.6, 14.4); b.set_yticks([4, 6, 8, 10, 12, 14]); b.set_xticks([10, 20, 30, 40]); b.set_xlabel('Responsive share (%)'); b.set_ylabel('Error (%)'); grid(b); letter(fig, 3.16, top, 'b')
    for (_, m), y in zip(sorted(end), (4.5, 5.3, 6.1, 8.45, 9.35, 12.3, 13.7)): b.text(43.5, y, {'ECHO + Chronos-2': 'ECHO + Chr.-2', 'Damped Chronos-2': 'damped Chr.-2'}.get(m, NM.get(m, m)), color=dark(ST[m][0]), fontsize=SMALL, va='center', fontweight='semibold' if m.startswith('ECHO') else 'normal', clip_on=False)
    c = at(fig, 5.72, 1.5, 1.38, .86); riv = np.min([E[m] for m in alt], 0); mk = dict(zip(RG, 'osD^vP')); cl = dict(zip(RG, (NAVY, '#6E8FB0', '#4F7FAE', BRICK, OCHRE, TEAL))); c.fill_between([1.8, 14], [1.8, 14], [1.8, 1.8], color='#FAF0EB', lw=0, zorder=0); c.plot([1.8, 14], [1.8, 14], color=INK, lw=.9)
    for r in RG: c.scatter(riv[reg == r], E['ECHO + Chronos-2'][reg == r], s=15, marker=mk[r], color=cl[r], ec='white', lw=.4, zorder=3)
    c.set_xlim(1.8, riv.max() + .5); c.set_ylim(1.8, 7.2); c.set_xticks([2, 4, 6, 8]); c.set_yticks([2, 4, 6]); c.set_xlabel('Best alternative (%)'); c.set_ylabel('ECHO + Chr.-2 (%)', fontsize=SMALL, y=.44); letter(fig, 5.36, top, 'c')
    for t, (x_, y_) in D_LAB.items(): c.text(x_, y_, t, color=dark(cl[{'PT-1 to 3': 'PT-1'}.get(t, t)]), fontsize=SMALL, ha='center', va='center')
    hm = ['iTransformer', 'LightGBM', 'Linear plug-in', 'Chronos-2', 'Damped Chronos-2']; V = np.array([[E[m][reg == r].mean() / E['ECHO + Chronos-2'][reg == r].mean() for r in RG] for m in hm]); d = at(fig, 5.95, .19, 1.15, .76); d.imshow(V, cmap=SEQ, vmin=1, vmax=4, aspect='auto')
    for i in range(len(hm)):
        for j in range(6): d.text(j, i + .03, f'{V[i, j]:.1f}', ha='center', va='center', fontsize=7.5, color='white' if V[i, j] > 2.75 else INK)
    d.set_xticks(range(6), ['P1', 'P2', 'P3', 'UK', 'CH', 'AU']); d.set_yticks(range(len(hm)), [{'Damped Chronos-2': 'damped Chr.-2'}.get(m, NM.get(m, m)) for m in hm]); d.tick_params(length=0); [t.set_fontsize(SMALL) for t in d.get_yticklabels()]; [s.set_visible(False) for s in d.spines.values()]; d.set_xticks(np.arange(-.5, 6), minor=True); d.set_yticks(np.arange(-.5, len(hm)), minor=True); d.grid(which='minor', color='white', lw=1.); d.tick_params(which='minor', length=0); letter(fig, 5.18, 1.03, 'd'); tx(fig, 5.42, 1.03, 'Error relative to ECHO + Chr.-2', SMALL, va='baseline')
    save(fig, 'fig4_comparison')


D_LAB = {'CH': (7.4, 5.55), 'AU': (6.9, 4.7), 'UK': (5.7, 3.4), 'PT-1 to 3': (5.3, 2.35)}


# ====================================================================== Fig. 6, households
def fig6():
    H = 2.5; fig = plt.figure(figsize=(W, H)); h = np.arange(24); X, Y, P = D['f5_X'], 100 * D['f5_Y'], 100 * D['f5_P']; lv = np.where(X < 11, -1, np.where(X > 12, 1, 0)); score = [(int((l == 1).any()) - int((l == -1).any()), int(np.argmax(l != 0)), -int((l != 0).sum())) for l in lv]; o = np.array(sorted(range(len(X)), key=lambda i: score[i])); w0, g0, y0, h0 = .66, .05, .36, 1.94; top = y0 + h0 + .045
    axs = [at(fig, .42 + k * (w0 + g0), y0, w0, h0) for k in range(3)]; axs[0].pcolormesh(np.arange(25), np.arange(len(o) + 1), lv[o], cmap=ListedColormap([TEAL, '#F7F4ED', OCHRE]), vmin=-1, vmax=1, rasterized=True)
    for a, v in zip(axs[1:], (Y, P)): im = a.pcolormesh(np.arange(25), np.arange(len(o) + 1), v[o], cmap=DIV, vmin=-15, vmax=15, rasterized=True)
    for k, (a, t) in enumerate(zip(axs, ('Price', 'Measured', 'Predicted'))): a.set_xticks([0, 12, 24], ['0', '12', '24' if k == 2 else '']); a.set_yticks([0, 50, 100, 150], ['0', '50', '100', '150'] if k == 0 else [''] * 4); a.tick_params(axis='y', length=2.2 if k == 0 else 0); a.set_ylim(0, len(o)); tx(fig, .42 + k * (w0 + g0) + w0 / 2 + (.04 if k == 0 else 0), top, t, ha='center', va='baseline'); a.spines['left'].set_visible(k == 0)
    axs[0].set_ylabel('London event day'); axs[1].set_xlabel('Hour of day'); letter(fig, .04, top, 'a'); axs[0].text(14.5, 16, 'low', color=dark(TEAL, .15), fontsize=SMALL, ha='center', va='center'); axs[0].text(7, 141, 'high', color='#7A530F', fontsize=SMALL, ha='center', va='center'); x1 = .42 + 3 * w0 + 2 * g0
    c = at(fig, x1 + .05, y0, .075, h0); cb = fig.colorbar(im, cax=c, ticks=[-15, -10, -5, 0, 5, 10, 15]); cb.outline.set_visible(False); c.set_yticklabels(['−15', '−10', '−5', '0', '5', '10', '15']); tx(fig, x1 + .1, top, '%', ha='center', va='baseline')
    U, w, Yi, Pi, Xi = D['f5_sig'], D['f5_w'], 100 * D['f5_iY'], 100 * D['f5_iP'], D['f5_iX']; bx, bw, bh = 3.26, .74, .945
    for k, (s, nm) in enumerate((('P_15', 'evening peak'), ('B_15', 'all day'), ('A_10', 'two peaks'), ('P0_30', 'low and peak'))):
        q = U == s; y, p = np.average(Yi[q], axis=0, weights=w[q]), np.average(Pi[q], axis=0, weights=w[q]); se = np.sqrt((w[q][:, None] ** 2 * (Yi[q] - y) ** 2).sum(0)) / w[q].sum(); r, cc = divmod(k, 2); a = at(fig, bx + cc * (bw + .05), y0 + (1 - r) * (bh + .05), bw, bh); x = Xi[q][0]
        a.fill_between(np.arange(25), -7.5, -7.5 + 9.6 * np.append(x, x[-1]) / x.max(), step='post', color='#F1E7D0', lw=0, zorder=1); a.axhline(0, color='#8A8F96', lw=.6, zorder=2); a.fill_between(h + .5, y - se, y + se, color=SKY, alpha=.36, lw=0, zorder=3); a.plot(h + .5, y, color=NAVY, lw=1.2, zorder=4); a.plot(h + .5, p, color=BRICK, lw=1.7, ls=(0, (4, 1.1)), zorder=5); a.set_xlim(0, 24); a.set_ylim(-7.5, 4.9); a.set_yticks([-6, -3, 0, 3], ['−6', '−3', '0', '3'] if cc == 0 else [''] * 4); a.set_xticks([0, 12, 24], [[''] * 3, ['0', '12', '24' if cc else '']][r]); a.text(.5, .99, nm, transform=a.transAxes, ha='center', va='top', fontsize=SMALL)
        if k == 1: a.text(14, -6.3, 'price', ha='center', va='center', fontsize=SMALL, color='#7A5F22')
        if k == 3: a.set_xlabel('Hour of day', x=-.03)
    letter(fig, 2.9, top, 'b'); tx(fig, 2.97, y0 + h0 / 2, 'Load change in Norway (%)', rotation=90, va='center', ha='center'); fig.legend([Line2D([], [], color=NAVY, lw=1.3), Line2D([], [], color=BRICK, lw=1.8, ls=(0, (3, 1)))], ['measured', 'model'], loc='lower left', bbox_to_anchor=(bx / W, (top - .012) / H), ncol=2, columnspacing=.9, handlelength=1.1, borderaxespad=0, borderpad=0, handletextpad=.3)
    a = at(fig, 5.26, 1.62, 1.84, .68); bins = np.linspace(-.12, .12, 61); sl, pl = D['f5_slope'], D['f5_placebo']; hp = np.histogram(pl, bins, weights=np.full(len(pl), 100 / len(pl)))[0]; hs = np.histogram(sl, bins, weights=np.full(len(sl), 100 / len(sl)))[0]; ce = .5 * (bins[1:] + bins[:-1]); neg = ce < 0; a.fill_between(ce, hp, step='mid', color='#E3E0D7', lw=0, zorder=2); a.bar(ce[neg], hs[neg], .0041, color=BRICK, lw=0, zorder=3); a.bar(ce[~neg], hs[~neg], .0041, color='#3F6A96', lw=0, zorder=3); a.step(ce, hp, where='mid', color='#7D786D', lw=.9, zorder=4); a.axvline(0, color=INK, lw=.8, zorder=5); a.set_xlim(-.12, .12); a.set_ylim(0, hp.max() * 1.05); a.set_yticks([0, 4, 8]); a.set_xticks([-.1, -.05, 0, .05, .1], ['−0.1', '−0.05', '0', '0.05', '0.1']); a.set_ylabel('Pairs (%)'); a.set_xlabel('Response slope')
    a.text(.02, 1., f"{100 * float(D['f5_negative']):.0f}%\nbelow 0", transform=a.transAxes, color=BRICK, fontsize=SMALL, va='top', linespacing=.95); a.text(1., 1., 'days without\nan event', transform=a.transAxes, color='#66625A', fontsize=SMALL, va='top', ha='right', linespacing=.95); letter(fig, 4.9, top, 'c')
    a = at(fig, 6.06, y0, .98, .78); v = D['f5_skill']; nm = ['ECHO', 'LightGBM', 'inverse optimization', 'neural network', 'cross-price regression', 'hourly elasticity', 'similar past signals']
    for i, q in enumerate(v): y = 6 - i; a.barh(y, q, .78, color=BRICK if i == 0 else '#A9BFD4', lw=0, zorder=3); a.text(q - 2, y - .04, f'{q:.0f}', color='white' if i == 0 else INK, ha='right', va='center', fontsize=TICK, zorder=4)
    a.axvline(float(D['f5_ceiling']), color=INK, lw=.9, ls=(0, (3, 2)), zorder=5); a.set_yticks(range(7), nm[::-1]); a.set_ylim(-.5, 6.5); a.set_xlim(0, 80); a.set_xticks([0, 40, 80]); a.set_xlabel('Variance explained (%)', x=.32); a.tick_params(axis='y', length=0); letter(fig, 4.9, y0 + .82, 'd')
    save(fig, 'fig6_homes')


# ====================================================================== Fig. 5, parts
def fig5():
    H = 2.02; fig = plt.figure(figsize=(W, H)); y0, h0 = .36, 1.44; top = y0 + h0 + .05; k = D['f6_share']; ec = D['f6_echo']; jt = np.linspace(-.22, .22, len(k))
    a = at(fig, .78, y0, 1.1, h0); R = sorted([(b, D[f'f6_alone_{b}'], D[f'f6_with_{b}']) for b in ('Chronos-2', 'Chronos-Bolt', 'iTransformer', 'GRU', 'NLinear', 'DLinear', 'TSMixer', 'TimeMixer', 'NBEATS')], key=lambda r: -r[1].mean())
    for i, (b, o, w) in enumerate(R):
        g = np.linspace(w.mean(), o.mean(), 60); [a.plot(g[j:j + 2], [i, i], color=mix(light(BRICK, .45), light(SKY, .35), j / 59), lw=5., solid_capstyle='butt', zorder=2) for j in range(59)]; a.scatter(o, i + jt, s=4, color=SLATE, alpha=.5, lw=0, zorder=3); a.scatter(w, i + jt, s=4, color=BRICK, alpha=.5, lw=0, zorder=3); a.scatter(o.mean(), i, s=36, color=NAVY, marker='s', ec='white', lw=.8, zorder=5); a.scatter(w.mean(), i, s=44, color=BRICK, ec='white', lw=.8, zorder=5)
    a.set_yticks(range(len(R)), [{'NBEATS': 'N-BEATS'}.get(r[0], r[0]) for r in R]); a.tick_params(axis='y', length=0); a.set_ylim(-.55, len(R) - .45); a.set_xlim(0, 22.6); a.set_xticks([0, 5, 10, 15, 20]); a.set_xlabel('Forecast error (%)'); grid(a, 'x'); letter(fig, .04, top, 'a'); fig.legend([Line2D([], [], marker='o', ls='', color=BRICK, ms=5.4), Line2D([], [], marker='s', ls='', color=NAVY, ms=4.8)], ['in ECHO', 'alone'], loc='lower left', bbox_to_anchor=(.8 / W, (top - .012) / H), ncol=2, columnspacing=.8, handlelength=1.1, handletextpad=.1, borderaxespad=0, borderpad=0)
    q = at(fig, 3.17, y0, .66, h0); V = [('device classes', ec, BRICK), ('convex network', D['f6_convexnet'], TEAL), ('neural network', D['f6_abl_unstructured response'], PLUM), ('linear response', D['f6_linear'], OCHRE), ('inverse optimization', D['f6_hourly'], SLATE)]; V = [V[0]] + sorted(V[1:], key=lambda r: r[1].mean())
    for i, (t, v, c) in enumerate(V): y = 4 - i; q.barh(y, v.mean(), .62, color=light(c, .62), lw=0, zorder=2); q.scatter(v, y + jt, s=5, color=c, lw=0, alpha=.8, zorder=3); q.plot([v.mean()] * 2, [y - .36, y + .36], color=INK, lw=1.6, zorder=4)
    for i, (t, *_ ) in enumerate(V):
        if {'device classes': 'classes', 'neural network': 'neural', 'linear response': 'linear'}.get(t) and f"f6_c2_{ {'device classes': 'classes', 'neural network': 'neural', 'linear response': 'linear'}[t]}" in D.files: q.scatter(D[f"f6_c2_{ {'device classes': 'classes', 'neural network': 'neural', 'linear response': 'linear'}[t]}"].mean(), 4 - i, s=34, marker='D', fc='white', ec=INK, lw=1.1, zorder=6)
    q.set_yticks(range(5), [t for t, *_ in V][::-1]); [t.set(color=BRICK, fontweight='semibold') for t in q.get_yticklabels()[4:]]; q.tick_params(axis='y', length=0); q.set_ylim(-.55, 4.55); q.set_xlim(0, 13.5); q.set_xticks([0, 5, 10]); q.set_xlabel('Forecast error (%)'); grid(q, 'x'); q.spines['left'].set_visible(False); letter(fig, 1.95, top, 'b'); tx(fig, 2.2, top, 'Other response model', va='baseline')
    b = at(fig, 5.2, y0, .62, h0); L = [('no feed-in classes', 'no returned energy'), ('no run blocks', 'only single hours'), ('no trust gate', 'fixed share of followers'), ('uniform replay', 'equal weight of all days'), ('no echo removal', 'response left in past loads'), ('yesterday response', "previous day's response"), ('no equilibrium', 'one correction step'), ('quiet only', 'response ignored')]; V = sorted([(t, 100 * (D[f'f6_abl_{n}'] / ec - 1), 100 * (D[f'f6_abl_{n}'].mean() / ec.mean() - 1)) for n, t in L], key=lambda r: r[2])
    for i, (t, v, mv) in enumerate(V): y = 7 - i; c = [TEAL, BRICK][0 if mv < 25 else 1]; b.barh(y, mv, .64, color=light(c, .62), lw=0, zorder=2); b.scatter(v, y + np.linspace(-.22, .22, len(v)), s=5, color=c, lw=0, alpha=.8, zorder=3); b.plot([mv] * 2, [y - .37, y + .37], color=INK, lw=1.6, zorder=4)
    b.axvline(0, color=INK, lw=.8, zorder=5); b.set_xscale('symlog', linthresh=20, linscale=1.); b.set_xticks([0, 10, 100], ['0', '10', '100']); b.minorticks_off(); b.set_yticks(range(8), [t for t, *_ in V][::-1]); b.tick_params(axis='y', length=0); b.set_ylim(-.55, 7.55); b.set_xlim(-2.5, 480); b.set_xlabel('Error increase (%)'); grid(b, 'x'); b.spines['left'].set_visible(False); letter(fig, 3.88, top, 'c'); tx(fig, 4.13, top, 'One part changed', va='baseline')
    Q = D['f6_classes']; en = Q.sum(1); o1 = [j for j in np.argsort(-np.abs(en)) if en[j] > 0][:7]; o2 = [j for j in np.argsort(-np.abs(en)) if en[j] < 0][:2]; oo = o1 + o2; x0, w0 = 6.26, .84; c = at(fig, x0, y0 + .72, w0, h0 - .72); c.imshow(Q[oo] / np.abs(Q[oo]).max(1, keepdims=True), cmap=DIV, vmin=-1, vmax=1, aspect='auto', extent=[0, 24, 9, 0]); c.set_xticks([0, 6, 12, 18, 24], [''] * 5); c.set_yticks([3.5, 8], ['consume', '']); [t.set_rotation(90) or t.set_va('center') for t in c.get_yticklabels()]; c.tick_params(axis='both', length=0); c.axhline(7, color='white', lw=2.5); [s.set_visible(False) for s in c.spines.values()]; letter(fig, 5.88, top, 'd'); tx(fig, x0 + w0, top, 'Classes', ha='right', va='baseline')
    for y in range(1, 9): c.axhline(y, color='white', lw=.7)
    d = at(fig, x0, y0, w0, .66); xs = np.arange(25); z0 = np.zeros(24); n0 = np.zeros(24); st = lambda v: np.append(v, v[-1])
    for j, cc in zip(o1, ('#1F3A5F', '#3F6A96', '#6E8FB0', '#9DB6CC', '#6B4A6E', '#BF8526', '#DDB878')): d.fill_between(xs, st(z0), st(z0 + Q[j]), step='post', color=cc, lw=0); z0 = z0 + Q[j]
    for j, cc in zip(o2, (TEAL, '#8DB8B4')): d.fill_between(xs, st(n0), st(n0 + Q[j]), step='post', color=cc, lw=0); n0 = n0 + Q[j]
    d.axhline(0, color=INK, lw=.7); d.set_xlim(0, 24); d.set_xticks([0, 6, 12, 18, 24], ['12', '18', '0', '6', '12']); d.set_yticks([0, .1, .2], ['0', '0.1', '0.2']); d.set_xlabel('Hour of day'); d.set_ylabel('Load', labelpad=0)
    save(fig, 'fig5_parts')


# ====================================================================== Fig. 7, changed conditions
def fig7():
    H = 2.9; fig = plt.figure(figsize=(W, H)); MS = ['LightGBM', 'Linear plug-in', 'Chronos-2', 'Damped Chronos-2', 'ECHO + Chronos-2', 'ECHO']; x = np.arange(1, 181); y2, y1, h0, h1 = 1.7, .36, .86, .9; LY = (y2 + h0 + .045, y1 + h1 + .045); legend(fig, MS[::-1], .42, 2.82, .8, 2.3)
    for tag, x0, i in (('growth', .42, 0), ('mirror', 2.36, 1)):
        a = at(fig, x0, y2, 1.78, h0); V = {m: D[f'f7_{tag}_{m}'] for m in MS if f'f7_{tag}_{m}' in D.files}; alt = [m for m in V if not m.startswith('ECHO')]; best = np.min([V[m] for m in alt], 0); a.set_xlim(1, 180); a.set_ylim(0, 15.5); fade(a, x.astype(float), V['ECHO'], BRICK, 0)
        for k, m in enumerate(MS):
            if m in V: line(a, x, V[m], m, every=(8 + 4 * k, 36), ms=3.3)
        a.set_yticks([0, 5, 10, 15], ['0', '5', '10', '15'] if i == 0 else [''] * 4); grid(a); a.set_xticks([1, 60, 120, 180])
        if i == 1: a.plot(x[88:], D['f7_mirror_noearly'][88:], color=BRICK, lw=1.2, ls=(0, (1.1, 1.1)), zorder=5)
        if i == 0: a.set_ylabel('Error (%)'); a.text(177, .3, 'share rises from 5 to 40%', ha='right', va='bottom', fontsize=SMALL, color='#7C2A1F', zorder=8)
        else: a.axvline(91, color=INK, lw=.9, ls=(0, (3, 2))); a.text(94, 15.6, 'new devices', ha='left', va='top', fontsize=SMALL)
        letter(fig, (.04, 2.25)[i], LY[0], 'ab'[i])
    [tx(fig, x_, y2 - .283, 'Day of operation', ha='center', va='center') for x_ in (.95, 3.62)]

    def lines(ax, key, tick, xl, yl):
        V = {m: D[f'f7_{key}_{m}'] for m in MS if f'f7_{key}_{m}' in D.files}; alt = [m for m in V if not m.startswith('ECHO')]; xs = np.arange(len(tick)); best = np.min([V[m] for m in alt], 0); lo = np.minimum(best, V['ECHO']); ax.set_xlim(-.25, len(tick) - .75); ax.set_ylim(0, 13.6); fade(ax, xs.astype(float), lo, BRICK, 0)
        for m in V: line(ax, xs, V[m], m, ms=3.5)
        ax.set_xticks(xs, tick); ax.set_xlabel(xl); ax.set_yticks([0, 5, 10], ['0', '5', '10'] if yl else [''] * 3); grid(ax)
    c = at(fig, .42, y1, 1.12, h1); lines(c, 'rival', ['0', '25', '50', '75'], 'Second provider (%)', 1); c.set_ylabel('Error (%)'); letter(fig, .04, LY[1], 'c')
    d = at(fig, 1.71, y1, 1.12, h1); lines(d, 'missed', ['0', '10', '30'], 'Missed forecasts (%)', 0); letter(fig, 1.6, LY[1], 'd'); e = at(fig, 3.0, y1, 1.14, h1); lines(e, 'logs', ['60', '120', '240', '420'], 'Historical days', 0); letter(fig, 2.89, LY[1], 'e')
    C = [{'informed past forecasts': 'anticipating forecasts'}.get(str(t), str(t)) for t in D['f7_world']]; n = len(C); hg = y2 + h0 - y1; g = at(fig, 5.86, y1, 1.22, hg)
    for i, t in enumerate(C):
        y = n - 1 - i; v = {m: float(D[f'f7_world_{m}'][i]) for m in MS}; v = {m: q for m, q in v.items() if np.isfinite(q)}
        if i % 2 == 0: g.axhspan(y - .5, y + .5, color='#F6F5F1', lw=0, zorder=0)
        g.plot([min(v.values()), max(v.values())], [y, y], color='#E3DECF', lw=3.6, solid_capstyle='round', zorder=1); ot = [m for m in v if m != 'ECHO']; pt = np.array([1.22 * 72 / 14., hg * 72 / n])
        def room(L): P = np.array([[v['ECHO'], 0]] + [[v[m], q] for m, q in zip(ot, L)]) * pt; d_ = np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1)); need = np.full((len(v), len(v)), 4.3); need[0] = 4.8; k = np.triu_indices(len(v), 1); return -(np.maximum(need - d_, 0)[k] ** 1.5).sum() - .5 * np.count_nonzero(L)
        sh = dict(zip(ot, max(itertools.product((0, .3, -.3), repeat=len(ot)), key=room)), ECHO=0)
        for m in v: g.scatter(v[m], y + sh[m], s=27 if m == 'ECHO' else 21 if m in ('Chronos-2', 'ECHO + Chronos-2', 'Damped Chronos-2') else 13, marker=ST[m][2], color=ST[m][0], ec='white', lw=.4, zorder=5 if m == 'ECHO' else 4)
    g.set_yticks(range(n), C[::-1]); g.tick_params(axis='y', length=0); g.set_ylim(-.55, n - .45); g.set_xlim(3, 17); g.set_xticks(range(4, 17, 4)); g.set_xlabel('Error (%)'); grid(g, 'x'); g.spines['left'].set_visible(False); letter(fig, 4.3, LY[0], 'f'); [t_.set_fontsize(SMALL) for t_ in g.get_yticklabels()]
    save(fig, 'fig7_robust')


# ====================================================================== Fig. 8, consequences
def fig8():
    H = 2.5; fig = plt.figure(figsize=(W, H)); MS = ['iTransformer', 'LightGBM', 'Linear plug-in', 'Chronos-2', 'Damped Chronos-2', 'ECHO']; y2, y1, h0 = 1.45, .36, .72; LY = (y2 + h0 + .045, y1 + h0 + .045); legend(fig, MS[::-1], .42, 2.42, 1.3); q = D['f8_q']; cov = 100 * (1 - q)
    a = at(fig, .46, y2, 1.62, h0); a.set_yscale('log'); a.set_xlim(0, 70); a.set_ylim(.02, 50); fade(a, D['f8_exceed_ECHO'], cov, BRICK, .02)
    for i, m in enumerate(MS): line(a, D[f'f8_exceed_{m}'], cov, m, every=(38 + 3 * i, 34), ms=3.3)
    a.set_yticks([.1, 1, 10], ['0.1', '1', '10']); a.minorticks_off(); a.set_xticks([0, 20, 40, 60]); a.set_xlabel('Reserve above the forecast (%)'); a.set_ylabel('Hours (%)'); grid(a); letter(fig, .04, LY[0], 'a')
    b = at(fig, .46, y1, 1.62, h0); w = .84 / 6
    for i, m in enumerate(MS): b.bar(np.arange(4) - .42 + (i + .5) * w, D[f'f8_reserve_{m}'], w * .9, color=ST[m][0], lw=0)
    b.set_xticks(range(4), ['10', '20', '30', '40']); b.set_xlabel('Responsive share (%)'); b.set_ylabel('Reserve (%)'); b.set_yticks([0, 30, 60]); grid(b); b.tick_params(axis='x', length=0); letter(fig, .04, LY[1], 'b')
    c = at(fig, 3.42, y1, 1.2, y2 + h0 - y1); g_ = np.linspace(0, 1, 50)
    for i, m in enumerate(MS):
        col = ST[m][0]; p, r, be, _ = D[f'f8_cost_{m}']; c.plot([be, r], [i, i], color=SAND, lw=11, solid_capstyle='butt', zorder=1); xs = p + (r - p) * g_; [c.plot(xs[k:k + 2], [i, i], color=mix('#FFFFFF', col, .25 + .75 * g_[k]), lw=3.8, solid_capstyle='butt', zorder=2) for k in range(49)]; c.plot([be] * 2, [i - .3, i + .3], color=INK, lw=2., zorder=4); c.scatter(r, i, s=46, color=col, ec='white', lw=.8, zorder=5); c.scatter(p, i, s=32, fc='white', ec=col, lw=1.4, zorder=6)
    c.set_yticks(range(6), [NM.get(m, m) for m in MS]); [(t.set_color(dark(ST[m][0])), t.set_fontweight('semibold' if m == 'ECHO' else 'normal')) for t, m in zip(c.get_yticklabels(), MS)]; c.tick_params(axis='y', length=0); c.set_ylim(-.5, 5.5); c.set_xlim(-21, 0); c.set_xticks([-20, -10, 0], ['−20', '−10', '0']); c.set_xlabel('Load in the chosen hours (%)'); grid(c, 'x'); c.spines['left'].set_visible(False); letter(fig, 2.24, LY[0], 'c')
    fig.legend([Line2D([], [], marker='|', ls='', color=INK, ms=7.5, mew=2.), Line2D([], [], marker='o', ls='', mfc='white', mec=SPINE, mew=1.3, ms=5.2), Line2D([], [], marker='o', ls='', color=SPINE, ms=6.2)], ['best', 'announced', 'actual'], loc='lower left', bbox_to_anchor=(2.8 / W, (LY[0] - .012) / H), ncol=3, columnspacing=.7, handlelength=1., handletextpad=.1, borderaxespad=0, borderpad=0)
    d = at(fig, 5.16, y2, 1.94, h0); hx = np.arange(24) + .5; P = {k: D[f'f8_day_{k}'] for k in ('baseline', 'habit', 'Chronos-2', 'ECHO', 'central')}; d.fill_between(hx, 0, P['baseline'], color='#DBE2EA', lw=0, zorder=1); d.plot(hx, P['habit'], color=STONE, lw=1.5, ls=(0, (1.4, 1.1)), zorder=3); d.plot(hx, P['Chronos-2'], color=OLIVE, lw=1.2, zorder=3); d.plot(hx, P['ECHO'], color=BRICK, lw=2., zorder=5); d.plot(hx, P['central'], color=INK, lw=1.3, ls=(0, (3, 1.6)), zorder=6)
    d.set_xlim(.5, 23.5); lo, hi = .45, 1.06 * max(v.max() for v in P.values()); d.set_ylim(lo, hi); d.set_yticks([.5, 1, 1.5, 2], ['0.5', '1', '1.5', '2']); d.set_xticks([.5, 6.5, 12.5, 18.5, 23.5], ['12', '18', '0', '6', '12']); d.set_xlabel('Hour of day', loc='right'); d.set_ylabel('Load'); letter(fig, 4.72, LY[0], 'd')
    fig.legend([Line2D([], [], color=INK, lw=1.3, ls=(0, (3, 1.6))), Line2D([], [], color=STONE, lw=1.5, ls=(0, (1.4, 1.1)))], ['coordinator', 'habitual hours'], loc='lower left', bbox_to_anchor=(5.16 / W, (LY[0] - .012) / H), ncol=2, columnspacing=.8, handlelength=1.5, handletextpad=.35, borderaxespad=0, borderpad=0)
    for t, (x_, y_, c_) in F8_LAB.items(): d.text(x_, y_, t, color=c_, fontsize=SMALL, ha='center', va='center', zorder=7)
    for x0, key, yl, L, lx, yt in ((5.16, 'par', 'Peak / mean', 'e', 4.72, [1.2, 1.4, 1.6]), (6.3, 'ramp', 'Ramp (%)', 'f', 5.83, [20, 30, 40])):
        ax = at(fig, x0, y1, .78, h0); X = [10, 20, 30, 40]; ax.plot(X, D[f'f8_{key}_habit'], color=STONE, lw=1.5, ls=(0, (1.4, 1.1)), zorder=2); ax.plot(X, D[f'f8_{key}_central'], color=INK, lw=1.3, ls=(0, (3, 1.6)), zorder=7)
        for m in MS: line(ax, X, D[f'f8_{key}_{m}'], m, ms=3.3)
        ax.set_xticks(X); ax.set_xlim(7, 43); ax.set_yticks(yt); grid(ax); ax.set_ylabel(yl); letter(fig, lx, LY[1], L)
        if key == 'par': ax.set_xlabel('Responsive share (%)', x=1.2)
    save(fig, 'fig8_value')


F8_LAB = {'other load': (7., .95, '#5C6B80')}


if __name__ == '__main__':
    for n in (sys.argv[1:] or '12345678'): globals()[f'fig{n}']()
