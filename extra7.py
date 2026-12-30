"""Theory maps with the twelve classes that ECHO uses. python extra7.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from theory import *
import theory as TH
rng = np.random.default_rng(0); base = load_base(); B = np.concatenate([base[r][0][:T0] for r in base]); fl = Fleet(0, users=ev_sessions()); days = [300000 + k for k in range(24)]
f = signals(rng, B, 2600); r = np.concatenate([mean_response(fl, f[i:i + 100], days) for i in range(0, len(f), 100)]); tr, te = slice(0, 2200), slice(2200, None)
net = fit_crowd(f[tr], r[tr], 12); p = apply(net, f[te])[0].numpy(); print('12 classes', 1 - ((r[te] - p) ** 2).mean() / ((r[te] - r[tr].mean(0)) ** 2).mean(), flush=True); torch.save(net.state_dict(), OUT + '/crowd12.pt'); np.savez(OUT + '/crowd12_check.npz', f=f[te], r=r[te], p=p)
def ref12(): n = Crowd(1, K=12, supply=3, gate=False); n.load_state_dict(torch.load(OUT + '/crowd12.pt')); return n
TH.reference = ref12; o = OUT; os.makedirs(o + '/twelve', exist_ok=True); TH.OUT = o + '/twelve'; phase()
