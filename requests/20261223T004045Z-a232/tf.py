"""Self-play with the network answered in batches (engine/farm.hpp) against the ordinary one: the same games, move for move."""
import ctypes as C, os, tempfile
import numpy as np, torch
from rootbot import engine as E, gpu_exit as G
from rootbot.model import Agent


def test_same_games(H=64, L=1):
    """With answers at full precision only the last bits of a sum differ, so whole games must agree. At half precision, as in training on a
    GPU, a close choice sooner or later falls the other way and the games part; until then they must nearly agree."""
    torch.manual_seed(1); net = Agent(H, L); [torch.nn.init.normal_(m.head.weight, std=0.3) for m in (net.pi, net.val)]; f = os.path.join(tempfile.mkdtemp(), "n.bin"); net.export(f); dev = "cuda" if torch.cuda.is_available() else "cpu"; pi, val = G.Half(net.pi, dev), G.Half(net.val, dev)
    x = torch.from_numpy(E.selfplay(f, 8, budget=1e9, seed=3, cap=1500, threads=1)["obs"][:300].copy()).to(dev); d = (pi(x).float() - net.to(dev).pi(x)).abs().max().item(); print("answers differ by at most", d); assert d < 0.05
    for wide in (True, False):
     runs, whole, far, share = [], 0, 0.0, 0.0
     for seed in range(77, 85):
        a = E.selfplay(f, 48, full=0.25, noise=0.2, budget=1e9, seed=seed, cap=700, threads=1); farm = G.Farm(48, 0.25, 0.2, 0.5, seed, dev, threads=1, groups=1, fibers=1, wide=wide); got = {k: [] for k in G.KEYS}; n = 0
        while n < 1:
            for _ in range(500): farm.round(pi, val)
            b, k = farm.take(); n += k; [got[q].append(b[q].numpy().copy()) for q in got]
        farm.close(); got = {k: np.concatenate(v) for k, v in got.items()}; m = min(len(a["obs"]), n)
        if not m: continue
        same = (a["obs"][:m] == got["obs"][:m, : E.NOBS]).all(1); k = m if same.all() else int(np.argmin(same)); runs.append(k); whole += k == m
        for q in ("full", "who", "loc"): assert (a[q][:k] == got[q][:k, : a[q].shape[1]] if a[q].ndim > 1 else a[q][:k] == got[q][:k]).all(), q
        j = max(0, k - 1); far = max(far, float(np.abs(a["q"][:j] - got["q"][:j]).max())) if j else far; share = max(share, float(np.abs(a["tp"][:j] - got["tp"][:j]).mean(0).max())) if j else share
     print("full" if wide else "half", "precision: positions until the games part", runs, "never:", whole, "of", len(runs), "| the searches' estimates differ by at most", round(far, 4), "and visit shares by", round(share, 4)); assert (whole >= 7 and share < 0.005) if wide and dev == "cpu" else (np.mean(runs) > 5 and far < 0.1 and share < 0.03)  # a GPU works at half precision throughout
    print("ok the same games")


def test_losses():
    """The loss of the C++ learner's PyTorch twin, on real positions."""
    from rootbot import fast_exit as X
    torch.manual_seed(2); net = Agent(64, 1, belief=True); r = E.selfplay("hand", 16, budget=1e9, seed=5, cap=3000, stride=G.NINB); n = 512; b = {k: torch.from_numpy(r[k][:n].copy()) for k in G.KEYS if k != "who"}; pl, vl, be = G.losses(net, b, 0.7, 2.0, 0.25)
    T = X.Learner(64, 1); T.put(0, net); T.put(1, net); d = {k: np.ascontiguousarray(r[k]) for k in X.KEYS}; s = T.learn(d, np.arange(n)[None], 0.0, 0.7, 2.0, 0.25); print("PyTorch", [round(x.item(), 5) for x in (pl, vl, be)], "C++", s.round(5)); assert abs(pl.item() - s[0]) < 1e-3 and abs(vl.item() - s[1]) < 2e-3 and abs(be.item() - s[2]) < 1e-3; print("ok the same losses")


if __name__ == "__main__": test_same_games(); test_losses()
