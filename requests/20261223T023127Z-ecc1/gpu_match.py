"""Test matches in which large networks run on a GPU (engine/arena.hpp). Bots are written as for rootbot.evaluate; tree:NET:SIMS:C:1:1 goes to
the GPU when NET has more than one hidden layer, everything else plays on the cores. The games are those of rootbot.engine.match with the same seeds.
  python3 -m rootbot.gpu_match h2h A B GAMES | vs A B GAMES (one A against three B) | table GAMES A B C D ... (mixed tables, ratings)"""
import ctypes as C, sys, time
import numpy as np, torch
from . import engine as E
from .gpu_exit import Half, NINB, ptr
from .model import from_bin


def match(specs, seats, seeds, dev="cuda" if torch.cuda.is_available() else "cpu", groups=2, fibers=None, deep=1):
    """deep: networks with fewer extra layers than this stay on the cores, which answer them faster than the trip to the GPU takes."""
    seats = np.ascontiguousarray(seats, np.int32); seeds = np.ascontiguousarray(seeds, np.uint64); G = len(seats); T = E.CORES; pin = dev.startswith("cuda"); files, sp = [], []
    for s in specs:
        p = s.split(":")
        if p[0] == "tree" and from_bin(p[1]).cfg["L"] >= deep:
            assert p[4:6] == ["1", "1"], "only plain tree search"
            if p[1] not in files: files.append(p[1])
            sp.append(f"far:{files.index(p[1])}:{p[2]}:{p[3]}")
        else: sp.append(s)
    fibers = fibers or max(1, min(192, -(-G // (T * groups)))); n = T * fibers; torch.set_num_threads(T); nets = [(Half(a.pi, dev), Half(a.val, dev)) for a in map(from_bin, files)]; win = np.zeros((G, 4), np.uint8); vp = np.zeros((G, 4), np.int8)
    h = E.L.arena_new((C.c_char_p * len(sp))(*[x.encode() for x in sp]), len(sp), len(files), T, groups, fibers, G, E._p(seats, C.c_int), E._p(seeds, C.c_uint64), E._p(win), E._p(vp, C.c_int8))
    if not h: raise RuntimeError(E.L.root_error().decode())
    h = C.c_void_p(h); z = lambda shape, ty: torch.zeros(shape, dtype=ty, pin_memory=pin); B = [[(z((n, NINB), torch.uint8), z((n, NINB), torch.uint8), z((n, E.NACT), torch.float16), z((n, 4), torch.float32)) for _ in files] for _ in range(groups)]
    for i in range(groups):
        for k in range(len(files)): E.L.arena_buffers(h, i, k, *map(ptr, B[i][k]))
    E.L.arena_start_(h); [E.L.arena_post(h, i) for i in range(groups)]; cnt = (C.c_int * max(1, 2 * len(files)))(); asked = [0] * (2 * len(files)); i = 0
    while True:
        E.L.arena_wait(h, i, cnt); o = E.L.arena_over(h)
        if o < 0: raise RuntimeError("illegal move")
        if o >= G: break
        for q in range(2 * len(files)): asked[q] += cnt[q]
        with torch.inference_mode():
            for k, (pi, val) in enumerate(nets):
                a, b = cnt[2 * k], cnt[2 * k + 1]; xp, xv, op, ov = B[i][k]
                if a: op[:a].copy_(pi(xp[:a].to(dev, non_blocking=True)[:, : E.NOBS]), non_blocking=True)
                if b: ov[:b].copy_(val(xv[:b].to(dev, non_blocking=True)[:, : E.NOBS])[:, :4].float().sigmoid(), non_blocking=True)
        if pin: torch.cuda.synchronize()
        E.L.arena_post(h, i); i = (i + 1) % groups
    E.L.arena_free(h); return dict(win=win, vp=vp)


def main():
    how = sys.argv[1]; t = time.time()
    if how == "h2h":
        from .compare import SPLITS
        a, b, g = sys.argv[2], sys.argv[3], int(sys.argv[4]); D = max(1, g // 6); seats = np.tile(SPLITS, (D, 1)); r = match([a, b], seats, np.repeat(np.arange(D), 6) + 5_000_000); w = r["win"] / np.maximum(1, r["win"].sum(1, keepdims=True)); ok = r["win"].sum(1) > 0; s = np.where(ok, (w * (seats == 0)).sum(1), 0.5).reshape(D, 6).mean(1)
        print(f"{a} against {b}: {100*s.mean():.2f}% +/- {196*s.std(ddof=1)/D**0.5:.2f} (even is 50%), {time.time()-t:.0f} s")
    elif how == "vs":
        a, b, g = sys.argv[2], sys.argv[3], int(sys.argv[4]); seats = np.array([[0 if j == i % 4 else 1 for j in range(4)] for i in range(g)]); r = match([a, b], seats, np.arange(g) // 4 + 33_000_000); w = (r["win"] / np.maximum(1, r["win"].sum(1, keepdims=True)))[np.arange(g), np.arange(g) % 4]; d = w.reshape(-1, 4).mean(1)
        print(f"{a} vs 3x {b}: {100*w.mean():.1f}% +/- {196*d.std(ddof=1)/len(d)**.5:.1f} (even is 25%), by faction {[round(100*w[i::4].mean()) for i in range(4)]}, {time.time()-t:.0f} s")
    else:
        from .tournament import tables, summarize
        g, S = int(sys.argv[2]) // 4, dict(x.split("=", 1) for x in sys.argv[3:]); T = tables(len(S), g, 7); seats = np.concatenate([[np.roll(x, i) for i in range(4)] for x in T]); r = match(list(S.values()), seats, np.repeat(np.arange(g) + 41_000_000, 4)); s = summarize(list(S), seats, r["win"], r["vp"], np.repeat(np.arange(g), 4))
        for q in s["rows"]: print(f"{q['name']:16s} {q['elo']:+4d} ({q['elo_lo']:+d} to {q['elo_hi']:+d})  win {100*q['win']:.1f}% ({100*q['win_lo']:.1f} to {100*q['win_hi']:.1f}) by faction {[None if x is None else round(100*x) for x in q['by_faction']]} games {q['games']}")
        print(f"{time.time()-t:.0f} s")


if __name__ == "__main__": main()
