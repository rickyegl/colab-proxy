"""The three self-play learners of train_rl.py, with playing and learning in C++ (engine/train.hpp). Same losses, schedules and
command line, and the same files: last.pt goes back and forth between the two, net.bin plays the same way.
  python3 -m rootbot.fast_rl --algo ppo --out runs/ppo --init runs/r1/teacher/last.pt --H 128 --L 0 --minutes 20"""
import argparse, ctypes as C, json, os, time
import numpy as np, torch
from . import engine as E
from .model import Agent, load

ALGO = {"ppo": 0, "league": 1, "mirror": 2}; NETS = ("pi", "val", "bel"); f32 = C.c_float


def order(net):
    """Parameters of one MLP in file order, with whether PyTorch holds them turned round."""
    o = [(net.inp.weight, True), (net.inp.bias, False)]
    for n, l in zip(net.norms, net.layers): o += [(n.weight, False), (n.bias, False), (l.weight, False), (l.bias, False)]
    return o + [(net.norms[-1].weight, False), (net.norms[-1].bias, False), (net.head.weight, False), (net.head.bias, False)]


def flat(net, get=lambda p: p): return np.concatenate([(get(p).t() if t else get(p)).detach().float().contiguous().numpy().ravel() for p, t in order(net)])


def unflat(net, x, put=lambda p, v: p.data.copy_(v)):
    i = 0
    for p, t in order(net): n = p.numel(); v = torch.from_numpy(x[i:i + n].copy()); put(p, v.view(p.shape[1], p.shape[0]).t() if t else v.view(p.shape)); i += n


class Fast:
    """Handle on the C++ trainer. Banks: 0 network, 1 average, 2 and 3 Adam's moments, 4-7 league opponents."""
    def __init__(s, algo, envs, steps, H, L, epochs, mb, lam, clip, seed, threads=None, belshare=0.25):
        s.n, s.N, s.T = envs * steps, envs, steps
        h = E.L.rl_new(envs, steps, H, L, epochs, mb, ALGO[algo], threads or E.CORES, f32(lam), f32(clip), f32(belshare), C.c_uint64(seed))
        if not h: raise RuntimeError(E.L.root_error().decode())
        s.h = C.c_void_p(h)
    def __del__(s):
        if getattr(s, "h", None): E.L.rl_free(s.h); s.h = None
    def put(s, bank, i, x): E.L.rl_put(s.h, bank, i, E._p(np.ascontiguousarray(x, np.float32), f32))
    def get(s, bank, i): x = np.zeros(E.L.rl_size(s.h, i), np.float32); E.L.rl_get(s.h, bank, i, E._p(x, f32)); return x
    def load(s, bank, agent, get=lambda p: p, nets=NETS):
        for i, k in enumerate(nets): s.put(bank, i, flat(getattr(agent, k), get))
    def store(s, bank, agent):
        for i, k in enumerate(NETS): unflat(getattr(agent, k), s.get(bank, i))
    def adam(s, agent, opt, save):
        """Adam's state, to or from a torch optimizer over agent.parameters()."""
        st = np.zeros(3, np.int64); i64 = C.POINTER(C.c_int64)
        if save: E.L.rl_steps(s.h, st.ctypes.data_as(i64), 0)
        for i, k in enumerate(NETS):
            net = getattr(agent, k)
            if save:
                if not st[i]: continue
                for b, key in ((2, "exp_avg"), (3, "exp_avg_sq")): unflat(net, s.get(b, i), lambda p, v: opt.state[p].__setitem__(key, v.contiguous().clone()))
                for p in net.parameters(): opt.state[p]["step"] = torch.tensor(float(st[i]))
            elif all(p in opt.state for p in net.parameters()):
                s.put(2, i, flat(net, lambda p: opt.state[p]["exp_avg"])); s.put(3, i, flat(net, lambda p: opt.state[p]["exp_avg_sq"])); st[i] = int(opt.state[net.inp.bias]["step"])
        if not save: E.L.rl_steps(s.h, st.ctypes.data_as(i64), 1)
    def collect(s): E.L.rl_collect(s.h)
    def update(s, lr, ent, vpw, alpha, kl, pull, perm=None): E.L.rl_update(s.h, f32(lr), f32(ent), f32(vpw), f32(alpha), f32(kl), f32(pull), None if perm is None else E._p(np.ascontiguousarray(perm, np.int32), C.c_int))
    def stats(s): o, l, t = np.zeros(16), np.zeros((4, 2), np.uint64), np.zeros(8); E.L.rl_stats(s.h, E._p(o, C.c_double), E._p(l, C.c_uint64), E._p(t, C.c_double)); return o, l.astype(np.int64), t
    def data(s):
        n = s.n; u8 = lambda *k: np.zeros(k, np.uint8); f = lambda *k: np.zeros(k, np.float32); i = lambda: np.zeros(n, np.int32)
        d = dict(obs=u8(n, 1088), full=u8(n, 1088), loc=u8(n, E.NCARD), mask=u8(n, E.NACT), act=i(), lp=f(n), who=i(), v=f(n, 8), rew=f(n, 8), vn=f(s.N, 8), done=u8(n), mine=u8(n))
        E.L.rl_data(s.h, *[E._p(x, {np.dtype(np.uint8): C.c_uint8, np.dtype(np.float32): f32, np.dtype(np.int32): C.c_int}[x.dtype]) for x in d.values()]); return d


def args_():
    p = argparse.ArgumentParser(); a = p.add_argument
    a("--algo", choices=list(ALGO), default="ppo"); a("--out", required=True); a("--minutes", type=float, default=10); a("--total-minutes", type=float, default=0, help="planned length over all sessions, for schedules; default --minutes")
    a("--total-steps", type=float, default=0, help="plan the run in decisions instead of minutes, to compare at equal samples")
    a("--envs", type=int, default=512); a("--steps", type=int, default=64); a("--H", type=int, default=256); a("--L", type=int, default=2)
    a("--lr", type=float, default=5e-4); a("--lr-end", type=float, default=1e-4); a("--epochs", type=int, default=2); a("--mb", type=int, default=4096); a("--lam", type=float, default=0.98); a("--clip", type=float, default=0.2)
    a("--ent", type=float, default=0.02); a("--ent-end", type=float, default=0.002); a("--vp", type=float, default=0.5, help="weight of points beside winning"); a("--vp-end", type=float, default=0.1, help="the same from the middle of the run on"); a("--magnet", type=float, default=0.05); a("--kl", type=float, default=0.1); a("--belief-share", type=float, default=0.25, help="share of each minibatch that trains the card guesser, in the first pass")
    a("--init", default=""); a("--seed", type=int, default=0); a("--threads", type=int, default=0); a("--save-every", type=float, default=2, help="minutes"); a("--snaps", type=int, default=30, help="league: past versions saved over the whole run")
    a("--head-start", default="", help="M,E,A,V: up to this many points in hand at the start of a training game, for half the seats")
    a("--stop", type=float, default=0, help="end this session after this many million decisions in all, whatever the plan")
    a("--marks", default="", help="save net-X.bin after these many minutes (or million decisions with --total-steps), comma separated"); return p.parse_args()


def main():
    a = args_(); torch.manual_seed(a.seed); np.random.seed(a.seed); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(1)
    net = Agent(a.H, a.L, belief=True); ema = Agent(a.H, a.L, belief=True); ema.load_state_dict(net.state_dict()); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4, eps=1e-5)
    it = steps = games = 0; mins = 0.0; snaps = []; wr = {}; ck = os.path.join(a.out, "last.pt"); total = a.total_minutes or a.minutes
    if os.path.exists(ck):
        torch.serialization.add_safe_globals([np._core.multiarray.scalar, np.dtype, np.dtypes.Float64DType]); d = torch.load(ck, map_location="cpu", weights_only=True); assert d["cfg"] == net.cfg, "checkpoint has another size"; net.load_state_dict(d["model"]); ema.load_state_dict(d["ema"]); opt.load_state_dict(d["opt"])
        it, steps, games, mins, snaps, wr = d["it"], d["steps"], d["games"], d["mins"], d["snaps"], d["wr"]; print(f"resumed at {mins:.1f} min, {steps/1e6:.1f}M steps", flush=True)
    elif a.init: src, _ = load(a.init); net.load_state_dict(src.state_dict()); ema.load_state_dict(src.state_dict()); print("starting from", a.init, flush=True)
    F = Fast(a.algo, a.envs, a.steps, a.H, a.L, a.epochs, a.mb, a.lam, a.clip, a.seed * 7919 + it + 1, a.threads or None, a.belief_share); a.head_start and E.L.rl_head(F.h, (C.c_int * 4)(*map(int, a.head_start.split(",")))); F.load(0, net); F.load(1, ema); F.adam(net, opt, save=False)
    slot = [None] * 4; log = open(os.path.join(a.out, "log.jsonl"), "a"); done = lambda: steps / a.total_steps if a.total_steps else mins / max(1e-6, total); marks = sorted(float(x) for x in a.marks.split(",") if x)

    def snapshot(): n = f"snap_{it:07d}.pt"; F.store(0, net); torch.save({k: v.half() for k, v in net.state_dict().items()}, os.path.join(a.out, n)); snaps.append(n)
    def refresh():
        names = [n for n in snaps[-40:] if os.path.exists(os.path.join(a.out, n))]
        if not names: return
        w = np.array([(1 - wr.get(n, 0.3)) ** 2 + 0.05 for n in names])
        for i, k in enumerate(np.random.choice(len(names), 4, p=w / w.sum())):
            if slot[i] != names[k]: m = Agent(a.H, a.L, belief=False); m.load_state_dict({q: v for q, v in torch.load(os.path.join(a.out, names[k]), weights_only=True).items() if not q.startswith("bel.")}); F.load(4 + i, m, nets=NETS[:2]); slot[i] = names[k]; E.L.rl_clear(F.h, i)
    def save():
        F.store(0, net); F.store(1, ema); F.adam(net, opt, save=True)
        torch.save(dict(cfg=net.cfg, model=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), it=it, steps=steps, games=games, mins=mins, snaps=snaps, wr=wr), ck + ".tmp"); os.replace(ck + ".tmp", ck); player().export(os.path.join(a.out, "net.bin"))
    def player(): m, b = (ema, 1) if a.algo == "mirror" else (net, 0); F.store(b, m); return m

    if snaps: refresh()
    E.L.rl_deal(F.h); t0 = last = lastlog = time.time(); base = mins; nextsnap = done() if not snaps else done() + 1 / a.snaps; n0 = steps
    while done() < 1 and not (a.stop and steps >= a.stop * 1e6) and (a.total_steps or time.time() - t0 < a.minutes * 60):
        F.collect(); fr = min(1.0, done()); lr = a.lr + (a.lr_end - a.lr) * fr; vpw = a.vp_end + (a.vp - a.vp_end) * max(0.0, 1 - 2 * fr); alpha = a.magnet / (1 + it / 30) ** 0.5 if a.algo == "mirror" else 0.0
        F.update(lr, a.ent + (a.ent_end - a.ent) * fr, vpw, alpha, a.kl, 1 - min(0.999, 1 - 1 / (2 + it * 2))); it += 1; steps += F.n; now = time.time(); mins = base + (now - t0) / 60
        if a.algo == "league":
            st = F.stats()[1]
            for k in range(4):
                if st[k, 1] >= 40 and slot[k]: wr[slot[k]] = float(0.7 * wr.get(slot[k], 0.7) + 0.3 * (1 - min(1, st[k, 0] / st[k, 1] * 2))); E.L.rl_clear(F.h, k)
            if done() >= nextsnap or not snaps: snapshot(); nextsnap = done() + 1 / a.snaps
            if it % 5 == 0: refresh()
        o, _, sec = F.stats(); games += int(o[5])
        while marks and (steps / 1e6 if a.total_steps else mins) >= marks[0]: player().export(os.path.join(a.out, f"net-{marks.pop(0):g}.bin"))
        if now - lastlog > 15 or done() >= 1:
            r = dict(min=round(mins, 2), it=it, steps=steps, games=games, sps=int((steps - n0) / max(1e-6, now - t0)), play=round(sec[0] / (sec[0] + sec[1]), 2), win=[round(x / max(1, o[5]), 2) for x in o[:4]], pl=round(o[6], 4), vl=round(o[7], 4), bl=round(o[8], 4), ent=round(o[9], 4), kl=round(o[10], 4), lr=lr, vpw=vpw, alpha=alpha); lastlog = now; log.write(json.dumps(r) + "\n"); log.flush(); print(json.dumps(r), flush=True)
        if now - last > a.save_every * 60: last = now; save()
    save(); print(f"done: {mins:.1f} min, {steps/1e6:.1f}M steps, {games} games", flush=True)


if __name__ == "__main__":
    main()
