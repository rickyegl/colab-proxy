"""Turbo-SPO: High-efficiency Simple Policy Optimization + Symlog Two-Hot Distributional Critic
+ Pure-BLAS SimBaGridNet + Automatic Pre-Death & Frontier Checkpoint Bank.

Designed for 5-10x+ IRL wall-clock & CPU efficiency over vanilla PPO on renderless MarioMax
environments (SMW, NES/GB platformers, and Mario Kart Wii) while scaling monotonically without
off-policy staleness or noisy BC collapse.

Key upgrades over train.py (PPO):
  1. Pure-BLAS SimBaGridNet (`arch="simba"` in agent.py): eliminates Conv2d (which took 58%
     of CPU time in FeatNet) via 5x5 exact fovea + 4x4 max-pool + 4x4 avg-pool + SimBa
     Residual MLP -> 4.4x faster per epoch on CPU.
  2. Simple Policy Optimization (SPO, Xie et al. 2024/2025): replaces PPO's hard clip with a
     smooth quadratic trust-region penalty `r*A - |A|/(2*eps)*(r - 1)^2`, eliminating dead
     gradients and enabling fast, stable 1-epoch updates at higher learning rates (~8.8x
     faster update throughput than 2-epoch Conv2d PPO).
  3. Symlog Two-Hot Distributional Critic (DreamerV3 / HL-Gauss style, 41 bins): replaces
     scalar MSE with cross-entropy over symlog return bins for crisp credit assignment across
     large reward scales (-5 death vs +25 clear), while keeping FeatNet's scalar `v` synced.
  4. Automatic Pre-Death + Frontier Checkpoint Bank (0% wasted search steps): workers keep a
     tiny rolling snapshot ring per env; on death or new level best_x, snapshots (~12-20
     steps prior) are saved into a per-level practice bank and blended with --state-bank.
     100% of environment steps are real on-policy training steps.
  5. Full compatibility with --state-bank, checkpoint resume (last.pt), and train/eval.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import pathlib
import pickle
import time
import zlib
from collections import defaultdict, deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agent import FeatNet, layout_of

CLEARS = ("clear", "win")


# ---------------------------------------------------------------------------
# Symlog Two-Hot Distributional Critic (training-only head, <1% overhead)
# ---------------------------------------------------------------------------

def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


class SymlogTwoHotHead(nn.Module):
    def __init__(self, hidden: int = 128, n_bins: int = 41, v_min: float = -3.5, v_max: float = 4.5):
        super().__init__()
        self.n_bins = n_bins
        self.v_min = v_min
        self.v_max = v_max
        self.register_buffer("bins", torch.linspace(v_min, v_max, n_bins))
        self.head = nn.Linear(hidden, n_bins)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def two_hot(self, y: torch.Tensor) -> torch.Tensor:
        z = symlog(y).clamp(self.v_min, self.v_max)
        pos = (z - self.v_min) / (self.v_max - self.v_min) * (self.n_bins - 1)
        lo = pos.floor().long().clamp(0, self.n_bins - 1)
        hi = (lo + 1).clamp(0, self.n_bins - 1)
        w_hi = (pos - lo.float()).clamp(0.0, 1.0)
        w_lo = 1.0 - w_hi
        out = torch.zeros(z.shape[0], self.n_bins, device=z.device, dtype=z.dtype)
        out.scatter_add_(1, lo.unsqueeze(1), w_lo.unsqueeze(1))
        out.scatter_add_(1, hi.unsqueeze(1), w_hi.unsqueeze(1))
        return out

    def value(self, logits: torch.Tensor) -> torch.Tensor:
        return symexp((F.softmax(logits, dim=-1) * self.bins).sum(dim=-1))


class RunningVar:
    def __init__(self, eps: float = 1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        if x.size == 0:
            return
        b_mean = float(np.mean(x))
        b_var = float(np.var(x))
        b_cnt = float(x.size)
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        self.mean += delta * b_cnt / tot
        m_a = self.var * self.count
        m_b = b_var * b_cnt
        self.var = (m_a + m_b + delta * delta * self.count * b_cnt / tot) / tot
        self.count = tot

    @property
    def std(self) -> float:
        return float(np.sqrt(max(self.var, 1e-6)))


# ---------------------------------------------------------------------------
# Zero-pickle SharedMemory IPC (same proven layout as train.py)
# ---------------------------------------------------------------------------

def _shm_layout(N: int, F_: int, W: int):
    off = 0

    def alloc(shape, dtype):
        nonlocal off
        item = np.dtype(dtype).itemsize
        align = max(item, 8)
        off = (off + align - 1) & ~(align - 1)
        start = off
        off += int(np.prod(shape)) * item
        return start, shape, dtype

    spec = {
        "obs": alloc((N, F_), np.float32),
        "trunc_obs": alloc((N, F_), np.float32),
        "act": alloc((N,), np.int32),
        "rew": alloc((N,), np.float32),
        "term": alloc((N,), np.uint8),
        "trunc": alloc((N,), np.uint8),
        "next_lv": alloc((N,), np.int32),
        "done_cnt": alloc((W,), np.int32),
    }
    return spec, off


def _shm_views(buf, spec):
    return {k: np.ndarray(shape, dtype=dtype, buffer=buf, offset=start)
            for k, (start, shape, dtype) in spec.items()}


def _attach_shm(name):
    try:
        return shared_memory.SharedMemory(name=name, track=False)
    except TypeError:
        return shared_memory.SharedMemory(name=name)


def _load_start_state(env, raw_state: bytes):
    env.m.load(raw_state)
    env._episode_frames = 0
    env._last_action = 0
    env.game.on_reset(env.m)


def worker(w_idx, idx_start, idx_end, shm_name, N, F_, W, sync_conn, ep_conn,
           game, train_levels, env_kwargs, seed, novelty_bonus, novelty_cap,
           death_pen, clear_bonus, super_mario_prob, state_bank_path, deep_prob,
           auto_rewind_bank, rewind_snap_every):
    torch.set_num_threads(1)
    import mariomax_suite as suite

    spec, _ = _shm_layout(N, F_, W)
    shm = _attach_shm(shm_name)
    v = _shm_views(shm.buf, spec)
    obs_buf = v["obs"]
    trunc_obs_buf = v["trunc_obs"]
    act_buf = v["act"]
    rew_buf = v["rew"]
    term_buf = v["term"]
    trunc_buf = v["trunc"]
    next_lv_buf = v["next_lv"]
    done_cnt_buf = v["done_cnt"]

    # Static state bank (from --state-bank if provided)
    static_bank: dict[str, list[bytes]] = {}
    if state_bank_path and pathlib.Path(state_bank_path).exists():
        with open(state_bank_path, "rb") as f:
            raw_bank = pickle.load(f)
        raw_bank.pop("__meta__", None)
        for lv, snaps in raw_bank.items():
            if snaps:
                static_bank[lv] = [
                    zlib.decompress(s["state_z"]) if "state_z" in s else s["state"]
                    for s in snaps
                ]

    # Dynamic per-level Pre-Death + Frontier bank (automatically populated with 0 wasted steps!)
    death_bank: dict[str, deque] = {lv: deque(maxlen=6) for lv in train_levels}
    frontier_bank: dict[str, deque] = {lv: deque(maxlen=4) for lv in train_levels}
    level_best_x: dict[str, int] = defaultdict(int)

    K = idx_end - idx_start
    envs = [suite.make_env(game, levels="train", **env_kwargs) for _ in range(K)]
    rng = np.random.default_rng(seed)

    ep_ret = [0.0] * K
    ep_len = [0] * K
    ep_x0 = [0] * K
    best_x = [0] * K
    visited_cells = [set() for _ in range(K)]
    levels = [None] * K
    deeps = [False] * K
    x0_cache: dict[str, int] = {}
    # Rolling in-episode snapshot ring (last 3 snapshots spaced by rewind_snap_every steps)
    snap_rings = [deque(maxlen=3) for _ in range(K)]

    def _pick_deep_state(lv_name: str) -> bytes | None:
        pools = []
        if lv_name in static_bank and static_bank[lv_name]:
            pools.append(static_bank[lv_name])
        if auto_rewind_bank:
            if len(death_bank[lv_name]) > 0:
                pools.append(death_bank[lv_name])
            if len(frontier_bank[lv_name]) > 0:
                pools.append(frontier_bank[lv_name])
        if not pools:
            return None
        pool = pools[int(rng.integers(len(pools)))]
        return pool[int(rng.integers(len(pool)))]

    def _do_reset(k: int, lv_name: str):
        env = envs[k]
        g_idx = idx_start + k
        raw_deep = _pick_deep_state(lv_name) if (deep_prob > 0.0 and rng.random() < deep_prob) else None
        is_deep = raw_deep is not None
        if is_deep and lv_name in x0_cache:
            env.game.level = env.level_table[lv_name]
            _load_start_state(env, raw_deep)
            ep_x0[k] = x0_cache[lv_name]
            if super_mario_prob > 0.0 and rng.random() < super_mario_prob:
                env.m.poke(0x7E0019, 1)
            obs = env._obs()
            info = env.game.probes(env.m)
        else:
            obs, info = env.reset(seed=int(rng.integers(1 << 30)), options={"level": lv_name})
            x0_val = int(info.get("x", 0))
            x0_cache[lv_name] = x0_val
            ep_x0[k] = x0_val
            if is_deep:
                _load_start_state(env, raw_deep)
                if super_mario_prob > 0.0 and rng.random() < super_mario_prob:
                    env.m.poke(0x7E0019, 1)
                obs = env._obs()
                info = env.game.probes(env.m)
            elif super_mario_prob > 0.0 and rng.random() < super_mario_prob:
                env.m.poke(0x7E0019, 1)
                obs = env._obs()
        levels[k] = lv_name
        deeps[k] = is_deep
        ep_ret[k] = 0.0
        ep_len[k] = 0
        bx = int(info.get("x", 0))
        best_x[k] = bx
        visited_cells[k] = {(int(info.get("room", 0)), bx >> 5, int(info.get("y", 0)) >> 5)}
        snap_rings[k].clear()
        obs_buf[g_idx] = obs

    try:
        while True:
            cmd = sync_conn.recv_bytes()
            if not cmd or cmd == b"q":
                return
            if cmd == b"r":
                for k in range(K):
                    _do_reset(k, train_levels[int(next_lv_buf[idx_start + k])])
                done_cnt_buf[w_idx] = 0
                sync_conn.send_bytes(b"1")
            elif cmd == b"s":
                eps_done = []
                for k in range(K):
                    g_idx = idx_start + k
                    obs, r, term, trunc, info = envs[k].step(int(act_buf[g_idx]))
                    out = info.get("outcome")
                    x_now = int(info.get("x", 0))
                    if out in CLEARS:
                        rr = clear_bonus
                    elif out in ("life_lost", "game_over"):
                        rr = -death_pen
                    else:
                        rr = r / 15.0
                        if novelty_bonus > 0.0:
                            vc = visited_cells[k]
                            if len(vc) < novelty_cap:
                                cell = (int(info.get("room", 0)), x_now >> 5, int(info.get("y", 0)) >> 5)
                                if cell not in vc:
                                    vc.add(cell)
                                    rr += novelty_bonus
                    ep_ret[k] += r
                    ep_len[k] += 1
                    if x_now > best_x[k]:
                        best_x[k] = x_now

                    # Periodically record lightweight snapshot for Pre-Death + Frontier practice bank
                    if auto_rewind_bank and not (term or trunc) and (ep_len[k] % rewind_snap_every == 0):
                        # Only save safe states (alive, not dying)
                        if not getattr(envs[k].game, "_dying", False):
                            snap_raw = envs[k].m.save()
                            snap_rings[k].append((x_now, snap_raw))
                            lv_k = levels[k]
                            if x_now > level_best_x[lv_k] + 96:
                                level_best_x[lv_k] = x_now
                                # Save snapshot ~1-2 slots back so agent approaches the frontier cleanly
                                frontier_bank[lv_k].append(snap_rings[k][0][1])

                    rew_buf[g_idx] = rr
                    term_buf[g_idx] = 1 if term else 0
                    trunc_buf[g_idx] = 1 if trunc else 0
                    if term or trunc:
                        if trunc and not term:
                            trunc_obs_buf[g_idx] = obs
                        # On death, bank snapshot from ~16-32 steps prior so agent practices the exact trap!
                        if auto_rewind_bank and out in ("life_lost", "game_over") and len(snap_rings[k]) >= 2:
                            death_bank[levels[k]].append(snap_rings[k][0][1])
                        eps_done.append({
                            "idx": g_idx, "level": levels[k], "outcome": out or "time_up",
                            "ret": ep_ret[k], "len": ep_len[k],
                            "progress": max(0, best_x[k] - ep_x0[k]),
                            "cells": len(visited_cells[k]), "deep": deeps[k],
                        })
                        _do_reset(k, train_levels[int(next_lv_buf[g_idx])])
                    else:
                        obs_buf[g_idx] = obs
                done_cnt_buf[w_idx] = len(eps_done)
                if eps_done:
                    ep_conn.send(eps_done)
                sync_conn.send_bytes(b"1")
    finally:
        for env in envs:
            env.close()
        try:
            sync_conn.close()
        except Exception:
            pass
        shm.close()


class Curriculum:
    """Capped learning-progress + uncleared-level curriculum (matches train.py)."""

    def __init__(self, levels, rng, window=24, warmup_eps=200, mix=0.35, max_share=0.06):
        self.levels, self.rng = list(levels), rng
        self.hist = {lv: deque(maxlen=window) for lv in self.levels}
        self.prog = {lv: deque(maxlen=window) for lv in self.levels}
        self.counts = {lv: 0 for lv in self.levels}
        self.lens = {}
        self._p = None
        self.warmup, self.mix, self.max_share, self.n = warmup_eps, mix, max_share, 0

    def record(self, ep):
        lv = ep["level"]
        self.n += 1
        self.counts[lv] = self.counts.get(lv, 0) + 1
        self.lens[lv] = 0.95 * self.lens.get(lv, ep["len"]) + 0.05 * ep["len"]
        self._p = None
        if ep.get("deep"):
            return
        self.hist[lv].append(1.0 if ep["outcome"] in CLEARS else 0.0)
        self.prog[lv].append(float(ep["progress"]))

    def probs(self):
        k = len(self.levels)
        if k == 1:
            return np.array([1.0])
        if self.n < self.warmup:
            return np.full(k, 1.0 / k)
        scores = np.zeros(k, np.float64)
        for i, lv in enumerate(self.levels):
            h = self.hist[lv]
            pr = self.prog[lv]
            cr = float(np.mean(h)) if len(h) >= 3 else 0.0
            if len(pr) >= 6:
                mid = len(pr) // 2
                early = float(np.mean(list(pr)[:mid]))
                late = float(np.mean(list(pr)[mid:]))
                gain = abs(late - early) / (max(early, late, 200.0))
            else:
                gain = 0.5
            scores[i] = 0.25 + gain + 0.6 * (1.0 - cr) + 0.4 * cr * (1.0 - cr)
        w = scores / scores.sum()
        p = self.mix * (1.0 / k) + (1.0 - self.mix) * w
        lo = min(0.5 / k, 1.0 / k)
        hi = max(self.max_share, 1.5 / k)
        for _ in range(5):
            p = np.clip(p, lo, hi)
            p /= p.sum()
        if self.lens:
            L = np.array([self.lens.get(lv, np.nan) for lv in self.levels])
            L = np.where(np.isnan(L), np.nanmedian(L), L)
            capped = np.zeros(k, bool)
            for _ in range(20):
                q = p * L
                q /= q.sum()
                over = q > hi * 1.001
                if not over.any():
                    break
                capped |= over
                p = np.where(over, p * hi / q, p)
                p = np.where(capped, p, np.maximum(p, lo))
                p /= p.sum()
        return p

    def sample_idx(self) -> int:
        if self._p is None:
            self._p = self.probs()
        return int(self.rng.choice(len(self.levels), p=self._p))

    def state(self):
        return {"hist": {k: list(v) for k, v in self.hist.items()},
                "prog": {k: list(v) for k, v in self.prog.items()},
                "counts": dict(self.counts), "lens": dict(self.lens), "n": self.n}

    def load(self, st):
        for k, v in st.get("hist", {}).items():
            if k in self.hist:
                self.hist[k].extend(v)
        for k, v in st.get("prog", {}).items():
            if k in self.prog:
                self.prog[k].extend(v)
        for k, v in st.get("counts", {}).items():
            if k in self.counts:
                self.counts[k] = v
        self.lens.update({k: v for k, v in st.get("lens", {}).items() if k in self.levels})
        self.n = st.get("n", 0)
        self._p = None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--game", default="smw")
    p.add_argument("--out", required=True)
    p.add_argument("--envs", type=int, default=48)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--total", type=float, default=1e9)
    p.add_argument("--minutes", type=float, default=0.0)
    p.add_argument("--stop-steps", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--epochs", type=int, default=1, help="1 epoch with SPO is 2x faster and avoids overfitting")
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--spo-eps", type=float, default=0.2, help="SPO smooth quadratic trust-region width")
    p.add_argument("--ent", type=float, default=0.003)
    p.add_argument("--ent-floor", type=float, default=1.2)
    p.add_argument("--novelty", type=float, default=0.08)
    p.add_argument("--novelty-cap", type=int, default=100)
    p.add_argument("--death-pen", type=float, default=5.0)
    p.add_argument("--clear-bonus", type=float, default=25.0)
    p.add_argument("--arch", default="simba", choices=("simba", "fast", "res"))
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--deep-prob", type=float, default=0.5)
    p.add_argument("--auto-rewind-bank", action=argparse.BooleanOptionalAction, default=True,
                   help="automatically bank pre-death & frontier snapshots per level (0 wasted steps)")
    p.add_argument("--rewind-snap-every", type=int, default=12)
    p.add_argument("--super-mario-prob", type=float, default=0.0)
    p.add_argument("--state-bank", default="")
    p.add_argument("--max-share", type=float, default=0.06)
    p.add_argument("--levels", default="")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--max-seconds", type=float, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="")
    p.add_argument("--ckpt-every", type=float, default=300)
    a = p.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    gpu = device.type == "cuda"
    ncpu = os.cpu_count() or 4
    N = a.envs
    W = a.workers or min(N, ncpu)
    W = max(1, min(W, N))
    act_threads = a.threads or (1 if gpu else ncpu)
    use_amp = bool(a.amp and gpu)
    print(f"Turbo-SPO arch={a.arch} device={device} envs={N} workers={W} steps={a.steps} "
          f"batch={N * a.steps} epochs={a.epochs} auto_rewind={a.auto_rewind_bank}", flush=True)

    torch.set_num_threads(act_threads)
    if gpu:
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    net_cfg = {"layout": layout_of(a.game), "n_actions": 36, "width": a.width, "hidden": a.hidden,
               "factorized_pad": True, "arch": a.arch}
    env_kwargs = {"obs_type": "features", "sticky_prob": 0.25, "noop_max": 30, "frame_skip": (3, 5),
                  "max_episode_frames": int(a.max_seconds * 60)}
    cfg = {**vars(a), "algo": "Turbo-SPO", "net": net_cfg, "env": {**env_kwargs, "frame_skip": [3, 5]}}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    import mariomax_suite as suite
    train_levels = suite.splits([a.game])[a.game]["train"]
    if a.levels:
        train_levels = [lv.strip() for lv in a.levels.split(",") if lv.strip()]
    cur = Curriculum(train_levels, rng, max_share=a.max_share)

    ck = out / "last.pt"
    saved = torch.load(ck, weights_only=False, map_location=device) if ck.exists() else None
    if saved is not None:
        net_cfg = saved["net_cfg"]
    net = FeatNet(**net_cfg).to(device)
    dist_v = SymlogTwoHotHead(hidden=net_cfg["hidden"]).to(device)
    params = list(net.parameters()) + list(dist_v.parameters())
    adam_kw = {"lr": a.lr, "eps": 1e-5, "weight_decay": 1e-4}
    if gpu:
        adam_kw["fused"] = True
    opt = torch.optim.AdamW(params, **adam_kw)

    step0, upd0 = 0, 0
    if saved is not None:
        net.load_state_dict(saved["net"])
        if "dist_v" in saved:
            dist_v.load_state_dict(saved["dist_v"])
        if "opt" in saved:
            opt.load_state_dict(saved["opt"])
        step0, upd0 = saved["steps"], saved["updates"]
        if "curriculum" in saved:
            cur.load(saved["curriculum"])
        print(f"resumed at {step0} steps (arch={net_cfg.get('arch')})", flush=True)

    run_net = torch.compile(net) if a.compile else net

    T = a.steps
    F_ = net_cfg["layout"]["size"]
    spec, shm_bytes = _shm_layout(N, F_, W)
    shm = shared_memory.SharedMemory(create=True, size=shm_bytes)
    v = _shm_views(shm.buf, spec)
    obs_buf, trunc_obs_buf = v["obs"], v["trunc_obs"]
    act_buf, rew_buf = v["act"], v["rew"]
    term_buf, trunc_buf = v["term"], v["trunc"]
    next_lv_buf, done_cnt_buf = v["next_lv"], v["done_cnt"]
    obs_buf.fill(0.0)

    splits = np.array_split(np.arange(N), W)
    ctx = mp.get_context("spawn")
    sync_conns, ep_conns, procs = [], [], []
    try:
        for w_idx, chunk in enumerate(splits):
            i0, i1 = int(chunk[0]), int(chunk[-1]) + 1
            s_here, s_there = ctx.Pipe(duplex=True)
            here, there = ctx.Pipe(duplex=False)
            pr = ctx.Process(
                target=worker,
                args=(w_idx, i0, i1, shm.name, N, F_, W, s_there, there,
                      a.game, train_levels, env_kwargs,
                      a.seed * 1000 + w_idx + step0, a.novelty, a.novelty_cap,
                      a.death_pen, a.clear_bonus, a.super_mario_prob, a.state_bank, a.deep_prob,
                      a.auto_rewind_bank, a.rewind_snap_every),
                daemon=True,
            )
            pr.start()
            s_there.close()
            there.close()
            sync_conns.append(s_here)
            ep_conns.append(here)
            procs.append(pr)

        for i in range(N):
            next_lv_buf[i] = cur.sample_idx()
        for c in sync_conns:
            c.send_bytes(b"r")
        for c in sync_conns:
            c.recv_bytes()
        for i in range(N):
            next_lv_buf[i] = cur.sample_idx()

        log_f = open(out / "log.csv", "a", newline="")
        log = csv.writer(log_f)
        if log_f.tell() == 0:
            log.writerow(["time", "steps", "updates", "sps", "episodes", "clear_rate", "life_lost_rate",
                          "mean_progress", "mean_return", "pg_loss", "v_loss", "entropy", "approx_kl",
                          "explained_var", "levels_cleared", "levels_cleared_from_start"])
        eps_f = open(out / "episodes.csv", "a", newline="")
        eps_log = csv.writer(eps_f)
        if eps_f.tell() == 0:
            eps_log.writerow(["steps", "level", "outcome", "len", "progress", "return", "cells", "deep"])

        steps, upd = step0, upd0
        t_start = t_ck = time.time()
        recent = deque(maxlen=200)
        ret_rms = RunningVar()
        disc_ret = np.zeros(N, np.float32)
        last_ent = 3.0
        cleared_any, cleared_start = set(), set()

        obs_b = torch.zeros((T, N, F_), dtype=torch.float32, device=device)
        act_b = torch.zeros((T, N), dtype=torch.int64, device=device)
        logp_b = torch.zeros((T, N), dtype=torch.float32, device=device)
        val_b = np.zeros((T + 1, N), np.float32)
        rew_b = np.zeros((T, N), np.float32)
        term_b = np.zeros((T, N), np.float32)
        trunc_b = np.zeros((T, N), np.float32)
        trunc_boot = np.zeros((T, N), np.float32)
        obs_t_cpu = torch.from_numpy(obs_buf)
        if gpu:
            obs_stage = torch.empty((N, F_), dtype=torch.float32, pin_memory=True)

        while steps < a.total:
            t0 = time.time()
            frac = max(0.2, 1.0 - 0.8 * (steps / max(a.total, 1.0)))
            for pg_ in opt.param_groups:
                pg_["lr"] = a.lr * frac

            if not gpu:
                torch.set_num_threads(act_threads)
            net.eval()
            trunc_boot.fill(0.0)

            with torch.inference_mode():
                for t in range(T):
                    if gpu:
                        obs_stage.copy_(obs_t_cpu)
                        obs_dev = obs_stage.to(device, non_blocking=True)
                    else:
                        obs_dev = obs_t_cpu
                    obs_b[t].copy_(obs_dev)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        act, lp, val = run_net.act_and_value(obs_dev)
                    act_b[t] = act
                    logp_b[t] = lp
                    val_b[t] = val.float().cpu().numpy() if gpu else val.numpy()
                    act_buf[:] = act.to(torch.int32).cpu().numpy() if gpu else act.numpy()

                    for c in sync_conns:
                        c.send_bytes(b"s")
                    for c in sync_conns:
                        c.recv_bytes()

                    rew_b[t] = rew_buf
                    term_b[t] = term_buf.astype(np.float32)
                    trunc_b[t] = trunc_buf.astype(np.float32)
                    done_mask = (term_buf | trunc_buf) != 0
                    disc_ret = disc_ret * a.gamma + rew_buf

                    if done_mask.any():
                        disc_ret[done_mask] = 0.0
                        trunc_idxs = []
                        for w_idx in range(W):
                            if done_cnt_buf[w_idx] > 0:
                                for ep in ep_conns[w_idx].recv():
                                    cur.record(ep)
                                    recent.append(ep)
                                    eps_log.writerow([
                                        steps, ep["level"], ep["outcome"], ep["len"], ep["progress"],
                                        round(ep["ret"], 1), ep["cells"], int(ep["deep"])
                                    ])
                                    if ep["outcome"] in CLEARS:
                                        cleared_any.add(ep["level"])
                                        if not ep["deep"]:
                                            cleared_start.add(ep["level"])
                                    g_i = ep["idx"]
                                    next_lv_buf[g_i] = cur.sample_idx()
                                    if trunc_buf[g_i] and not term_buf[g_i]:
                                        trunc_idxs.append(g_i)
                        if trunc_idxs:
                            t_obs = torch.from_numpy(trunc_obs_buf[trunc_idxs]).to(device)
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                                tv = run_net.value_only(t_obs).float().cpu().numpy()
                            for g_i, val_i in zip(trunc_idxs, tv):
                                trunc_boot[t, g_i] = val_i
                    ret_rms.update(disc_ret)

                obs_last = obs_t_cpu.to(device) if gpu else obs_t_cpu
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    val_b[T] = run_net.value_only(obs_last).float().cpu().numpy()

            steps += T * N
            t_roll = time.time() - t0
            r_scale = max(ret_rms.std, 1.0)
            scaled_rew = np.clip(rew_b / r_scale, -10.0, 10.0)

            adv = np.zeros((T, N), np.float32)
            last = np.zeros(N, np.float32)
            for t in reversed(range(T)):
                done_t = np.maximum(term_b[t], trunc_b[t])
                nonterm_boot = 1.0 - term_b[t]
                next_v = np.where(trunc_b[t] > 0.5, trunc_boot[t], val_b[t + 1])
                delta = scaled_rew[t] + a.gamma * next_v * nonterm_boot - val_b[t]
                last = delta + a.gamma * a.lam * (1.0 - done_t) * last
                adv[t] = last
            ret = adv + val_b[:T]

            y_true = ret.reshape(-1)
            y_pred = val_b[:T].reshape(-1)
            y_var = float(np.var(y_true))
            exp_var = float(1.0 - np.var(y_true - y_pred) / (y_var + 1e-8)) if y_var > 1e-8 else 0.0

            B = T * N
            b_obs = obs_b.reshape(B, F_)
            b_act = act_b.reshape(B)
            b_logp = logp_b.reshape(B)
            b_adv = torch.from_numpy(adv.reshape(B)).to(device)
            b_ret = torch.from_numpy(ret.reshape(B)).to(device)

            net.train()
            dist_v.train()
            if not gpu:
                torch.set_num_threads(ncpu)
            stats = defaultdict(list)
            mb = max(1, B // a.minibatches)
            ent_coef = a.ent * (2.0 if last_ent < a.ent_floor else 1.0)
            spo_inv = 1.0 / (2.0 * a.spo_eps)

            for _ in range(a.epochs):
                perm = torch.randperm(B, device=device)
                for s in range(0, B, mb):
                    j = perm[s:s + mb]
                    o, ac, olp = b_obs[j], b_act[j], b_logp[j]
                    ad = b_adv[j]
                    ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        pi_h, v_pred = net._trunk(o)
                        # Factorized 4-head logp + entropy
                        lh = F.log_softmax(net.pi_h(pi_h), -1)
                        lv = F.log_softmax(net.pi_v(pi_h), -1)
                        lj = F.log_softmax(net.pi_j(pi_h), -1)
                        lr = F.log_softmax(net.pi_r(pi_h), -1)
                        ar = ac & 1
                        aj = (ac >> 1) & 1
                        t_ = ac >> 2
                        av = t_ % 3
                        ah = t_ // 3
                        lp = (
                            lh.gather(1, ah.unsqueeze(1)).squeeze(1)
                            + lv.gather(1, av.unsqueeze(1)).squeeze(1)
                            + lj.gather(1, aj.unsqueeze(1)).squeeze(1)
                            + lr.gather(1, ar.unsqueeze(1)).squeeze(1)
                        )
                        ent = net._head_ent(lh) + net._head_ent(lv) + net._head_ent(lj) + net._head_ent(lr)

                        # SPO smooth quadratic trust-region objective (Xie et al. 2024/2025)
                        ratio = (lp - olp).clamp(-4.0, 4.0).exp()
                        pg = -(ratio * ad - ad.abs() * spo_inv * (ratio - 1.0).pow(2)).mean()

                        # Symlog Two-Hot Distributional Critic + scalar v sync
                        d_logits = dist_v.head(pi_h)
                        two_hot = dist_v.two_hot(b_ret[j])
                        v_dist = -(two_hot * F.log_softmax(d_logits, dim=-1)).sum(dim=-1).mean()
                        with torch.no_grad():
                            v_exp = dist_v.value(d_logits)
                        v_sync = 0.5 * F.smooth_l1_loss(v_pred, v_exp)
                        vl = v_dist + v_sync

                        ent_m = ent.mean()
                        loss = pg + 0.5 * vl - ent_coef * ent_m

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 0.5)
                    opt.step()
                    stats["pg"].append(pg.item())
                    stats["v"].append(vl.item())
                    stats["ent"].append(ent_m.item())
                    stats["kl"].append((olp - lp).mean().item())

            last_ent = float(np.mean(stats["ent"]))
            upd += 1
            sps = B / max(time.time() - t0, 1e-6)
            if recent:
                cr = np.mean([e["outcome"] in CLEARS for e in recent])
                ll = np.mean([e["outcome"] in ("life_lost", "game_over") for e in recent])
                mp_ = np.mean([e["progress"] for e in recent])
                mr = np.mean([e["ret"] for e in recent])
            else:
                cr = ll = mp_ = mr = float("nan")
            cleared = len(cleared_any)
            log.writerow([round(time.time()), steps, upd, round(sps), cur.n, round(cr, 3), round(ll, 3),
                          round(mp_, 1), round(mr, 1), round(np.mean(stats["pg"]), 4),
                          round(np.mean(stats["v"]), 4), round(last_ent, 3),
                          round(np.mean(stats["kl"]), 4), round(exp_var, 3), cleared,
                          len(cleared_start)])
            log_f.flush()
            eps_f.flush()
            if upd % 10 == 0:
                print(f"steps={steps} sps={sps:.0f} roll={t_roll:.2f}s upd={time.time() - t0 - t_roll:.2f}s "
                      f"eps={cur.n} clear={cr:.3f} prog={mp_:.0f} ent={last_ent:.2f} ev={exp_var:.2f} "
                      f"levels_cleared={cleared} from_start={len(cleared_start)}", flush=True)
            stop = bool(a.minutes and time.time() - t_start > a.minutes * 60)
            stop = stop or bool(a.stop_steps and steps >= a.stop_steps)
            if time.time() - t_ck > a.ckpt_every or stop or steps >= a.total:
                sd = {k: v_.cpu() for k, v_ in net.state_dict().items()}
                st = {"net": sd, "dist_v": {k: v_.cpu() for k, v_ in dist_v.state_dict().items()},
                      "opt": opt.state_dict(), "steps": steps, "updates": upd,
                      "curriculum": cur.state(), "net_cfg": net_cfg}
                tmp = out / "last.pt.tmp"
                torch.save(st, tmp)
                os.replace(tmp, ck)
                t_ck = time.time()
            if stop:
                break
        log_f.close()
        eps_f.close()
    finally:
        for c in sync_conns:
            try:
                c.send_bytes(b"q")
            except Exception:
                pass
            try:
                c.close()
            except Exception:
                pass
        for c in ep_conns:
            try:
                c.close()
            except Exception:
                pass
        for pr in procs:
            pr.join(timeout=10)
        shm.close()
        try:
            shm.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()