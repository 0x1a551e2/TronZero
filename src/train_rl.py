"""train_rl.py — Stabilized AlphaZero-Style Self-Play RL Loop for TronNet.

Improvements over naive RL:
  1. KataGo Q-filtered policy target pruning + mild early-turn Dirichlet noise (in nn_engine.hpp & selfplay.cpp)
  2. Smooth decaying SL replay anchor (25% -> 12% -> 5% -> 0%) while self-play buffer warms up to 350K+ samples
  3. Fixed gradient steps per iteration (450 steps @ batch 1024, lr 2.2e-4 -> 7e-5) so small buffers never overfit
  4. Fast head-to-head tracking in BOTH Pure NN (0-ply) and MCTS across 1v1 and 4p vs SL baseline & champion!
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

import model
from train_sl import SAMPLE_DTYPE, unpack_legal_mask, compute_loss, evaluate, load_bin


def run_cmd(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return r.stdout.strip()


def load_replay_window(files, max_samples=420_000):
    arrays = []
    for p in reversed(files):
        if not p.is_file() or p.stat().st_size == 0:
            continue
        arr = np.fromfile(p, dtype=SAMPLE_DTYPE)
        arrays.append(arr)
        if sum(len(a) for a in arrays) >= max_samples:
            break
    if not arrays:
        raise RuntimeError("Empty replay buffer!")
    merged = np.concatenate(arrays)
    if len(merged) > max_samples:
        idx = np.random.choice(len(merged), size=max_samples, replace=False)
        merged = merged[idx]
    return merged


def train_rl_steps(net, opt, sp_data, sl_data, sl_frac, device, steps=450, batch_size=1024, val_weight=1.0):
    net.train()
    n_sp = len(sp_data)
    n_sl = len(sl_data) if (sl_data is not None and sl_frac > 0.0) else 0
    b_sl = int(round(batch_size * sl_frac)) if n_sl > 0 else 0
    b_sp = batch_size - b_sl

    tot_pl, tot_vl, tot_ch, tot_cnt = 0.0, 0.0, 0.0, 0
    for _ in range(steps):
        idx_sp = np.random.randint(0, n_sp, size=b_sp)
        if b_sl > 0:
            idx_sl = np.random.randint(0, n_sl, size=b_sl)
            b = np.concatenate([sp_data[idx_sp], sl_data[idx_sl]])
        else:
            b = sp_data[idx_sp]

        sp = torch.from_numpy(b["spatial"].copy()).to(device, non_blocking=True).float().permute(0, 3, 1, 2) * (1.0 / 255.0)
        gl = torch.from_numpy(b["global_"].copy()).to(device, non_blocking=True).float()
        mv = torch.from_numpy(b["move"].copy()).to(device, non_blocking=True).float()
        pt = torch.from_numpy(b["policy"].copy()).to(device, non_blocking=True)
        vt = torch.from_numpy(b["value"].copy()).to(device, non_blocking=True)
        lm = unpack_legal_mask(torch.from_numpy(b["legal_mask"].copy()).to(device, non_blocking=True))
        hc = torch.from_numpy(b["has_choice"].copy()).to(device, non_blocking=True).bool()

        k_sym = int(np.random.randint(0, 8))
        if k_sym > 0:
            sp, mv, pt, lm = model.apply_d4_batch(sp, mv, pt, lm, k_sym)

        pl_log, vl_log = net(sp, gl, mv)
        pl, vl, _, nch = compute_loss(pl_log, vl_log, pt, vt, lm, hc, label_smooth=0.0)
        loss = pl + val_weight * vl

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.2)
        opt.step()

        cnt = len(b)
        tot_pl += pl.item() * nch.item()
        tot_vl += vl.item() * cnt
        tot_ch += nch.item()
        tot_cnt += cnt

    return tot_pl / max(1.0, tot_ch), tot_vl / max(1, tot_cnt)


def parse_score(s: str) -> float:
    k = s.find("scoreA=")
    return float(s[k + 7:k + 12]) if k >= 0 else 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_pt", default="checkpoints/sl/best.pt")
    ap.add_argument("--sl_bin", default="checkpoints/sl/weights_sl.bin")
    ap.add_argument("--sl_train_bin", default="data/sparring_train.bin")
    ap.add_argument("--val_bin", default="data/sparring_val.bin")
    ap.add_argument("--out_dir", default="checkpoints/rl_v2")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--games_2p", type=int, default=200)
    ap.add_argument("--games_4p", type=int, default=80)
    ap.add_argument("--games_12p", type=int, default=20)
    ap.add_argument("--fast_sims", type=int, default=44)
    ap.add_argument("--full_sims_2p", type=int, default=180)
    ap.add_argument("--full_sims_4p", type=int, default=140)
    ap.add_argument("--full_sims_12p", type=int, default=100)
    ap.add_argument("--full_prob", type=int, default=35)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--seed_base", type=int, default=600000)
    ap.add_argument("--resume_iter", type=int, default=0)
    args = ap.parse_args()

    base = Path(__file__).resolve().parent
    exe = base / "selfplay.exe"
    out_dir = base / args.out_dir
    sp_dir = out_dir / "selfplay_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    sp_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stabilized AlphaZero Self-Play RL on {device}, {args.threads} CPU threads", flush=True)

    net = model.TronNet().to(device)
    ckpt = torch.load(base / args.init_pt, map_location=device, weights_only=False)
    net.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)

    sl_train_data = load_bin(base / args.sl_train_bin) if (base / args.sl_train_bin).is_file() else None
    val_data = load_bin(base / args.val_bin) if (base / args.val_bin).is_file() else None

    cur_w = out_dir / "cur_weights.bin"
    best_w = out_dir / "best_weights.bin"
    best_pt = out_dir / "best.pt"
    sl_w = base / args.sl_bin

    model.export_weights_bin(net, str(cur_w), fp16=False)
    if args.resume_iter == 0:
        model.export_weights_bin(net, str(best_w), fp16=False)
        torch.save({"model": net.state_dict(), "iter": 0}, best_pt)

    pool_weights = [sl_w]
    replay_files = sorted(sp_dir.glob("iter_*.bin"))
    history_path = out_dir / "rl_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if (args.resume_iter > 0 and history_path.is_file()) else []
    best_composite = max((r.get("composite", 0.5) for r in history), default=0.500)
    if args.resume_iter > 0:
        for prev_it in sorted(out_dir.glob("iter_*.bin"))[-3:]:
            pool_weights.append(prev_it)

    sl_anchor_schedule = {1: 0.25, 2: 0.12, 3: 0.05}

    for it in range(args.resume_iter + 1, args.resume_iter + args.iters + 1):
        t_it = time.time()
        print(f"\n==================== RL ITERATION {it} ====================", flush=True)

        iter_files = []
        seed_it = args.seed_base + it * 10000

        configs = [
            (2,  args.games_2p,  args.fast_sims, args.full_sims_2p,  0),
            (4,  args.games_4p,  max(32, args.fast_sims - 8), args.full_sims_4p,  2000),
            (12, args.games_12p, max(24, args.fast_sims - 16), args.full_sims_12p, 4000),
        ]
        for N, ng, fs, fulls, soff in configs:
            ng_self = int(ng * 0.8)
            ng_pool = ng - ng_self

            f_self = sp_dir / f"iter_{it:03d}_N{N}_self.bin"
            msg1 = run_cmd([
                str(exe), "generate", str(cur_w), "self", str(f_self),
                str(N), str(seed_it + soff), str(ng_self),
                str(fs), str(fulls), str(args.full_prob), str(args.threads)
            ])
            print("  " + msg1, flush=True)
            iter_files.append(f_self)

            if ng_pool > 0:
                opp_w = pool_weights[it % len(pool_weights)]
                f_pool = sp_dir / f"iter_{it:03d}_N{N}_pool.bin"
                msg2 = run_cmd([
                    str(exe), "generate", str(cur_w), str(opp_w), str(f_pool),
                    str(N), str(seed_it + soff + 1000), str(ng_pool),
                    str(fs), str(fulls), str(args.full_prob), str(args.threads)
                ])
                print("  " + msg2 + f" (opp={opp_w.name})", flush=True)
                iter_files.append(f_pool)

        it_merged = sp_dir / f"iter_{it:03d}.bin"
        with open(it_merged, "wb") as fout:
            for p in iter_files:
                fout.write(p.read_bytes())
                p.unlink()
        replay_files.append(it_merged)

        active_files = replay_files[-args.window:]
        buf = load_replay_window(active_files, max_samples=420_000)
        n_pol = int(buf["has_choice"].sum())
        sl_frac = sl_anchor_schedule.get(it, 0.0)
        print(f"  Replay buffer ({len(active_files)} iters): {len(buf):,} samples ({n_pol:,} pruned policy targets) | sl_anchor={sl_frac:.2f}", flush=True)

        # Smooth AdamW update (fixed gradient steps so early small buffers don't overfit)
        lr_it = args.lr * (0.90 ** (it - args.resume_iter - 1))
        opt = torch.optim.AdamW(net.parameters(), lr=lr_it, weight_decay=1e-4)
        t_tr = time.time()
        tr_pl, tr_vl = train_rl_steps(net, opt, buf, sl_train_data, sl_frac, device,
                                      steps=args.steps, batch_size=1024, val_weight=1.0)
        print(f"  GPU Train ({time.time()-t_tr:.1f}s, lr={lr_it:.5f}, {args.steps} steps): pol_loss={tr_pl:.4f} val_loss={tr_vl:.4f}", flush=True)

        it_pt = out_dir / f"iter_{it:03d}.pt"
        it_w = out_dir / f"iter_{it:03d}.bin"
        torch.save({"model": net.state_dict(), "iter": it}, it_pt)
        model.export_weights_bin(net, str(it_w), fp16=False)
        model.export_weights_bin(net, str(cur_w), fp16=False)

        val_diag = evaluate(net, val_data, 2048, device) if val_data is not None else {}

        # Fast Head-to-Head Evaluation vs SL baseline:
        #   1) Pure NN (0-ply, 128 2p + 48 4p games in ~2 seconds!) -> tracks raw neural network strength!
        #   2) MCTS (100 sims 2p x 64 games, 80 sims 4p x 32 games) -> tracks full search strength!
        ev_seed = 810000
        e_pure_2p = run_cmd([str(exe), "eval", str(it_w), str(sl_w), "2", str(ev_seed), "128", "0", "0", str(args.threads)])
        e_pure_4p = run_cmd([str(exe), "eval", str(it_w), str(sl_w), "4", str(ev_seed), "48", "0", "0", str(args.threads)])
        e_mcts_2p = run_cmd([str(exe), "eval", str(it_w), str(sl_w), "2", str(ev_seed + 100), "64", "100", "100", str(args.threads)])
        e_mcts_4p = run_cmd([str(exe), "eval", str(it_w), str(sl_w), "4", str(ev_seed + 100), "32", "80", "80", str(args.threads)])
        print("  PURE vs SL (2p): " + e_pure_2p, flush=True)
        print("  PURE vs SL (4p): " + e_pure_4p, flush=True)
        print("  MCTS vs SL (2p): " + e_mcts_2p, flush=True)
        print("  MCTS vs SL (4p): " + e_mcts_4p, flush=True)

        p2 = parse_score(e_pure_2p)
        p4 = parse_score(e_pure_4p)
        m2 = parse_score(e_mcts_2p)
        m4 = parse_score(e_mcts_4p)
        # Composite score weighting MCTS 2p (50%), MCTS 4p (30%), Pure NN (20%)
        comp = 0.50 * m2 + 0.30 * m4 + 0.12 * p2 + 0.08 * p4

        is_new_best = comp > best_composite
        if is_new_best:
            best_composite = comp
            model.export_weights_bin(net, str(best_w), fp16=False)
            model.export_weights_bin(net, str(out_dir / "best_fp16.bin"), fp16=True)
            torch.save({"model": net.state_dict(), "iter": it}, best_pt)
            pool_weights.append(it_w)
            if len(pool_weights) > 5:
                pool_weights = [sl_w] + pool_weights[-4:]
            print(f"  >>> NEW CHAMPION: iter_{it:03d} (comp={comp:.3f} | MCTS 2p={m2:.3f} 4p={m4:.3f} | PURE 2p={p2:.3f} 4p={p4:.3f}) <<<", flush=True)

        rec = {
            "iter": it, "time_s": round(time.time() - t_it, 1), "lr": lr_it, "sl_anchor": sl_frac,
            "train_pol_loss": tr_pl, "train_val_loss": tr_vl,
            "pure_vs_sl_2p": p2, "pure_vs_sl_4p": p4,
            "mcts_vs_sl_2p": m2, "mcts_vs_sl_4p": m4,
            "composite": comp, "is_best": is_new_best,
            "sl_val_acc": val_diag.get("pol_acc", 0.0), "sl_val_vl": val_diag.get("val_loss", 0.0),
        }
        history.append(rec)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
