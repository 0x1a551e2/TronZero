"""train_rl_2010.py — AVX-512 AlphaZero Self-Play RL specialized for the 2010 Google AI Challenge rule (head-on = both die / draw).

Warm-starts from the strong TronZero RL checkpoint (iter_013) onto the exact 2010 symmetric feature & step_2010 engine,
then runs 12 iterations of deep 16-thread AVX-512 SM-MCTS self-play RL (~320 full sims in 1v1!) to master:
  - Symmetric tie-Voronoi territory battles (no turn-rotating priority!)
  - Draw-swindle hunting when behind (turning 0.0 losses into 0.5 mutual head-on draws!)
  - Draw-avoidance when ahead (converting 1v1 leads cleanly without allowing head-on draws!)
  - Multi-player mutual-crash avoidance (4p & 12p)
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NN_DIR = HERE.parent
sys.path.insert(0, str(NN_DIR))

import model
from train_sl import SAMPLE_DTYPE, unpack_legal_mask, compute_loss


def run_cmd(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return r.stdout.strip()


def load_replay_window(files, max_samples=450_000):
    arrays = []
    for p in reversed(files):
        if not p.is_file() or p.stat().st_size == 0:
            continue
        arr = np.fromfile(p, dtype=SAMPLE_DTYPE)
        arrays.append(arr)
        if sum(len(a) for a in arrays) >= max_samples:
            break
    merged = np.concatenate(arrays)
    if len(merged) > max_samples:
        idx = np.random.choice(len(merged), size=max_samples, replace=False)
        merged = merged[idx]
    return merged


def train_steps(net, opt, data, device, steps=450, batch_size=1024, val_weight=1.0):
    net.train()
    n = len(data)
    tot_pl, tot_vl, tot_ch, tot_cnt = 0.0, 0.0, 0.0, 0
    for _ in range(steps):
        idx = np.random.randint(0, n, size=batch_size)
        b = data[idx]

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
    ap.add_argument("--init_pt", default=str(NN_DIR / "checkpoints/rl_v2/iter_013.pt"))
    ap.add_argument("--out_dir", default=str(NN_DIR / "checkpoints/rl_2010"))
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--games_2p", type=int, default=260)
    ap.add_argument("--games_4p", type=int, default=72)
    ap.add_argument("--games_12p", type=int, default=16)
    ap.add_argument("--fast_sims", type=int, default=64)
    ap.add_argument("--full_sims_2p", type=int, default=320)
    ap.add_argument("--full_sims_4p", type=int, default=220)
    ap.add_argument("--full_sims_12p", type=int, default=140)
    ap.add_argument("--full_prob", type=int, default=35)
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--seed_base", type=int, default=750000)
    args = ap.parse_args()

    exe = HERE / "selfplay_2010.exe"
    out_dir = Path(args.out_dir)
    sp_dir = out_dir / "selfplay_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    sp_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"TronZero-2010 AVX-512 AlphaZero Self-Play RL on {device}, {args.threads} CPU threads", flush=True)

    net = model.TronNet().to(device)
    ckpt = torch.load(args.init_pt, map_location=device, weights_only=False)
    net.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)

    init_w = out_dir / "init_weights.bin"
    cur_w = out_dir / "cur_weights.bin"
    best_w = out_dir / "best_weights.bin"
    best_pt = out_dir / "best.pt"

    model.export_weights_bin(net, str(init_w), fp16=False)
    model.export_weights_bin(net, str(cur_w), fp16=False)
    model.export_weights_bin(net, str(best_w), fp16=False)
    torch.save({"model": net.state_dict(), "iter": 0, "rule": "2010"}, best_pt)

    pool_weights = [init_w]
    replay_files = []
    history = []
    best_comp = 0.500

    for it in range(1, args.iters + 1):
        t_it = time.time()
        print(f"\n==================== 2010-RULE RL ITERATION {it}/{args.iters} ====================", flush=True)

        iter_files = []
        seed_it = args.seed_base + it * 10000

        configs = [
            (2,  args.games_2p,  args.fast_sims, args.full_sims_2p, 0),
            (4,  args.games_4p,  max(44, args.fast_sims - 16), args.full_sims_4p, 2000),
            (12, args.games_12p, max(32, args.fast_sims - 28), args.full_sims_12p, 4000),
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
        buf = load_replay_window(active_files, max_samples=450_000)
        n_pol = int(buf["has_choice"].sum())
        print(f"  Replay buffer ({len(active_files)} iters): {len(buf):,} samples ({n_pol:,} pruned policy targets)", flush=True)

        # Gentle step count on iter 1 (small buffer), full steps on iter 2+
        steps_it = 250 if it == 1 else (350 if it == 2 else args.steps)
        lr_it = args.lr * (0.91 ** (it - 1))
        opt = torch.optim.AdamW(net.parameters(), lr=lr_it, weight_decay=1e-4)
        t_tr = time.time()
        tr_pl, tr_vl = train_steps(net, opt, buf, device, steps=steps_it, batch_size=1024, val_weight=1.0)
        print(f"  GPU Train ({time.time()-t_tr:.1f}s, lr={lr_it:.5f}, {steps_it} steps): pol_loss={tr_pl:.4f} val_loss={tr_vl:.4f}", flush=True)

        it_pt = out_dir / f"iter_{it:03d}.pt"
        it_w = out_dir / f"iter_{it:03d}.bin"
        torch.save({"model": net.state_dict(), "iter": it, "rule": "2010"}, it_pt)
        model.export_weights_bin(net, str(it_w), fp16=False)
        model.export_weights_bin(net, str(cur_w), fp16=False)

        # Fast 16-thread AVX-512 Eval vs warm-start init_w under TRUE 2010 rules!
        ev_seed = 930000
        e_p2 = run_cmd([str(exe), "eval", str(it_w), str(init_w), "2", str(ev_seed), "160", "0", "0", str(args.threads)])
        e_p4 = run_cmd([str(exe), "eval", str(it_w), str(init_w), "4", str(ev_seed), "48", "0", "0", str(args.threads)])
        e_m2 = run_cmd([str(exe), "eval", str(it_w), str(init_w), "2", str(ev_seed + 200), "80", "160", "160", str(args.threads)])
        e_m4 = run_cmd([str(exe), "eval", str(it_w), str(init_w), "4", str(ev_seed + 200), "32", "120", "120", str(args.threads)])
        print("  PURE vs INIT (2p 2010): " + e_p2, flush=True)
        print("  PURE vs INIT (4p 2010): " + e_p4, flush=True)
        print("  MCTS vs INIT (2p 2010): " + e_m2, flush=True)
        print("  MCTS vs INIT (4p 2010): " + e_m4, flush=True)

        p2, p4, m2, m4 = parse_score(e_p2), parse_score(e_p4), parse_score(e_m2), parse_score(e_m4)
        # Weight 1v1 heavily (60% MCTS 2p + 20% MCTS 4p + 15% Pure 2p + 5% Pure 4p)
        comp = 0.60 * m2 + 0.20 * m4 + 0.15 * p2 + 0.05 * p4
        is_best = comp > best_comp
        if is_best:
            best_comp = comp
            model.export_weights_bin(net, str(best_w), fp16=False)
            model.export_weights_bin(net, str(out_dir / "best_fp16.bin"), fp16=True)
            torch.save({"model": net.state_dict(), "iter": it, "rule": "2010"}, best_pt)
            pool_weights.append(it_w)
            if len(pool_weights) > 5:
                pool_weights = [init_w] + pool_weights[-4:]
            print(f"  >>> NEW 2010 CHAMPION: iter_{it:03d} (comp={comp:.3f} | MCTS 2p={m2:.3f} 4p={m4:.3f} | PURE 2p={p2:.3f} 4p={p4:.3f}) <<<", flush=True)

        rec = {
            "iter": it, "time_s": round(time.time() - t_it, 1), "lr": lr_it,
            "train_pol_loss": tr_pl, "train_val_loss": tr_vl,
            "pure_vs_init_2p": p2, "pure_vs_init_4p": p4,
            "mcts_vs_init_2p": m2, "mcts_vs_init_4p": m4,
            "composite": comp, "is_best": is_best,
        }
        history.append(rec)
        (out_dir / "rl_2010_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
