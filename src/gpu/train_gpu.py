"""train_gpu.py — End-to-End Distillation + GPU-Batched AlphaZero RL Pipeline for TronZero-GPU (TronNet-XL, 2.35M params).

Stages:
  1. Distill from TronZero-v3.1 (+530.7) AVX-512 teacher (collect_v31_teacher.exe -> 21x21x22 dual-scale SampleXL)
  2. Train TronNet-XL on RTX 5080 (BF16 mixed precision + 8x D4 symmetry augmentation)
  3. Launch gpu_server.py (RTX 5080 BF16 CUDA Graphs) and run 8 iterations of GPU-Batched AlphaZero Self-Play RL
     with live hot-reload & direct head-to-head tracking vs TronZero-v3.1 across 2p, 4p, and 12p!
  4. Build BN-recalibrated SWA weights and select champion.
"""
import argparse
import json
import mmap
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NN_DIR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(NN_DIR))
import model_xl
import gpu_server

SAMPLE_DTYPE = model_xl.SAMPLE_XL_DTYPE


def run_cmd(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return r.stdout.strip()


def trigger_server_reload(shm_name: str, new_pt: Path):
    shm = mmap.mmap(-1, gpu_server.TOTAL_SHM_SIZE, tagname=shm_name, access=mmap.ACCESS_WRITE)
    buf = memoryview(shm)
    hdr = np.frombuffer(buf[:64], dtype=np.int32)
    old_gen = int(hdr[7])
    pbytes = str(new_pt.resolve()).encode("utf-8") + b"\x00"
    buf[64:64 + len(pbytes)] = pbytes
    hdr[5] = 1
    while int(hdr[7]) == old_gen or int(hdr[4]) != 1:
        time.sleep(0.05)
    del hdr, buf
    shm.close()


def trigger_server_shutdown(shm_name: str):
    try:
        shm = mmap.mmap(-1, gpu_server.TOTAL_SHM_SIZE, tagname=shm_name, access=mmap.ACCESS_WRITE)
        buf = memoryview(shm)
        hdr = np.frombuffer(buf[:64], dtype=np.int32)
        hdr[6] = 1
        del hdr, buf
        shm.close()
    except Exception:
        pass


def wait_server_ready(shm_name: str, timeout_s: float = 45.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            shm = mmap.mmap(-1, gpu_server.TOTAL_SHM_SIZE, tagname=shm_name, access=mmap.ACCESS_READ)
            buf = memoryview(shm)
            hdr = np.frombuffer(buf[:64], dtype=np.int32)
            ok = (int(hdr[0]) == gpu_server.MAGIC and int(hdr[4]) == 1)
            del hdr, buf
            shm.close()
            if ok:
                return True
        except Exception:
            pass
        time.sleep(0.2)
    return False


def train_steps_xl(net, opt, data, device, steps=500, batch_size=512, val_weight=1.0, anchor_data=None, anchor_frac=0.0):
    net.train()
    n = len(data)
    na = len(anchor_data) if anchor_data is not None else 0
    tot_pl, tot_vl, tot_ch, tot_cnt = 0.0, 0.0, 0.0, 0
    for _ in range(steps):
        if anchor_data is not None and anchor_frac > 0.0 and na > 0:
            ba = int(batch_size * anchor_frac)
            bm = batch_size - ba
            b1 = data[np.random.randint(0, n, size=bm)]
            b2 = anchor_data[np.random.randint(0, na, size=ba)]
            b = np.concatenate([b1, b2])
        else:
            b = data[np.random.randint(0, n, size=batch_size)]

        sp = torch.from_numpy(b["spatial"].copy()).to(device, non_blocking=True).float().permute(0, 3, 1, 2) * (1.0 / 255.0)
        gl = torch.from_numpy(b["global_"].copy()).to(device, non_blocking=True).float()
        mv = torch.from_numpy(b["move"].copy()).to(device, non_blocking=True).float()
        pt = torch.from_numpy(b["policy"].copy()).to(device, non_blocking=True)
        vt = torch.from_numpy(b["value"].copy()).to(device, non_blocking=True)
        lm = model_xl.unpack_legal_mask(torch.from_numpy(b["legal_mask"].copy()).to(device, non_blocking=True))
        hc = torch.from_numpy(b["has_choice"].copy()).to(device, non_blocking=True).bool()

        k_sym = int(np.random.randint(0, 8))
        if k_sym > 0:
            sp, mv, pt, lm = model_xl.apply_d4_batch(sp, mv, pt, lm, k_sym)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pl_log, vl_log = net(sp, gl, mv)
            pl, vl, nch = model_xl.compute_loss_xl(pl_log.float(), vl_log.float(), pt, vt, lm, hc)
            loss = pl + val_weight * vl

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()

        cnt = len(b)
        tot_pl += pl.item() * nch.item()
        tot_vl += vl.item() * cnt
        tot_ch += nch.item()
        tot_cnt += cnt

    return tot_pl / max(1.0, tot_ch), tot_vl / max(1, tot_cnt)


@torch.no_grad()
def eval_val_set(net, val_data, device, batch_size=512):
    net.eval()
    tot_pl, tot_vl, tot_acc, tot_ch, tot_cnt = 0.0, 0.0, 0.0, 0.0, 0
    for i in range(0, len(val_data), batch_size):
        b = val_data[i:i + batch_size]
        sp = torch.from_numpy(b["spatial"].copy()).to(device).float().permute(0, 3, 1, 2) * (1.0 / 255.0)
        gl = torch.from_numpy(b["global_"].copy()).to(device).float()
        mv = torch.from_numpy(b["move"].copy()).to(device).float()
        pt = torch.from_numpy(b["policy"].copy()).to(device)
        vt = torch.from_numpy(b["value"].copy()).to(device)
        lm = model_xl.unpack_legal_mask(torch.from_numpy(b["legal_mask"].copy()).to(device))
        hc = torch.from_numpy(b["has_choice"].copy()).to(device).bool()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pl_log, vl_log = net(sp, gl, mv)
            pl, vl, nch = model_xl.compute_loss_xl(pl_log.float(), vl_log.float(), pt, vt, lm, hc)
        masked = pl_log.float().masked_fill(~lm, -1e9)
        acc = ((masked.argmax(1) == pt.argmax(1)) & hc).float().sum().item()
        cnt = len(b)
        tot_pl += pl.item() * nch.item()
        tot_vl += vl.item() * cnt
        tot_acc += acc
        tot_ch += nch.item()
        tot_cnt += cnt
    return tot_pl / max(1.0, tot_ch), tot_vl / max(1, tot_cnt), tot_acc / max(1.0, tot_ch)


def load_replay_window(files, max_samples=260_000):
    arrays = []
    tot = 0
    for p in reversed(files):
        if not p.is_file() or p.stat().st_size == 0:
            continue
        arr = np.fromfile(p, dtype=SAMPLE_DTYPE)
        arrays.append(arr)
        tot += len(arr)
        if tot >= max_samples:
            break
    merged = np.concatenate(arrays)
    if len(merged) > max_samples:
        idx = np.random.choice(len(merged), size=max_samples, replace=False)
        merged = merged[idx]
    return merged


def parse_score(s: str) -> float:
    k = s.find("scoreA=")
    return float(s[k + 7:k + 13]) if k >= 0 else 0.5


def make_swa_xl(ckpt_paths, cal_data, out_pt: Path, device):
    states = []
    for p in ckpt_paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        states.append(ck["model"] if "model" in ck else ck)
    avg = {}
    for k in states[0].keys():
        if states[0][k].is_floating_point():
            avg[k] = sum(s[k].float() for s in states) / len(states)
        else:
            avg[k] = states[-1][k].clone()
    net = model_xl.TronNetXL().to(device)
    net.load_state_dict(avg)
    net.train()
    n = len(cal_data)
    with torch.no_grad():
        for _ in range(80):
            b = cal_data[np.random.randint(0, n, size=512)]
            sp = torch.from_numpy(b["spatial"].copy()).to(device).float().permute(0, 3, 1, 2) * (1.0 / 255.0)
            gl = torch.from_numpy(b["global_"].copy()).to(device).float()
            mv = torch.from_numpy(b["move"].copy()).to(device).float()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                net(sp, gl, mv)
    net.eval()
    torch.save({"model": net.state_dict(), "sources": [p.name for p in ckpt_paths]}, out_pt)
    print(f"[SWA] Saved BN-recalibrated {out_pt.name} from {[p.name for p in ckpt_paths]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v31_bin", default="weights/rl_v3_swa_9_14.bin")
    ap.add_argument("--out_dir", default="checkpoints/rl_gpu")
    ap.add_argument("--shm_name", default=r"Local\TronZeroGPU_v1")
    ap.add_argument("--rl_iters", type=int, default=8)
    ap.add_argument("--cpu_threads", type=int, default=16)
    ap.add_argument("--gpu_threads", type=int, default=12)
    ap.add_argument("--skip_collect", action="store_true")
    ap.add_argument("--skip_distill", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    data_dir = out_dir / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    teacher_exe = HERE / "collect_v31_teacher.exe"
    sp_exe = HERE / "selfplay_gpu.exe"
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    # =========================================================================
    # STAGE 1: Collect High-Quality Distillation Data from TronZero-v3.1 (+530.7)
    # =========================================================================
    distill_files = [
        data_dir / "distill_N2.bin",
        data_dir / "distill_N4.bin",
        data_dir / "distill_N12.bin",
    ]
    if not args.skip_collect:
        print("\n================ STAGE 1A: COLLECTING TRONZERO-v3.1 TEACHER DATA ================", flush=True)
        for N, ng, fs, fulls, fpct, fpath, seed0 in [
            (2,  800, 48, 220, 45, distill_files[0], 2100000),
            (4,  480, 40, 180, 45, distill_files[1], 2200000),
            (12, 160, 32, 140, 45, distill_files[2], 2300000),
        ]:
            msg = run_cmd([
                str(teacher_exe), args.v31_bin, str(fpath),
                str(N), str(seed0), str(ng), str(fs), str(fulls), str(fpct), str(args.cpu_threads)
            ])
            print("  " + msg, flush=True)

    # Load distillation dataset (keep up to 240K balanced samples in RAM; split 12K val)
    parts = [np.fromfile(p, dtype=SAMPLE_DTYPE) for p in distill_files if p.is_file() and p.stat().st_size > 0]
    all_distill = np.concatenate(parts)
    perm = np.random.RandomState(42).permutation(len(all_distill))
    all_distill = all_distill[perm]
    val_data = all_distill[:12000].copy()
    tr_data = all_distill[12000:].copy()
    del parts, all_distill
    print(f"Loaded distillation dataset: train={len(tr_data):,}, val={len(val_data):,} ({tr_data.nbytes/1e9:.2f} GB)", flush=True)

    net = model_xl.TronNetXL().to(device)
    nparams = sum(p.numel() for p in net.parameters())
    print(f"TronNetXL initialized on {torch.cuda.get_device_name(0)}: {nparams:,} params ({nparams/57074:.1f}x v3.1)", flush=True)

    distill_pt = out_dir / "distill_best.pt"
    if not args.skip_distill:
        print("\n================ STAGE 1B: TRAINING TRONNET-XL (DISTILLATION) ================", flush=True)
        epochs = 14
        steps_per_ep = max(300, len(tr_data) // 512)
        opt = torch.optim.AdamW(net.parameters(), lr=1.6e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.2e-4)
        best_vl = 1e9
        t_s1 = time.time()
        for ep in range(1, epochs + 1):
            t0 = time.time()
            tpl, tvl = train_steps_xl(net, opt, tr_data, device, steps=steps_per_ep, batch_size=512, val_weight=1.0)
            vpl, vvl, vacc = eval_val_set(net, val_data, device)
            sched.step()
            tot_v = vpl + vvl
            star = ""
            if tot_v < best_vl:
                best_vl = tot_v
                torch.save({"model": net.state_dict(), "epoch": ep, "val_pol": vpl, "val_val": vvl, "val_acc": vacc}, distill_pt)
                star = " *BEST*"
            print(f"  Ep {ep:2d}/{epochs} ({time.time()-t0:4.1f}s) lr={opt.param_groups[0]['lr']:.5f} | "
                  f"tr_pol={tpl:.4f} tr_val={tvl:.4f} | val_pol={vpl:.4f} val_val={vvl:.4f} acc={vacc*100:.2f}%{star}", flush=True)
        print(f"Stage 1 Distillation done in {time.time()-t_s1:.1f}s!", flush=True)

    ck = torch.load(distill_pt, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"])
    cur_pt = out_dir / "cur.pt"
    torch.save({"model": net.state_dict(), "iter": 0}, cur_pt)

    # =========================================================================
    # STAGE 2: GPU-Batched AlphaZero Self-Play RL on RTX 5080
    # =========================================================================
    print("\n================ STAGE 2: LAUNCHING RTX 5080 GPU SERVER & RL LOOP ================", flush=True)
    srv_log = open(out_dir / "gpu_server.log", "w", encoding="utf-8")
    srv_proc = subprocess.Popen(
        [sys.executable, str(HERE / "gpu_server.py"), "--weights", str(cur_pt), "--shm_name", args.shm_name],
        stdout=srv_log, stderr=subprocess.STDOUT
    )
    try:
        if not wait_server_ready(args.shm_name, timeout_s=60.0):
            raise RuntimeError("gpu_server.py failed to start!")
        print("GPU server online! Running baseline eval (Distill TronNetXL vs v3.1)...", flush=True)

        ev_seed = 2650000
        def eval_all_vs_v31(tag):
            e0 = run_cmd([str(sp_exe), "eval_vs_v31", args.shm_name, args.v31_bin, "2",  str(ev_seed),       "120", "0",   "0",   "1",  str(args.gpu_threads)])
            e2 = run_cmd([str(sp_exe), "eval_vs_v31", args.shm_name, args.v31_bin, "2",  str(ev_seed + 200), "60",  "240", "240", "16", str(args.gpu_threads)])
            e4 = run_cmd([str(sp_exe), "eval_vs_v31", args.shm_name, args.v31_bin, "4",  str(ev_seed + 400), "36",  "180", "180", "16", str(args.gpu_threads)])
            e12= run_cmd([str(sp_exe), "eval_vs_v31", args.shm_name, args.v31_bin, "12", str(ev_seed + 600), "20",  "128", "128", "16", str(args.gpu_threads)])
            print(f"  [{tag}] PURE 2p vs v3.1: {e0}", flush=True)
            print(f"  [{tag}] MCTS 2p vs v3.1: {e2}", flush=True)
            print(f"  [{tag}] MCTS 4p vs v3.1: {e4}", flush=True)
            print(f"  [{tag}] MCTS 12p vs v3.1:{e12}", flush=True)
            p2, m2, m4, m12 = parse_score(e0), parse_score(e2), parse_score(e4), parse_score(e12)
            comp = 0.45 * m2 + 0.30 * m4 + 0.20 * m12 + 0.05 * p2
            return p2, m2, m4, m12, comp

        history = []
        p2, m2, m4, m12, best_comp = eval_all_vs_v31("iter_000_distill")
        history.append({"iter": 0, "pure2": p2, "m2": m2, "m4": m4, "m12": m12, "comp": best_comp})
        best_pt = out_dir / "best.pt"
        torch.save({"model": net.state_dict(), "iter": 0, "comp": best_comp}, best_pt)

        replay_files = []
        for it in range(1, args.rl_iters + 1):
            t_it = time.time()
            print(f"\n==================== TRONZERO-GPU RL ITERATION {it}/{args.rl_iters} ====================", flush=True)
            seed_it = 3000000 + it * 10000
            iter_parts = []
            for N, ng, fs, fulls, fpct, soff in [
                (2,  160, 64, 288, 35, 0),
                (4,   96, 56, 224, 35, 2000),
                (12,  40, 48, 176, 35, 4000),
            ]:
                fp = data_dir / f"rl_it{it:02d}_N{N}.bin"
                msg = run_cmd([
                    str(sp_exe), "generate", args.shm_name, str(fp),
                    str(N), str(seed_it + soff), str(ng), str(fs), str(fulls), str(fpct), "16", str(args.gpu_threads)
                ])
                print("  " + msg, flush=True)
                iter_parts.append(fp)

            it_merged = data_dir / f"rl_iter_{it:03d}.bin"
            with open(it_merged, "wb") as fout:
                for p in iter_parts:
                    fout.write(p.read_bytes())
                    p.unlink()
            replay_files.append(it_merged)

            buf = load_replay_window(replay_files[-5:], max_samples=260_000)
            a_frac = 0.20 if it == 1 else (0.10 if it == 2 else 0.0)
            lr_it = 2.2e-4 * (0.88 ** (it - 1))
            opt = torch.optim.AdamW(net.parameters(), lr=lr_it, weight_decay=1e-4)
            t_tr = time.time()
            tpl, tvl = train_steps_xl(
                net, opt, buf, device, steps=450, batch_size=512, val_weight=1.0,
                anchor_data=tr_data if a_frac > 0 else None, anchor_frac=a_frac
            )
            print(f"  GPU Train ({time.time()-t_tr:.1f}s, buf={len(buf):,}, anchor={a_frac:.0%}, lr={lr_it:.5f}): "
                  f"pol={tpl:.4f} val={tvl:.4f}", flush=True)

            it_pt = out_dir / f"iter_{it:03d}.pt"
            torch.save({"model": net.state_dict(), "iter": it}, it_pt)
            torch.save({"model": net.state_dict(), "iter": it}, cur_pt)

            trigger_server_reload(args.shm_name, cur_pt)
            p2, m2, m4, m12, comp = eval_all_vs_v31(f"iter_{it:03d}")
            is_best = comp > best_comp
            if is_best:
                best_comp = comp
                torch.save({"model": net.state_dict(), "iter": it, "comp": comp}, best_pt)
                print(f"  >>> NEW GPU CHAMPION: iter_{it:03d} (comp={comp:.4f} | 2p={m2:.3f} 4p={m4:.3f} 12p={m12:.3f} | pure={p2:.3f}) <<<", flush=True)

            history.append({
                "iter": it, "time_s": round(time.time() - t_it, 1), "lr": lr_it,
                "train_pol": tpl, "train_val": tvl,
                "pure2": p2, "m2": m2, "m4": m4, "m12": m12, "comp": comp, "is_best": is_best,
            })
            (out_dir / "rl_gpu_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        # Build BN-recalibrated SWA from last 4 iterations AND top-4 iterations by comp!
        print("\n================ STAGE 3: BN-RECALIBRATED SWA & FINAL SHOOTOUT ================", flush=True)
        cal_buf = load_replay_window(replay_files[-3:], max_samples=120_000)
        last4 = [out_dir / f"iter_{i:03d}.pt" for i in range(max(1, args.rl_iters - 3), args.rl_iters + 1)]
        top4_iters = sorted([h for h in history if h["iter"] >= 1], key=lambda x: x["comp"], reverse=True)[:4]
        top4 = [out_dir / f"iter_{h['iter']:03d}.pt" for h in top4_iters]

        swa_last4_pt = out_dir / "swa_last4.pt"
        swa_top4_pt = out_dir / "swa_top4.pt"
        make_swa_xl(last4, cal_buf, swa_last4_pt, device)
        make_swa_xl(top4, cal_buf, swa_top4_pt, device)

        best_final = (best_comp, best_pt)
        for name, pt in [("swa_last4", swa_last4_pt), ("swa_top4", swa_top4_pt)]:
            trigger_server_reload(args.shm_name, pt)
            p2, m2, m4, m12, comp = eval_all_vs_v31(name)
            if comp > best_final[0]:
                best_final = (comp, pt)
        champ_pt = out_dir / "champion_gpu.pt"
        torch.save(torch.load(best_final[1], map_location="cpu", weights_only=False), champ_pt)
        print(f"\n>>> FINAL TRONZERO-GPU CHAMPION: {best_final[1].name} (comp={best_final[0]:.4f}) -> saved to {champ_pt} <<<", flush=True)
    finally:
        trigger_server_shutdown(args.shm_name)
        try:
            srv_proc.wait(timeout=10)
        except Exception:
            srv_proc.kill()
        srv_log.close()


if __name__ == "__main__":
    main()
