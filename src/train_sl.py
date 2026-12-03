"""train_sl.py — Supervised Learning of TronNet on sparring_hard dataset (PyTorch CUDA).

Trains until train/val policy & value losses stabilize, logs per-epoch metrics across 1v1 / 4p / 12p,
and exports folded float32 & float16 weights for C++ inference and self-play.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import model

SAMPLE_DTYPE = np.dtype([
    ("spatial", np.uint8, (model.PATCH, model.PATCH, model.C_IN)),
    ("global_", np.float16, (model.G_DIM,)),
    ("move", np.float16, (4, model.M_DIM)),
    ("policy", np.float32, (4,)),
    ("value", np.float32),
    ("legal_mask", np.uint8),
    ("mode_n", np.uint8),
    ("has_choice", np.uint8),
    ("pad", np.uint8),
], align=False)
assert SAMPLE_DTYPE.itemsize == 2534


def load_bin(path: Path):
    raw = np.fromfile(path, dtype=SAMPLE_DTYPE)
    print(f"Loaded {path.name}: {len(raw):,} samples "
          f"(2p: {(raw['mode_n']==2).sum():,}, 4p: {(raw['mode_n']==4).sum():,}, 12p: {(raw['mode_n']==12).sum():,})",
          flush=True)
    return raw


def unpack_legal_mask(lm_u8: torch.Tensor) -> torch.Tensor:
    # (B,) uint8 -> (B, 4) bool
    shifts = torch.arange(4, device=lm_u8.device, dtype=torch.uint8)
    return ((lm_u8.unsqueeze(1) >> shifts) & 1).bool()


def compute_loss(pol_logits, val_logit, pol_tgt, val_tgt, legal_mask, has_choice, label_smooth=0.015):
    # Value BCE loss on ALL samples
    val_loss = F.binary_cross_entropy_with_logits(val_logit, val_tgt)

    # Policy CE loss on samples with >= 2 legal moves
    masked_logits = pol_logits.masked_fill(~legal_mask, -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)

    if label_smooth > 0.0:
        n_leg = legal_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        uni = legal_mask.float() / n_leg
        tgt = (1.0 - label_smooth) * pol_tgt + label_smooth * uni
    else:
        tgt = pol_tgt

    # Zero out illegal entries before multiplying so 0 * (-1e9) never becomes NaN
    per_sample_ce = -(tgt * log_probs.masked_fill(~legal_mask, 0.0)).sum(dim=-1)
    choice_f = has_choice.float()
    pol_loss = (per_sample_ce * choice_f).sum() / choice_f.sum().clamp(min=1.0)

    # Top-1 accuracy on multi-choice samples
    pred = masked_logits.argmax(dim=-1)
    target_top = pol_tgt.argmax(dim=-1)
    correct = ((pred == target_top) & has_choice).float().sum()
    n_choice = choice_f.sum()
    return pol_loss, val_loss, correct, n_choice


@torch.no_grad()
def evaluate(net, data, batch_size, device):
    net.eval()
    N = len(data)
    tot_pl, tot_vl, tot_corr, tot_ch, tot_mae = 0.0, 0.0, 0.0, 0.0, 0.0
    by_mode = {m: [0.0, 0.0, 0.0, 0.0, 0] for m in (2, 4, 12)}  # pl*ch, corr, ch, vl*cnt, cnt

    for s in range(0, N, batch_size):
        b = data[s:s + batch_size]
        sp = torch.from_numpy(b["spatial"].copy()).to(device, non_blocking=True).float().permute(0, 3, 1, 2) * (1.0 / 255.0)
        gl = torch.from_numpy(b["global_"].copy()).to(device, non_blocking=True).float()
        mv = torch.from_numpy(b["move"].copy()).to(device, non_blocking=True).float()
        pt = torch.from_numpy(b["policy"].copy()).to(device, non_blocking=True)
        vt = torch.from_numpy(b["value"].copy()).to(device, non_blocking=True)
        lm = unpack_legal_mask(torch.from_numpy(b["legal_mask"].copy()).to(device, non_blocking=True))
        hc = torch.from_numpy(b["has_choice"].copy()).to(device, non_blocking=True).bool()
        mn = b["mode_n"]

        pl_log, vl_log = net(sp, gl, mv)
        pl, vl, corr, nch = compute_loss(pl_log, vl_log, pt, vt, lm, hc, label_smooth=0.0)
        cnt = len(b)
        tot_pl += pl.item() * nch.item()
        tot_vl += vl.item() * cnt
        tot_corr += corr.item()
        tot_ch += nch.item()
        tot_mae += (torch.sigmoid(vl_log) - vt).abs().sum().item()

        # Per-mode breakdown
        for m in (2, 4, 12):
            idx = (mn == m)
            if not idx.any():
                continue
            it = torch.from_numpy(idx).to(device)
            pl_m, vl_m, c_m, nc_m = compute_loss(pl_log[it], vl_log[it], pt[it], vt[it], lm[it], hc[it], label_smooth=0.0)
            bm = by_mode[m]
            bm[0] += pl_m.item() * nc_m.item()
            bm[1] += c_m.item()
            bm[2] += nc_m.item()
            bm[3] += vl_m.item() * int(idx.sum())
            bm[4] += int(idx.sum())

    res = {
        "pol_loss": tot_pl / max(1.0, tot_ch),
        "pol_acc": tot_corr / max(1.0, tot_ch),
        "val_loss": tot_vl / max(1, N),
        "val_mae": tot_mae / max(1, N),
        "modes": {},
    }
    for m, (pl_s, c_s, ch_s, vl_s, cnt) in by_mode.items():
        if cnt > 0:
            res["modes"][m] = {
                "pol_loss": pl_s / max(1.0, ch_s),
                "pol_acc": c_s / max(1.0, ch_s),
                "val_loss": vl_s / cnt,
            }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/sparring_train.bin")
    ap.add_argument("--val", default="data/sparring_val.bin")
    ap.add_argument("--out_dir", default="checkpoints/sl")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min_lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--val_weight", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=6)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training TronNet on {device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'})", flush=True)

    train_data = load_bin(Path(args.train))
    val_data = load_bin(Path(args.val))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    np.random.seed(42)
    net = model.TronNet().to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"TronNet parameters: {n_params:,}", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.min_lr)

    N = len(train_data)
    best_total = 1e9
    no_improve = 0
    history = []

    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        net.train()
        perm = np.random.permutation(N)
        ep_pl, ep_vl, ep_corr, ep_ch, ep_cnt = 0.0, 0.0, 0.0, 0.0, 0
        t0 = time.time()

        for s in range(0, N, args.batch_size):
            idx = perm[s:s + args.batch_size]
            b = train_data[idx]

            sp = torch.from_numpy(b["spatial"].copy()).to(device, non_blocking=True).float().permute(0, 3, 1, 2) * (1.0 / 255.0)
            gl = torch.from_numpy(b["global_"].copy()).to(device, non_blocking=True).float()
            mv = torch.from_numpy(b["move"].copy()).to(device, non_blocking=True).float()
            pt = torch.from_numpy(b["policy"].copy()).to(device, non_blocking=True)
            vt = torch.from_numpy(b["value"].copy()).to(device, non_blocking=True)
            lm = unpack_legal_mask(torch.from_numpy(b["legal_mask"].copy()).to(device, non_blocking=True))
            hc = torch.from_numpy(b["has_choice"].copy()).to(device, non_blocking=True).bool()

            # Random D4 dihedral augmentation (8x exact geometric symmetry!)
            k_sym = int(np.random.randint(0, 8))
            if k_sym > 0:
                sp, mv, pt, lm = model.apply_d4_batch(sp, mv, pt, lm, k_sym)

            pl_log, vl_log = net(sp, gl, mv)
            pl, vl, corr, nch = compute_loss(pl_log, vl_log, pt, vt, lm, hc, label_smooth=0.015)
            loss = pl + args.val_weight * vl

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

            cnt = len(b)
            ep_pl += pl.item() * nch.item()
            ep_vl += vl.item() * cnt
            ep_corr += corr.item()
            ep_ch += nch.item()
            ep_cnt += cnt

        sched.step()
        tr_pl = ep_pl / max(1.0, ep_ch)
        tr_vl = ep_vl / max(1, ep_cnt)
        tr_acc = ep_corr / max(1.0, ep_ch)

        val = evaluate(net, val_data, args.batch_size * 2, device)
        val_total = val["pol_loss"] + args.val_weight * val["val_loss"]
        lr_now = opt.param_groups[0]["lr"]
        dt = time.time() - t0

        m2 = val["modes"].get(2, {})
        m4 = val["modes"].get(4, {})
        m12 = val["modes"].get(12, {})
        mark = ""
        if val_total < best_total - 1e-4:
            best_total = val_total
            no_improve = 0
            mark = " *BEST*"
            torch.save({"model": net.state_dict(), "epoch": ep, "val": val}, out_dir / "best.pt")
            model.export_weights_bin(net, str(out_dir / "weights_sl.bin"), fp16=False)
            model.export_weights_bin(net, str(out_dir / "weights_sl_fp16.bin"), fp16=True)
        else:
            no_improve += 1

        print(f"Ep {ep:02d}/{args.epochs} ({dt:4.1f}s) lr={lr_now:.5f} | "
              f"TR pl={tr_pl:.4f} acc={tr_acc*100:5.2f}% vl={tr_vl:.4f} | "
              f"VAL pl={val['pol_loss']:.4f} acc={val['pol_acc']*100:5.2f}% vl={val['val_loss']:.4f} mae={val['val_mae']:.4f} | "
              f"2p:{m2.get('pol_acc',0)*100:4.1f}% 4p:{m4.get('pol_acc',0)*100:4.1f}% 12p:{m12.get('pol_acc',0)*100:4.1f}%{mark}",
              flush=True)

        history.append({
            "epoch": ep, "lr": lr_now,
            "train_pol_loss": tr_pl, "train_pol_acc": tr_acc, "train_val_loss": tr_vl,
            "val": val, "val_total": val_total,
        })
        if no_improve >= args.patience and ep >= 16:
            print(f"Validation loss stabilized for {no_improve} epochs -> early stopping!", flush=True)
            break

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Finished SL in {time.time()-t_start:.1f}s. Best val_total={best_total:.4f}", flush=True)


if __name__ == "__main__":
    main()
