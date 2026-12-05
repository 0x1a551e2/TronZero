"""model_xl.py — TronNet-XL (~2.3M params, 40x v3.1): Dual-Scale Full-Board 21x21 SE-ResNet.

Input representation (100% D4-equivariant):
  - spatial: [B, 22, 21, 21] float32 in [0, 1]
      * ch 0..13  : 1-to-1 ego-centric 21x21 local high-res view (dy, dx in [-10..+10])
      * ch 14..21 : stride-2 ego-centric 21x21 macro global view (symmetric 5-cell cross around 2*dy, 2*dx,
                    spanning [-21..+21] = 43x43 cells -> sees 100% of 21x21, 25x25, and 41x41 boards!)
  - global_: [B, 32] float32 (D4-invariant global Voronoi/Tarjan/priority/mode descriptors)
  - move:    [B, 4, 10] float32 (D4-equivariant per-direction U,R,D,L features)

Output:
  - policy_logits: [B, 4]
  - value_logit:   [B] (sigmoid -> expected rank score in [0, 1])
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SPATIAL_C = 22
SPATIAL_H = 21
SPATIAL_W = 21
GLOBAL_DIM = 32
MOVE_DIM = 10

# Binary training sample layout matching C++ SampleXL (total = 10,032 bytes)
SAMPLE_XL_DTYPE = np.dtype([
    ("spatial",    np.uint8,   (SPATIAL_H, SPATIAL_W, SPATIAL_C)),  # 9,702 B
    ("legal_mask", np.uint8),                                        #     1 B
    ("has_choice", np.uint8),                                        #     1 B
    ("global_",    np.float32, (GLOBAL_DIM,)),                       #   128 B
    ("move",       np.float32, (4, MOVE_DIM)),                       #   160 B
    ("policy",     np.float32, (4,)),                                #    16 B
    ("value",      np.float32),                                      #     4 B
    ("mode_n",     np.uint8),                                        #     1 B
    ("pad",        np.uint8,   (19,)),                               #    19 B -> 10,032 B (16-byte aligned)
], align=False)
assert SAMPLE_XL_DTYPE.itemsize == 10032, f"Unexpected size {SAMPLE_XL_DTYPE.itemsize}"

# D4 permutation tables for directions [U=0, R=1, D=2, L=3]
# k = 0..3: k * 90 deg CCW; k = 4..7: flip_lr then (k-4) * 90 deg CCW
_D4_DIR_PERM = [
    [0, 1, 2, 3],  # id
    [1, 2, 3, 0],  # 90 CCW: old R -> new U, old D -> new R, old L -> new D, old U -> new L
    [2, 3, 0, 1],  # 180
    [3, 0, 1, 2],  # 270 CCW
    [0, 3, 2, 1],  # flip_lr: R <-> L
    [3, 2, 1, 0],  # flip_lr then 90 CCW
    [2, 1, 0, 3],  # flip_lr then 180
    [1, 0, 3, 2],  # flip_lr then 270 CCW
]


def apply_d4_batch(sp: torch.Tensor, mv: torch.Tensor, pt: torch.Tensor, lm: torch.Tensor, k: int):
    """Apply exact D4 symmetry k in 0..7 to spatial [B,C,21,21], move [B,4,10], policy [B,4], legal [B,4]."""
    if k == 0:
        return sp, mv, pt, lm
    flip = k >= 4
    rot = k & 3
    if flip:
        sp = torch.flip(sp, dims=[3])
    if rot:
        sp = torch.rot90(sp, k=rot, dims=[2, 3])
    perm = _D4_DIR_PERM[k]
    mv = mv[:, perm, :]
    pt = pt[:, perm]
    lm = lm[:, perm]
    return sp, mv, pt, lm


class SEBlock(nn.Module):
    def __init__(self, c: int, r: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(c, c // r)
        self.fc2 = nn.Linear(c // r, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3))
        s = torch.sigmoid(self.fc2(F.silu(self.fc1(s)))).unsqueeze(-1).unsqueeze(-1)
        return x * s


class ResBlockXL(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)
        self.se = SEBlock(c, r=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.b1(self.c1(x)))
        h = self.se(self.b2(self.c2(h)))
        return F.silu(x + h)


class TronNetXL(nn.Module):
    def __init__(self, c1: int = 96, c2: int = 160, n1: int = 3, n2: int = 3):
        super().__init__()
        self.c1, self.c2, self.n1, self.n2 = c1, c2, n1, n2
        self.stem_c = nn.Conv2d(SPATIAL_C, c1, 3, padding=1, bias=False)
        self.stem_b = nn.BatchNorm2d(c1)
        self.s1 = nn.ModuleList([ResBlockXL(c1) for _ in range(n1)])
        self.down_c = nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False)
        self.down_b = nn.BatchNorm2d(c2)
        self.s2 = nn.ModuleList([ResBlockXL(c2) for _ in range(n2)])

        fused = c2 * 3 + c1 + GLOBAL_DIM
        self.trunk1 = nn.Linear(fused, 256)
        self.trunk2 = nn.Linear(256, 128)
        self.val_head = nn.Linear(128, 1)

        # D4-equivariant shared per-direction policy MLP
        pol_in = 128 + c1 * 2 + c2 + MOVE_DIM
        self.pol1 = nn.Linear(pol_in, 128)
        self.pol2 = nn.Linear(128, 1)

    def forward(self, sp: torch.Tensor, gl: torch.Tensor, mv: torch.Tensor):
        f1 = F.silu(self.stem_b(self.stem_c(sp)))      # [B, c1, 21, 21]
        for blk in self.s1:
            f1 = blk(f1)
        f2 = F.silu(self.down_b(self.down_c(f1)))      # [B, c2, 11, 11]
        for blk in self.s2:
            f2 = blk(f2)

        avgp = f2.mean(dim=(2, 3))
        maxp = f2.amax(dim=(2, 3))
        ctr2 = f2[:, :, 5, 5]
        ctr1 = f1[:, :, 10, 10]
        h = F.silu(self.trunk1(torch.cat([avgp, maxp, ctr2, ctr1, gl], dim=1)))
        h = F.silu(self.trunk2(h))
        val = self.val_head(h).squeeze(1)

        # U=(9,10), R=(10,11), D=(11,10), L=(10,9) around fine center (10,10)
        # 2-step fine neighbors: U=(8,10), R=(10,12), D=(12,10), L=(10,8)
        # 1-step coarse neighbors around coarse center (5,5): U=(4,5), R=(5,6), D=(6,5), L=(5,4)
        nb1 = torch.stack([f1[:, :, 9, 10], f1[:, :, 10, 11], f1[:, :, 11, 10], f1[:, :, 10, 9]], dim=1)
        nb2 = torch.stack([f1[:, :, 8, 10], f1[:, :, 10, 12], f1[:, :, 12, 10], f1[:, :, 10, 8]], dim=1)
        nbc = torch.stack([f2[:, :, 4, 5],  f2[:, :, 5, 6],   f2[:, :, 6, 5],   f2[:, :, 5, 4]],  dim=1)
        he = h.unsqueeze(1).expand(-1, 4, -1)
        pol_h = F.silu(self.pol1(torch.cat([he, nb1, nb2, nbc, mv], dim=2)))
        pol = self.pol2(pol_h).squeeze(2)
        return pol, val


def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    fused = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size,
        stride=conv.stride, padding=conv.padding, bias=True
    )
    with torch.no_grad():
        w = conv.weight
        mean = bn.running_mean
        var = bn.running_var
        gamma = bn.weight
        beta = bn.bias
        std = torch.sqrt(var + bn.eps)
        scale = gamma / std
        fused.weight.copy_(w * scale.view(-1, 1, 1, 1))
        fused.bias.copy_(beta - mean * scale)
    return fused


class FusedResBlockXL(nn.Module):
    def __init__(self, blk: ResBlockXL):
        super().__init__()
        self.c1 = _fuse_conv_bn(blk.c1, blk.b1)
        self.c2 = _fuse_conv_bn(blk.c2, blk.b2)
        self.se = copy.deepcopy(blk.se)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.c1(x))
        h = self.se(self.c2(h))
        return F.silu(x + h)


class FusedTronNetXL(nn.Module):
    """Inference-only BN-fused TronNetXL (zero BatchNorm overhead, channels_last + BF16 + CUDA Graph ready)."""
    def __init__(self, net: TronNetXL):
        super().__init__()
        net.eval()
        self.stem = _fuse_conv_bn(net.stem_c, net.stem_b)
        self.s1 = nn.ModuleList([FusedResBlockXL(b) for b in net.s1])
        self.down = _fuse_conv_bn(net.down_c, net.down_b)
        self.s2 = nn.ModuleList([FusedResBlockXL(b) for b in net.s2])
        self.trunk1 = copy.deepcopy(net.trunk1)
        self.trunk2 = copy.deepcopy(net.trunk2)
        self.val_head = copy.deepcopy(net.val_head)
        self.pol1 = copy.deepcopy(net.pol1)
        self.pol2 = copy.deepcopy(net.pol2)

    def forward(self, sp: torch.Tensor, gl: torch.Tensor, mv: torch.Tensor):
        f1 = F.silu(self.stem(sp))
        for blk in self.s1:
            f1 = blk(f1)
        f2 = F.silu(self.down(f1))
        for blk in self.s2:
            f2 = blk(f2)

        avgp = f2.mean(dim=(2, 3))
        maxp = f2.amax(dim=(2, 3))
        ctr2 = f2[:, :, 5, 5]
        ctr1 = f1[:, :, 10, 10]
        h = F.silu(self.trunk1(torch.cat([avgp, maxp, ctr2, ctr1, gl], dim=1)))
        h = F.silu(self.trunk2(h))
        val = torch.sigmoid(self.val_head(h).squeeze(1))

        nb1 = torch.stack([f1[:, :, 9, 10], f1[:, :, 10, 11], f1[:, :, 11, 10], f1[:, :, 10, 9]], dim=1)
        nb2 = torch.stack([f1[:, :, 8, 10], f1[:, :, 10, 12], f1[:, :, 12, 10], f1[:, :, 10, 8]], dim=1)
        nbc = torch.stack([f2[:, :, 4, 5],  f2[:, :, 5, 6],   f2[:, :, 6, 5],   f2[:, :, 5, 4]],  dim=1)
        he = h.unsqueeze(1).expand(-1, 4, -1)
        pol = self.pol2(F.silu(self.pol1(torch.cat([he, nb1, nb2, nbc, mv], dim=2)))).squeeze(2)
        return pol, val


def compute_loss_xl(pol_logits, val_logit, pol_tgt, val_tgt, legal_mask, has_choice):
    """Masked cross-entropy policy loss + BCE value loss."""
    masked = pol_logits.masked_fill(~legal_mask, -1e9)
    log_p = F.log_softmax(masked, dim=1)
    ce = -(pol_tgt * log_p).sum(dim=1)
    n_ch = has_choice.float().sum().clamp_min(1.0)
    pol_loss = (ce * has_choice.float()).sum() / n_ch
    val_loss = F.binary_cross_entropy_with_logits(val_logit, val_tgt)
    return pol_loss, val_loss, n_ch


def unpack_legal_mask(mask_u8: torch.Tensor) -> torch.Tensor:
    bits = torch.tensor([1, 2, 4, 8], device=mask_u8.device, dtype=torch.uint8)
    return (mask_u8.unsqueeze(1) & bits.unsqueeze(0)) != 0


if __name__ == "__main__":
    # Quick exact D4 equivariance + BN fusion parity self-test
    net = TronNetXL().eval()
    nparams = sum(p.numel() for p in net.parameters())
    print(f"TronNetXL params: {nparams:,} ({nparams/57074:.1f}x v3.1)")
    sp = torch.rand(4, SPATIAL_C, SPATIAL_H, SPATIAL_W)
    gl = torch.randn(4, GLOBAL_DIM)
    mv = torch.randn(4, 4, MOVE_DIM)
    with torch.no_grad():
        p0, v0 = net(sp, gl, mv)
        fused = FusedTronNetXL(net).eval()
        pf, vf = fused(sp, gl, mv)
        print(f"BN fusion max diff: pol={(p0 - pf).abs().max().item():.2e}, val={(torch.sigmoid(v0) - vf).abs().max().item():.2e}")
        dummy_lm = torch.ones(4, 4, dtype=torch.bool)
        max_pe, max_ve = 0.0, 0.0
        for k in range(8):
            sp_k, mv_k, p0_k, _ = apply_d4_batch(sp, mv, p0, dummy_lm, k)
            pk, vk = net(sp_k, gl, mv_k)
            max_pe = max(max_pe, (pk - p0_k).abs().max().item())
            max_ve = max(max_ve, (vk - v0).abs().max().item())
        print(f"D4 equivariance max diff across all 8 symmetries: pol={max_pe:.2e}, val={max_ve:.2e}")
        assert max_pe < 1e-5 and max_ve < 1e-5, "D4 EQUIVARIANCE BROKEN!"
        print("ALL UNIT CHECKS PASSED!")
