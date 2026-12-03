"""model.py — PyTorch TronNet matching nn_engine.hpp bit-for-bit after BN folding.

Architecture:
  Spatial (B, 14, 13, 13):
    stem:   Conv1x1(14 -> 32) + BN + ReLU
    block1: DWConv3x3(32) + BN + ReLU -> PWConv1x1(32 -> 32) + BN + residual -> ReLU  [save fine 13x13]
    block2: DWConv3x3(32) + BN + ReLU -> PWConv1x1(32 -> 32) + BN + residual -> ReLU  [save fine 13x13]
    down:   DWConv3x3(32, s=2) + BN + ReLU -> PWConv1x1(32 -> 48) + BN + ReLU         [7x7]
    block3: DWConv3x3(48) + BN + ReLU -> PWConv1x1(48 -> 48) + BN + residual -> ReLU
    block4: DWConv3x3(48) + BN + ReLU -> PWConv1x1(48 -> 48) + BN + residual -> ReLU  [coarse 7x7]
  Global (B, 32):
    g_fc:   Linear(32 -> 64) + ReLU
  Fusion (B, 240 = avg(48) + max(48) + ctr2(48) + ctr1(32) + g(64)):
    t1:     Linear(240 -> 128) + ReLU
    t2:     Linear(128 -> 64) + ReLU
  Value head:
    v_fc:   Linear(64 -> 1) -> logit (sigmoid for probability in [0, 1])
  D4-Equivariant Policy head (for each d in {U=0, R=1, D=2, L=3}):
    pin[d]: concat(t2[64], fine_nb[d][32], coarse_nb[d][48], move_feat[d][10]) -> 154
    p1:     Linear(154 -> 32) + ReLU
    p2:     Linear(32 -> 1) -> logit[d]
"""
import struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PATCH = 13
HALF = PATCH // 2      # 6
PATCH2 = (PATCH + 1) // 2  # 7
C_IN = 14
C1 = 32
C2 = 48
G_DIM = 32
M_DIM = 10
G_HID = 64
FUSE_IN = C2 * 3 + C1 + G_HID  # 240
T_HID1 = 128
T_HID2 = 64
POL_IN = T_HID2 + C1 + C2 + M_DIM  # 154
POL_HID = 32

MAGIC = 0x54524E31  # "TRN1"

# D4 direction permutations for (U=0, R=1, D=2, L=3)
# Spatial transform k in 0..7:
#   rot = k % 4 (clockwise 90 deg * rot), flip = k >= 4 (horizontal flip BEFORE rot, or AFTER rot)
# Let's define transform k explicitly on spatial tensor (..., H, W):
#   1. if flip (k >= 4): flip horizontally (W dim, i.e. L <-> R)
#   2. rotate clockwise by rot * 90 deg: torch.rot90(x, k=-rot, dims=(-2, -1))
# Let's derive where direction d moves under flip then rot_cw(rot):
#   flip_x maps: U->U(0), R->L(3), D->D(2), L->R(1)
#   rot_cw(1) maps: U->R(1), R->D(2), D->L(3), L->U(0), i.e. (d + rot) % 4
# So old direction d becomes new direction d_new:
#   d_after_flip = [0, 3, 2, 1][d] if flip else d
#   d_new = (d_after_flip + rot) % 4
# Therefore, for the new direction slot d_new, we gather from old direction slot d_old:
#   new_tensor[d_new] = old_tensor[d_old]  =>  perm[d_new] = d_old
def _build_d4_perms():
    perms = []
    flip_map = [0, 3, 2, 1]
    for k in range(8):
        rot = k % 4
        flip = k >= 4
        perm = [0, 0, 0, 0]
        for d_old in range(4):
            d_f = flip_map[d_old] if flip else d_old
            d_new = (d_f + rot) % 4
            perm[d_new] = d_old
        perms.append(perm)
    return perms

D4_DIR_PERMS = _build_d4_perms()


def apply_d4_batch(spatial, move, policy, legal_mask, k):
    """Apply dihedral symmetry k in 0..7 to a batch.
    spatial: (B, 14, 13, 13)
    move:    (B, 4, 10)
    policy:  (B, 4)
    legal_mask: (B, 4) bool/float
    """
    rot = k % 4
    flip = k >= 4
    sp = spatial
    if flip:
        sp = torch.flip(sp, dims=[-1])
    if rot > 0:
        sp = torch.rot90(sp, k=-rot, dims=[-2, -1])
    perm = D4_DIR_PERMS[k]
    mv = move[:, perm, :]
    pol = policy[:, perm] if policy is not None else None
    lm = legal_mask[:, perm] if legal_mask is not None else None
    return sp, mv, pol, lm


class DWResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, groups=c, bias=True)
        self.bn1 = nn.BatchNorm2d(c)
        self.pw = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0, bias=True)
        self.bn2 = nn.BatchNorm2d(c)

    def forward(self, x):
        h = F.relu(self.bn1(self.dw(x)), inplace=True)
        h = self.bn2(self.pw(h))
        return F.relu(x + h, inplace=True)


class DownBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, kernel_size=3, stride=2, padding=1, groups=cin, bias=True)
        self.bn1 = nn.BatchNorm2d(cin)
        self.pw = nn.Conv2d(cin, cout, kernel_size=1, stride=1, padding=0, bias=True)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x):
        h = F.relu(self.bn1(self.dw(x)), inplace=True)
        return F.relu(self.bn2(self.pw(h)), inplace=True)


class TronNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(C_IN, C1, kernel_size=1, bias=True)
        self.stem_bn = nn.BatchNorm2d(C1)
        self.b1 = DWResBlock(C1)
        self.b2 = DWResBlock(C1)
        self.dn = DownBlock(C1, C2)
        self.b3 = DWResBlock(C2)
        self.b4 = DWResBlock(C2)

        self.g_fc = nn.Linear(G_DIM, G_HID)
        self.t1 = nn.Linear(FUSE_IN, T_HID1)
        self.t2 = nn.Linear(T_HID1, T_HID2)

        self.v_fc = nn.Linear(T_HID2, 1)
        self.p1 = nn.Linear(POL_IN, POL_HID)
        self.p2 = nn.Linear(POL_HID, 1)

    def forward(self, spatial, glob, move):
        """
        spatial: (B, 14, 13, 13)
        glob:    (B, 32)
        move:    (B, 4, 10)
        Returns: (pol_logits (B, 4), val_logit (B,))
        """
        f1 = F.relu(self.stem_bn(self.stem(spatial)), inplace=True)
        f1 = self.b1(f1)
        f1 = self.b2(f1)  # (B, C1, 13, 13)

        f2 = self.dn(f1)  # (B, C2, 7, 7)
        f2 = self.b3(f2)
        f2 = self.b4(f2)  # (B, C2, 7, 7)

        g_out = F.relu(self.g_fc(glob), inplace=True)

        avgp = f2.mean(dim=(-2, -1))
        maxp = f2.amax(dim=(-2, -1))
        ctr2 = f2[:, :, PATCH2 // 2, PATCH2 // 2]
        ctr1 = f1[:, :, HALF, HALF]

        fuse = torch.cat([avgp, maxp, ctr2, ctr1, g_out], dim=1)
        t1 = F.relu(self.t1(fuse), inplace=True)
        t2 = F.relu(self.t2(t1), inplace=True)

        val_logit = self.v_fc(t2).squeeze(-1)

        # Gather 4 directional neighbors: U(y-1,x), R(y,x+1), D(y+1,x), L(y,x-1)
        fine_nb = torch.stack([
            f1[:, :, HALF - 1, HALF],
            f1[:, :, HALF, HALF + 1],
            f1[:, :, HALF + 1, HALF],
            f1[:, :, HALF, HALF - 1],
        ], dim=1)  # (B, 4, C1)

        c2m = PATCH2 // 2
        coarse_nb = torch.stack([
            f2[:, :, c2m - 1, c2m],
            f2[:, :, c2m, c2m + 1],
            f2[:, :, c2m + 1, c2m],
            f2[:, :, c2m, c2m - 1],
        ], dim=1)  # (B, 4, C2)

        t2_exp = t2.unsqueeze(1).expand(-1, 4, -1)  # (B, 4, T_HID2)
        pin = torch.cat([t2_exp, fine_nb, coarse_nb, move], dim=-1)  # (B, 4, POL_IN)
        ph = F.relu(self.p1(pin), inplace=True)
        pol_logits = self.p2(ph).squeeze(-1)  # (B, 4)
        return pol_logits, val_logit


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    """Fold BatchNorm2d into Conv2d weight and bias."""
    w = conv.weight.detach().float()
    b = conv.bias.detach().float() if conv.bias is not None else torch.zeros(w.shape[0])
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    eps = bn.eps
    scale = gamma / torch.sqrt(var + eps)
    w_f = w * scale.view(-1, 1, 1, 1)
    b_f = (b - mean) * scale + beta
    return w_f, b_f


def flatten_weights_for_cpp(model: TronNet) -> np.ndarray:
    """Fold all BatchNorms and pack all weights in EXACT TronWeights C++ memory order."""
    model.eval()
    parts = []

    def add_pw(conv, bn):
        w, b = _fold_conv_bn(conv, bn)
        # w is (Cout, Cin, 1, 1) -> C++ expects [Cin][Cout]
        w_cpp = w.squeeze(-1).squeeze(-1).T.contiguous().cpu().numpy().astype(np.float32)
        b_cpp = b.contiguous().cpu().numpy().astype(np.float32)
        parts.append(w_cpp.ravel())
        parts.append(b_cpp.ravel())

    def add_dw(conv, bn):
        w, b = _fold_conv_bn(conv, bn)
        # w is (C, 1, 3, 3) -> C++ expects [9][C] = (ky*3 + kx, c)
        w_cpp = w.squeeze(1).reshape(w.shape[0], 9).T.contiguous().cpu().numpy().astype(np.float32)
        b_cpp = b.contiguous().cpu().numpy().astype(np.float32)
        parts.append(w_cpp.ravel())
        parts.append(b_cpp.ravel())

    def add_lin(lin: nn.Linear):
        # lin.weight is (Cout, Cin) -> C++ expects [Cin][Cout]
        w_cpp = lin.weight.detach().float().T.contiguous().cpu().numpy().astype(np.float32)
        b_cpp = lin.bias.detach().float().contiguous().cpu().numpy().astype(np.float32)
        parts.append(w_cpp.ravel())
        parts.append(b_cpp.ravel())

    add_pw(model.stem, model.stem_bn)
    add_dw(model.b1.dw, model.b1.bn1)
    add_pw(model.b1.pw, model.b1.bn2)
    add_dw(model.b2.dw, model.b2.bn1)
    add_pw(model.b2.pw, model.b2.bn2)
    add_dw(model.dn.dw, model.dn.bn1)
    add_pw(model.dn.pw, model.dn.bn2)
    add_dw(model.b3.dw, model.b3.bn1)
    add_pw(model.b3.pw, model.b3.bn2)
    add_dw(model.b4.dw, model.b4.bn1)
    add_pw(model.b4.pw, model.b4.bn2)

    add_lin(model.g_fc)
    add_lin(model.t1)
    add_lin(model.t2)
    add_lin(model.v_fc)
    add_lin(model.p1)
    add_lin(model.p2)

    return np.concatenate(parts).astype(np.float32)


def export_weights_bin(model: TronNet, path: str, fp16: bool = False):
    arr = flatten_weights_for_cpp(model)
    dtype_code = 16 if fp16 else 32
    with open(path, "wb") as f:
        f.write(struct.pack("<III", MAGIC, len(arr), dtype_code))
        if fp16:
            f.write(arr.astype(np.float16).tobytes())
        else:
            f.write(arr.astype(np.float32).tobytes())
    return len(arr)


def export_weights_b85_fp16(model: TronNet) -> str:
    """Encode fp16 weights using the exact safe base85 alphabet in TronWeights::load_b85_fp16."""
    ALPH = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~"
    arr = flatten_weights_for_cpp(model).astype(np.float16)
    raw = arr.tobytes()
    out = []
    n = len(raw)
    i = 0
    while i + 4 <= n:
        v = (raw[i] << 24) | (raw[i + 1] << 16) | (raw[i + 2] << 8) | raw[i + 3]
        chunk = []
        for _ in range(5):
            chunk.append(ALPH[v % 85])
            v //= 85
        out.append("".join(reversed(chunk)))
        i += 4
    rem = n - i
    if rem > 0:
        v = 0
        for k in range(rem):
            v = (v << 8) | raw[i + k]
        for _ in range(4 - rem):
            v <<= 8
        chunk = []
        for _ in range(5):
            chunk.append(ALPH[v % 85])
            v //= 85
        out.append("".join(reversed(chunk))[:rem + 1])
    return "".join(out)
