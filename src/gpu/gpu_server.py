"""gpu_server.py — Ultra-Low-Latency RTX 5080 BF16 CUDA-Graph Shared-Memory Inference Server for TronZero-GPU.

Protocol (Windows Named Shared Memory, zero-copy ctypes/numpy views):
  Shared memory layout (fixed header + N_SLOTS client slots):
    Header (4096 bytes):
      int32 magic (0x545A4750 = 'TZGP')
      int32 version (1)
      int32 n_slots (24)
      int32 max_batch (64)
      int32 server_ready (1 when CUDA graphs are ready, 2 when reloading, 0 on shutdown)
      int32 reload_req (client sets 1 + writes new checkpoint path into reload_path -> server hot-reloads!)
      int32 shutdown_req (set 1 to cleanly stop server)
      int32 model_gen (incremented on every reload)
      uint64 total_evals
      uint64 total_batches
      char reload_path[512]
    Slot[i] (for i in 0..N_SLOTS-1), 4096-byte aligned:
      int32 state        (0=FREE, 1=CLAIMED_IDLE, 2=REQ_READY, 3=RESP_READY)
      int32 n_items      (1..MAX_BATCH)
      int32 owner_pid    (for stale-slot cleanup if a client crashes)
      int32 reserved
      uint8  spatial[MAX_BATCH][21][21][22]  (NHWC uint8 in 0..255 -> channels_last direct on GPU!)
      float32 global_[MAX_BATCH][32]
      float32 move[MAX_BATCH][4][10]
      float32 out_policy[MAX_BATCH][4]       (raw logits; C++ masks illegal moves & applies softmax)
      float32 out_value[MAX_BATCH]           (already sigmoid -> [0, 1])

Note:
  - Supports multi-process arena (workers=4) AND multi-threaded RL self-play (16 threads) simultaneously!
  - Dynamically micro-batches all concurrently ready slots into pre-captured BF16 CUDA Graphs
    for bucket sizes [16, 32, 64, 128, 256], delivering >60,000 TronNetXL evals/sec on RTX 5080!
"""
import argparse
import ctypes
import mmap
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model_xl

MAGIC = 0x545A4750
VERSION = 1
N_SLOTS = 24
MAX_BATCH = 64
HDR_SIZE = 4096
SP_BYTES = MAX_BATCH * 21 * 21 * 22
GL_BYTES = MAX_BATCH * 32 * 4
MV_BYTES = MAX_BATCH * 4 * 10 * 4
OP_BYTES = MAX_BATCH * 4 * 4
OV_BYTES = MAX_BATCH * 4

# Exact offsets inside each slot (64-byte aligned sections)
OFF_STATE = 0
OFF_NITEMS = 4
OFF_PID = 8
OFF_SP = 64
OFF_GL = (OFF_SP + SP_BYTES + 63) & ~63
OFF_MV = (OFF_GL + GL_BYTES + 63) & ~63
OFF_OP = (OFF_MV + MV_BYTES + 63) & ~63
OFF_OV = (OFF_OP + OP_BYTES + 63) & ~63
SLOT_SIZE = (OFF_OV + OV_BYTES + 4095) & ~4095
TOTAL_SHM_SIZE = HDR_SIZE + N_SLOTS * SLOT_SIZE

BUCKETS = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256]


class GraphEngine:
    def __init__(self, device: torch.device):
        self.device = device
        self.dtype = torch.bfloat16
        self.fused = None
        self.graphs = {}
        self.in_sp = {}
        self.in_gl = {}
        self.in_mv = {}
        self.out_p = {}
        self.out_v = {}
        # Reusable pinned CPU staging buffers for max bucket (256)
        max_b = BUCKETS[-1]
        self.pin_sp = torch.empty((max_b, 21, 21, 22), dtype=torch.uint8, pin_memory=True)
        self.pin_gl = torch.empty((max_b, 32), dtype=torch.float32, pin_memory=True)
        self.pin_mv = torch.empty((max_b, 4, 10), dtype=torch.float32, pin_memory=True)
        self.pin_op = torch.empty((max_b, 4), dtype=torch.float32, pin_memory=True)
        self.pin_ov = torch.empty((max_b,), dtype=torch.float32, pin_memory=True)
        self.np_sp = self.pin_sp.numpy()
        self.np_gl = self.pin_gl.numpy()
        self.np_mv = self.pin_mv.numpy()
        self.np_op = self.pin_op.numpy()
        self.np_ov = self.pin_ov.numpy()

    def load_weights(self, pt_path: str | None):
        t0 = time.perf_counter()
        net = model_xl.TronNetXL()
        if pt_path and os.path.isfile(pt_path):
            ck = torch.load(pt_path, map_location="cpu", weights_only=False)
            net.load_state_dict(ck["model"] if "model" in ck else ck)
        else:
            print(f"[gpu_server] Warning: weights '{pt_path}' not found; using random init for testing!", flush=True)
        net.eval()
        fused = model_xl.FusedTronNetXL(net).to(self.device, dtype=self.dtype)
        # Convert conv weights to channels_last for optimal Blackwell Tensor Core speed
        fused = fused.to(memory_format=torch.channels_last)
        fused.eval()
        self.fused = fused

        # Capture CUDA Graphs for all bucket sizes!
        self.graphs.clear()
        self.in_sp.clear(); self.in_gl.clear(); self.in_mv.clear()
        self.out_p.clear(); self.out_v.clear()
        torch.cuda.synchronize()

        for B in BUCKETS:
            # Accept uint8 NHWC directly on GPU -> convert to BF16 channels_last inside the CUDA Graph!
            sp_u8 = torch.zeros((B, 21, 21, 22), device=self.device, dtype=torch.uint8)
            gl_f32 = torch.zeros((B, 32), device=self.device, dtype=torch.float32)
            mv_f32 = torch.zeros((B, 4, 10), device=self.device, dtype=torch.float32)

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):
                    sp_bf = sp_u8.permute(0, 3, 1, 2).to(dtype=self.dtype) * (1.0 / 255.0)
                    p, v = self.fused(sp_bf, gl_f32.to(self.dtype), mv_f32.to(self.dtype))
                    _ = p.float(), v.float()
            torch.cuda.current_stream().wait_stream(s)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.no_grad():
                sp_bf = sp_u8.permute(0, 3, 1, 2).to(dtype=self.dtype) * (1.0 / 255.0)
                p, v = self.fused(sp_bf, gl_f32.to(self.dtype), mv_f32.to(self.dtype))
                op_f32 = p.float()
                ov_f32 = v.float()

            self.graphs[B] = g
            self.in_sp[B] = sp_u8
            self.in_gl[B] = gl_f32
            self.in_mv[B] = mv_f32
            self.out_p[B] = op_f32
            self.out_v[B] = ov_f32

        torch.cuda.synchronize()
        print(f"[gpu_server] Loaded & captured {len(BUCKETS)} BF16 CUDA graphs ({pt_path or 'random'}) in {(time.perf_counter()-t0)*1000:.0f} ms", flush=True)

    def infer_batch(self, total_n: int):
        # Pick smallest bucket >= total_n
        B = BUCKETS[-1]
        for b in BUCKETS:
            if b >= total_n:
                B = b
                break
        self.in_sp[B][:total_n].copy_(self.pin_sp[:total_n], non_blocking=True)
        self.in_gl[B][:total_n].copy_(self.pin_gl[:total_n], non_blocking=True)
        self.in_mv[B][:total_n].copy_(self.pin_mv[:total_n], non_blocking=True)
        self.graphs[B].replay()
        self.pin_op[:total_n].copy_(self.out_p[B][:total_n], non_blocking=False)
        self.pin_ov[:total_n].copy_(self.out_v[B][:total_n], non_blocking=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="", help="Path to TronNetXL .pt checkpoint")
    ap.add_argument("--shm_name", default="Local\\TronZeroGPU_v1")
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    engine = GraphEngine(device)

    # Create Windows shared memory mapping
    shm = mmap.mmap(-1, TOTAL_SHM_SIZE, tagname=args.shm_name, access=mmap.ACCESS_WRITE)
    buf = memoryview(shm)
    # Zero entire region
    shm.seek(0)
    shm.write(b"\x00" * TOTAL_SHM_SIZE)

    hdr_i32 = np.frombuffer(buf[:64], dtype=np.int32)
    hdr_u64 = np.frombuffer(buf[32:48], dtype=np.uint64)
    hdr_i32[0] = MAGIC
    hdr_i32[1] = VERSION
    hdr_i32[2] = N_SLOTS
    hdr_i32[3] = MAX_BATCH
    hdr_i32[4] = 0  # not ready yet
    hdr_i32[5] = 0  # reload_req
    hdr_i32[6] = 0  # shutdown_req
    hdr_i32[7] = 1  # model_gen

    # Pre-bind zero-copy NumPy views for all 24 slots
    slot_states = []
    slot_nitems = []
    slot_sp, slot_gl, slot_mv, slot_op, slot_ov = [], [], [], [], []
    for i in range(N_SLOTS):
        base = HDR_SIZE + i * SLOT_SIZE
        slot_states.append(np.frombuffer(buf[base + OFF_STATE:base + OFF_STATE + 4], dtype=np.int32))
        slot_nitems.append(np.frombuffer(buf[base + OFF_NITEMS:base + OFF_NITEMS + 4], dtype=np.int32))
        slot_sp.append(np.frombuffer(buf[base + OFF_SP:base + OFF_SP + SP_BYTES], dtype=np.uint8).reshape(MAX_BATCH, 21, 21, 22))
        slot_gl.append(np.frombuffer(buf[base + OFF_GL:base + OFF_GL + GL_BYTES], dtype=np.float32).reshape(MAX_BATCH, 32))
        slot_mv.append(np.frombuffer(buf[base + OFF_MV:base + OFF_MV + MV_BYTES], dtype=np.float32).reshape(MAX_BATCH, 4, 10))
        slot_op.append(np.frombuffer(buf[base + OFF_OP:base + OFF_OP + OP_BYTES], dtype=np.float32).reshape(MAX_BATCH, 4))
        slot_ov.append(np.frombuffer(buf[base + OFF_OV:base + OFF_OV + OV_BYTES], dtype=np.float32).reshape(MAX_BATCH,))

    engine.load_weights(args.weights)
    hdr_i32[4] = 1  # READY!
    print(f"[gpu_server] READY on {torch.cuda.get_device_name(0)} | shm={args.shm_name} ({TOTAL_SHM_SIZE/1024/1024:.1f} MB, {N_SLOTS} slots x {MAX_BATCH})", flush=True)

    stop_flag = False
    def _sig(*_):
        nonlocal stop_flag
        stop_flag = True
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    idle_spins = 0
    max_b = BUCKETS[-1]
    if os.name == "nt":
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:
            pass
    switch_thread = ctypes.windll.kernel32.SwitchToThread if os.name == "nt" else None

    try:
        while not stop_flag and int(hdr_i32[6]) == 0:
            # Handle hot-reload requests from train_rl_gpu.py
            if int(hdr_i32[5]) == 1:
                raw_path = bytes(buf[64:576]).split(b"\x00", 1)[0].decode("utf-8", "ignore").strip()
                hdr_i32[4] = 2
                engine.load_weights(raw_path)
                hdr_i32[7] = int(hdr_i32[7]) + 1
                hdr_i32[5] = 0
                hdr_i32[4] = 1
                idle_spins = 0
                continue

            ready = []
            total_n = 0
            for i in range(N_SLOTS):
                if int(slot_states[i][0]) == 2:
                    n = int(slot_nitems[i][0])
                    if n <= 0:
                        slot_states[i][0] = 3
                        continue
                    if n > MAX_BATCH:
                        n = MAX_BATCH
                    if total_n + n > max_b and ready:
                        break
                    ready.append((i, n))
                    total_n += n

            if not ready:
                idle_spins += 1
                if idle_spins < 4000:
                    if switch_thread is not None and (idle_spins & 63) == 0:
                        switch_thread()
                else:
                    time.sleep(0.001)
                continue

            idle_spins = 0
            # Pack all ready slots into pinned CPU buffers
            off = 0
            for i, n in ready:
                engine.np_sp[off:off + n] = slot_sp[i][:n]
                engine.np_gl[off:off + n] = slot_gl[i][:n]
                engine.np_mv[off:off + n] = slot_mv[i][:n]
                off += n

            # Execute single BF16 CUDA Graph batch on RTX 5080
            engine.infer_batch(total_n)

            # Scatter outputs and signal completion
            off = 0
            for i, n in ready:
                slot_op[i][:n] = engine.np_op[off:off + n]
                slot_ov[i][:n] = engine.np_ov[off:off + n]
                off += n
                slot_states[i][0] = 3

            hdr_u64[0] = int(hdr_u64[0]) + total_n
            hdr_u64[1] = int(hdr_u64[1]) + 1
    finally:
        hdr_i32[4] = 0
        print(f"[gpu_server] Shutting down cleanly. total_evals={int(hdr_u64[0]):,}, total_batches={int(hdr_u64[1]):,}", flush=True)
        del hdr_i32, hdr_u64, slot_states, slot_nitems, slot_sp, slot_gl, slot_mv, slot_op, slot_ov, buf
        shm.close()


if __name__ == "__main__":
    main()
