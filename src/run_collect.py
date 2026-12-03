"""run_collect.py — Parallel multi-worker data collector from sparring_hard.

Example:
  python src/run_collect.py --exe build/collect_sparring.exe --out_dir data --workers 14
"""
import argparse
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", default="collect_sparring.exe", help="Compiled collect_sparring executable")
    ap.add_argument("--out_dir", default="data", help="Directory to write sparring_train.bin & sparring_val.bin")
    ap.add_argument("--workers", type=int, default=14, help="Number of parallel worker processes")
    args = ap.parse_args()

    exe = Path(args.exe).resolve()
    data_dir = Path(args.out_dir).resolve()
    shards_dir = data_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # Jobs: (split, N, seed_start, num_games, perturb_pct)
    # Seeds 100000+ (train) and 900000+ (val) are completely disjoint from challenge.py (5001+) & arena.py (1+).
    jobs = []
    for i in range(14):
        jobs.append(("train", 2,  100000 + i * 65, 65, 30))
        jobs.append(("train", 4,  200000 + i * 24, 24, 30))
        jobs.append(("train", 12, 300000 + i * 6,   6, 30))
    for i in range(4):
        jobs.append(("val", 2,  900000 + i * 14, 14, 20))
        jobs.append(("val", 4,  910000 + i * 7,   7, 20))
        jobs.append(("val", 12, 920000 + i * 2,   2, 20))

    t0 = time.time()
    print(f"Launching {len(jobs)} shards on {args.workers} workers...", flush=True)

    def run_job(idx, job):
        split, N, seed0, ng, pert = job
        out = shards_dir / f"{split}_N{N}_{idx:03d}.bin"
        r = subprocess.run([str(exe), str(out), str(N), str(seed0), str(ng), str(pert)],
                           capture_output=True, text=True, check=True)
        return split, out, r.stdout.strip()

    results = {"train": [], "val": []}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_job, i, j): j for i, j in enumerate(jobs)}
        done = 0
        for f in as_completed(futs):
            split, out, msg = f.result()
            results[split].append(out)
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)} | {time.time()-t0:.1f}s] {msg}", flush=True)

    for split in ("train", "val"):
        dst = data_dir / f"sparring_{split}.bin"
        total_bytes = 0
        with open(dst, "wb") as fout:
            for p in sorted(results[split]):
                with open(p, "rb") as fin:
                    shutil.copyfileobj(fin, fout, length=4 * 1024 * 1024)
                total_bytes += p.stat().st_size
                p.unlink()
        n_samples = total_bytes // 2534
        print(f"MERGED {dst.name}: {n_samples:,} samples ({total_bytes / 1e6:.1f} MB)", flush=True)
    print(f"Total collection time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
