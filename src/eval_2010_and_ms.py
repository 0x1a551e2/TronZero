"""eval_2010_and_ms.py — Measure average CPU ms/turn and 1v1 Bradley-Terry rating under both
the current head-on-priority rule and the 2010 Google AI Challenge head-on-draw re-scoring rule.

Example:
  python src/eval_2010_and_ms.py --tron_dir /path/to/meow-ai-arena/tron \
      --bot bots/tronzero_avx512.cpp --pure_bot bots/tronzero_pure_avx512.cpp \
      --out results/stats_2010_and_ms.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path


def fit_bt(rows):
    def loglik(r):
        tot = 0.0
        for opp, w, d, l in rows:
            p = 1.0 / (1.0 + 10.0 ** ((opp - r) / 400.0))
            n, s = w + d + l + 1.0, w + 0.5 * d + 0.5
            tot += s * math.log(p) + (n - s) * math.log(1.0 - p)
        return tot
    lo, hi = -2000.0, 2500.0
    for _ in range(200):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if loglik(a) < loglik(b):
            lo = a
        else:
            hi = b
    return (lo + hi) / 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tron_dir", required=True, help="Path to meow-ai-arena/tron directory")
    ap.add_argument("--bot", default="bots/tronzero_avx512.cpp", help="Main TronZero C++ bot")
    ap.add_argument("--pure_bot", default="bots/tronzero_pure_avx512.cpp", help="Pure 0-ply TronZero C++ bot")
    ap.add_argument("--out", default="results/stats_2010_and_ms.json", help="Output JSON path")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    tron_dir = Path(args.tron_dir).resolve()
    ws = tron_dir / "workspace"
    sys.path.insert(0, str(ws))
    import arena

    opps = [
        ("AstraUF", str(tron_dir / "bots/reference/gpt-6-astra-ultra-fast.cpp")),
        ("DSNew",   str(tron_dir / "bots/reference/deepseek-v4.1-flash-dsh.cpp")),
        ("Mistral", str(tron_dir / "bots/mistral-large-4.cpp")),
        ("LongCat", str(tron_dir / "bots/longcat-2.0.cpp")),
        ("Doubao",  str(tron_dir / "bots/doubao-seed-evolving.cpp")),
        ("Step",    str(tron_dir / "bots/step-5-preview.cpp")),
        ("Pangu",   str(tron_dir / "bots/openpangu-2.0-pro.cpp")),
        ("Hunyuan", str(tron_dir / "bots/hunyuan-hy4-preview.cpp")),
        ("Qwen27B", str(tron_dir / "bots/qwen3.8-27b.cpp")),
        ("Mercury", str(tron_dir / "bots/mercury-3.cpp")),
        ("Wenxin",  str(tron_dir / "bots/ernie-5.1.cpp")),
        ("Dots",    str(tron_dir / "bots/dots3-note-preview.cpp")),
        ("sparring_hard", "sparring_hard"),
    ]

    board = json.loads((tron_dir / "results/results.json").read_text(encoding="utf-8"))["boards"]["强对手榜"]["score"]["table"]
    me = arena.Entry(str(Path(args.bot).resolve()))
    pure = arena.Entry(str(Path(args.pure_bot).resolve()))
    opp_entries = [arena.Entry(p) for _, p in opps]
    entries = [me, *opp_entries]

    games, meta = [], []
    for oi, (name, _) in enumerate(opps):
        for m in range(6):
            seed = 6001 + m
            games.append((2, seed, [0, oi + 1]))
            meta.append(("1v1", name, 0))
            games.append((2, seed, [oi + 1, 0]))
            meta.append(("1v1", name, 1))
    for m in range(12):
        seats = [0, 1 + (m * 3) % 13, 1 + (m * 3 + 1) % 13, 1 + (m * 3 + 2) % 13]
        games.append((4, 6201 + m, seats))
        meta.append(("4p", "mix", 0))
    for m in range(4):
        seats = [0] + list(range(1, 12))
        games.append((12, 6301 + m, seats))
        meta.append(("12p", "mix", 0))

    t0 = time.time()
    recs = arena.run_games(entries, games, False, args.workers)
    print(f"Ran {len(games)} fast games in {time.time() - t0:.1f}s")

    cur_tally = {n: [0, 0, 0] for n, _ in opps}
    r2010_tally = {n: [0, 0, 0] for n, _ in opps}
    headon_wins = headon_losses = non_headon_wins = non_headon_losses = 0
    avg_ms_by_mode = {"1v1": [], "4p": [], "12p": []}

    for (mode, opp_name, seat_me), rec in zip(meta, recs):
        avg_ms_by_mode[mode].append(rec["avg_ms"][seat_me])
        if mode != "1v1":
            continue
        seat_opp = 1 - seat_me
        km = 10**9 if rec["death_turn"][seat_me] < 0 else rec["death_turn"][seat_me]
        ko = 10**9 if rec["death_turn"][seat_opp] < 0 else rec["death_turn"][seat_opp]
        is_headon_end = (rec["cause"][seat_me] == "headon" or rec["cause"][seat_opp] == "headon")

        if km > ko:
            cur_tally[opp_name][0] += 1
            if is_headon_end:
                headon_wins += 1
                r2010_tally[opp_name][1] += 1
            else:
                non_headon_wins += 1
                r2010_tally[opp_name][0] += 1
        elif km == ko:
            cur_tally[opp_name][1] += 1
            r2010_tally[opp_name][1] += 1
        else:
            cur_tally[opp_name][2] += 1
            if is_headon_end:
                headon_losses += 1
                r2010_tally[opp_name][1] += 1
            else:
                non_headon_losses += 1
                r2010_tally[opp_name][2] += 1

    rows_cur = [(board[n]["modes"]["1v1"]["score"] or 0.0, *cur_tally[n]) for n, _ in opps]
    rows_2010 = [(board[n]["modes"]["1v1"]["score"] or 0.0, *r2010_tally[n]) for n, _ in opps]
    bt_cur = fit_bt(rows_cur)
    bt_2010 = fit_bt(rows_2010)

    w_ms = (0.5 * (sum(avg_ms_by_mode["1v1"]) / len(avg_ms_by_mode["1v1"])) +
            0.3 * (sum(avg_ms_by_mode["4p"]) / len(avg_ms_by_mode["4p"])) +
            0.2 * (sum(avg_ms_by_mode["12p"]) / len(avg_ms_by_mode["12p"])))

    pure_recs = arena.run_games(
        [pure, opp_entries[0]],
        [(2, 6001 + i, [0, 1]) for i in range(6)] + [(2, 6001 + i, [1, 0]) for i in range(6)],
        False, min(6, args.workers),
    )
    pure_ms = sum(r["avg_ms"][i >= 6] for i, r in enumerate(pure_recs)) / len(pure_recs)

    out = {
        "bt_1v1_fast_cur": bt_cur,
        "bt_1v1_fast_2010": bt_2010,
        "headon_wins": headon_wins, "non_headon_wins": non_headon_wins,
        "headon_losses": headon_losses, "non_headon_losses": non_headon_losses,
        "cur_tally": cur_tally, "r2010_tally": r2010_tally,
        "avg_ms_1v1": sum(avg_ms_by_mode["1v1"]) / len(avg_ms_by_mode["1v1"]),
        "avg_ms_4p": sum(avg_ms_by_mode["4p"]) / len(avg_ms_by_mode["4p"]),
        "avg_ms_12p": sum(avg_ms_by_mode["12p"]) / len(avg_ms_by_mode["12p"]),
        "avg_ms_weighted": w_ms,
        "pure_avx512_avg_ms": pure_ms,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path} | bt_cur={bt_cur:+.1f} | bt_2010={bt_2010:+.1f} | avg_ms={w_ms:.2f}ms")


if __name__ == "__main__":
    main()
