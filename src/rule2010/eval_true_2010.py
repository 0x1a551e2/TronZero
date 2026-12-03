"""eval_true_2010.py — True 2010-rule (head-on = both die / draw) benchmark harness using judge_2010.exe.

Runs ALL opponents via DLL mode (judge_2010.exe passes authoritative 2010-rule tron::State directly into every bot's
tronbot_decide every turn, so there is ZERO state desync across 1v1, 4p, and 12p, including sparring_hard.dll!).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent
TRON_DIR = Path(os.environ.get("MEOW_TRON_DIR", str(HERE.parent.parent))).resolve()
WS = TRON_DIR / "workspace"
JUDGE_2010 = HERE / "judge_2010.exe"

sys.path.insert(0, str(WS))
sys.path.insert(0, str(TRON_DIR))
import arena
import challenge


def run_games_2010(entries, games, workers=8):
    progs = [None] * len(entries)
    with ThreadPoolExecutor(4) as pool:
        for i, p in enumerate(pool.map(lambda e: e.program(formal=False), entries)):
            progs[i] = p
    lines = [f"BOT {i} {p.resolve()}" for i, p in enumerate(progs)]
    lines += [f"GAME {g} {n} {seed} {' '.join(map(str, seats))}" for g, (n, seed, seats) in enumerate(games)]
    cmd = [str(JUDGE_2010), "run", "fast", "--workers", str(workers), "--tmp", str(WS / "build" / "dll_2010")]
    r = subprocess.run(cmd, input="\n".join(lines) + "\n", capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    out = [None] * len(games)
    for line in r.stdout.splitlines():
        if line.startswith("X "):
            raise RuntimeError(line[2:])
        if line.startswith("{"):
            rec = json.loads(line)
            out[rec["id"]] = rec
    if r.returncode != 0 or any(o is None for o in out):
        raise RuntimeError(f"judge_2010 failed (rc={r.returncode}): {r.stderr[-2000:]}")
    return out


def cmd_h2h(botA: str, botB: str, n2: int, n4: int, seed: int, workers: int, out_json: str | None):
    eA, eB = arena.Entry(botA), arena.Entry(botB)
    entries = [eA, eB]
    games, meta = [], []
    # 1v1 paired maps
    for i in range(n2 // 2):
        games.append((2, seed + i, [0, 1]))
        meta.append(("1v1", 0))
        games.append((2, seed + i, [1, 0]))
        meta.append(("1v1", 1))
    # 4p balanced 2v2 (2 copies of A vs 2 copies of B, rotating seats)
    for i in range(n4 // 2):
        games.append((4, seed + 500 + i, [0, 1, 0, 1]))
        meta.append(("4p", [0, 2]))
        games.append((4, seed + 500 + i, [1, 0, 1, 0]))
        meta.append(("4p", [1, 3]))

    t0 = time.time()
    recs = run_games_2010(entries, games, workers=workers)
    dt = time.time() - t0

    res = {"botA": botA, "botB": botB, "time_s": round(dt, 1)}
    # 1v1 stats
    w = d = l = headon_draws = 0
    a_max = a_avg = b_max = b_avg = 0.0
    a_to = b_to = 0
    cnt2 = 0
    for (m, seatA), r in zip(meta, recs):
        if m != "1v1":
            continue
        cnt2 += 1
        seatB = 1 - seatA
        sc = arena.scores(r)
        if sc[seatA] > 0.75:
            w += 1
        elif sc[seatA] < 0.25:
            l += 1
        else:
            d += 1
            if r["cause"][seatA] == "headon" and r["cause"][seatB] == "headon":
                headon_draws += 1
        a_max = max(a_max, r["max_ms"][seatA])
        b_max = max(b_max, r["max_ms"][seatB])
        a_avg += r["avg_ms"][seatA]
        b_avg += r["avg_ms"][seatB]
        a_to += r["timeouts"][seatA]
        b_to += r["timeouts"][seatB]

    sc2 = (w + 0.5 * d) / max(1, cnt2)
    elo2 = 400.0 * math.log10(max(1e-4, sc2) / max(1e-4, 1.0 - sc2))
    print(f"\n=== TRUE 2010-RULE HEAD-TO-HEAD ({dt:.1f}s) ===")
    print(f"A: {eA.name}  vs  B: {eB.name}")
    print(f"1v1 ({cnt2} games): {w}W - {d}D - {l}L  (scoreA={sc2:.3f}, Elo={elo2:+.1f} | head-on draws={headon_draws})")
    print(f"  CPU A: avg={a_avg/max(1,cnt2):.1f}ms max={a_max:.1f}ms to={a_to} | CPU B: avg={b_avg/max(1,cnt2):.1f}ms max={b_max:.1f}ms to={b_to}")
    res["1v1"] = {
        "games": cnt2, "W": w, "D": d, "L": l, "headon_draws": headon_draws,
        "scoreA": round(sc2, 4), "elo": round(elo2, 1),
        "cpuA_avg": round(a_avg / max(1, cnt2), 2), "cpuA_max": round(a_max, 2), "toA": a_to,
        "cpuB_avg": round(b_avg / max(1, cnt2), 2), "cpuB_max": round(b_max, 2), "toB": b_to,
    }

    if n4 > 0:
        sA_list, sB_list = [], []
        for (m, seatsA), r in zip(meta, recs):
            if m != "4p":
                continue
            sc = arena.scores(r)
            sA_list.append(sum(sc[s] for s in seatsA) / len(seatsA))
            seatsB = [k for k in range(4) if k not in seatsA]
            sB_list.append(sum(sc[s] for s in seatsB) / len(seatsB))
        avgA4 = sum(sA_list) / len(sA_list)
        avgB4 = sum(sB_list) / len(sB_list)
        print(f"4p 2v2 ({len(sA_list)} games): avgScoreA={avgA4:.3f} vs avgScoreB={avgB4:.3f} (diff={avgA4-avgB4:+.3f})")
        res["4p"] = {"games": len(sA_list), "scoreA": round(avgA4, 4), "scoreB": round(avgB4, 4)}

    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_gauntlet(bot: str, full: bool, workers: int, out_json: str | None):
    names = list(challenge.OPPONENTS)
    games = challenge.schedule(names, full)
    entries = [arena.Entry(bot)] + [
        arena.Entry(str(TRON_DIR / p)) if p else arena.Entry(n)
        for n, p in challenge.OPPONENTS.items()
    ]
    index = {"me": 0, **{n: i + 1 for i, n in enumerate(names)}}
    raw_games = [(n, seed, [index[s] for s in seats]) for _, n, seed, seats in games]

    t0 = time.time()
    print(f"Running TRUE 2010-rule gauntlet ({len(games)} games, workers={workers}) for {bot} ...", flush=True)
    recs = run_games_2010(entries, raw_games, workers=workers)
    dt = time.time() - t0

    board = json.loads((TRON_DIR / "results" / "results.json").read_text(encoding="utf-8"))["boards"]["强对手榜"]["score"]
    table = board["table"]

    tally = {m: {n: [0, 0, 0] for n in names} for m in challenge.MODES}
    mode_scores = {m: [] for m in challenge.MODES}
    headon_1v1_draws = 0
    total_1v1 = 0
    my_causes = {}
    stats = {"timeouts": 0, "invalid": 0, "crash": 0, "first": 0.0, "max": 0.0, "avg_sum": 0.0, "games": len(games)}

    for (mode, n, seed, seats), r in zip(games, recs):
        key = [10 ** 9 if d < 0 else d for d in r["death_turn"]]
        me = seats.index("me")
        sc = arena.scores(r)
        mode_scores[mode].append(sc[me])
        my_causes[r["cause"][me]] = my_causes.get(r["cause"][me], 0) + 1
        if mode == "1v1":
            total_1v1 += 1
            opp = 1 - me
            if key[me] == key[opp] and r["cause"][me] == "headon" and r["cause"][opp] == "headon":
                headon_1v1_draws += 1
        for j, opp in enumerate(seats):
            if j == me:
                continue
            t = tally[mode][opp]
            t[0 if key[me] > key[j] else 1 if key[me] == key[j] else 2] += 1
        stats["timeouts"] += r["timeouts"][me]
        stats["invalid"] += r["invalid"][me]
        stats["crash"] += int(r["crash_turn"][me] >= 0)
        stats["first"] = max(stats["first"], r["first_ms"][me])
        stats["max"] = max(stats["max"], r["max_ms"][me])
        stats["avg_sum"] += r["avg_ms"][me]

    ratings = {}
    for m in challenge.MODES:
        rows = [(table[n]["modes"][m]["score"] or 0.0, *tally[m][n]) for n in names if sum(tally[m][n])]
        ratings[m] = challenge.fit(rows)
    total = sum(w * ratings[m] for m, w in challenge.MODES.items())
    avg_ms = stats["avg_sum"] / max(1, stats["games"])

    w1 = sum(tally["1v1"][n][0] for n in names)
    d1 = sum(tally["1v1"][n][1] for n in names)
    l1 = sum(tally["1v1"][n][2] for n in names)

    print(f"\n=== TRUE 2010-RULE GAUNTLET DONE ({dt:.1f}s, {len(games)} games) ===")
    print(f"Bot: {bot}")
    print(f"1v1 W-D-L: {w1}-{d1}-{l1} (win+0.5draw={(w1+0.5*d1)/max(1,total_1v1):.3f}, head-on draws={headon_1v1_draws})")
    print(f"Avg Rank Score: 1v1={sum(mode_scores['1v1'])/len(mode_scores['1v1']):.4f} | "
          f"4p={sum(mode_scores['3-4'])/len(mode_scores['3-4']):.4f} | "
          f"12p={sum(mode_scores['12'])/len(mode_scores['12']):.4f}")
    print(f"BT Rating (ref scale): 1v1={ratings['1v1']:+.1f} | 4p={ratings['3-4']:+.1f} | 12p={ratings['12']:+.1f} | Total={total:+.1f}")
    print(f"CPU: first={stats['first']:.1f}ms, avg={avg_ms:.1f}ms, max={stats['max']:.1f}ms | to={stats['timeouts']} inv={stats['invalid']} crash={stats['crash']}")
    print(f"Causes: {my_causes}")
    print("\n| Opponent | 1v1 W-D-L | 4p W-D-L | 12p W-D-L |")
    print("|---|---|---|---|")
    for n in names:
        c = ["-".join(map(str, tally[m][n])) for m in ("1v1", "3-4", "12")]
        print(f"| {n} | {c[0]} | {c[1]} | {c[2]} |")

    if out_json:
        doc = {
            "bot": bot, "rule": "2010", "games": len(games), "time_s": round(dt, 1),
            "1v1_wdl": [w1, d1, l1], "headon_1v1_draws": headon_1v1_draws,
            "avg_rank_score": {m: round(sum(v)/len(v), 4) for m, v in mode_scores.items()},
            "bt_ratings_ref": {m: round(v, 2) for m, v in ratings.items()},
            "bt_total_ref": round(total, 2),
            "cpu": {"first_ms": round(stats["first"], 2), "avg_ms": round(avg_ms, 2), "max_ms": round(stats["max"], 2),
                    "timeouts": stats["timeouts"], "invalid": stats["invalid"], "crash": stats["crash"]},
            "causes": my_causes,
            "tally": tally,
        }
        Path(out_json).write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("h2h")
    p1.add_argument("botA")
    p1.add_argument("botB")
    p1.add_argument("--n2", type=int, default=80)
    p1.add_argument("--n4", type=int, default=32)
    p1.add_argument("--seed", type=int, default=88000)
    p1.add_argument("--workers", type=int, default=8)
    p1.add_argument("--out")

    p2 = sub.add_parser("gauntlet")
    p2.add_argument("bot")
    p2.add_argument("--full", action="store_true")
    p2.add_argument("--workers", type=int, default=8)
    p2.add_argument("--out")

    args = ap.parse_args()
    if args.cmd == "h2h":
        cmd_h2h(args.botA, args.botB, args.n2, args.n4, args.seed, args.workers, args.out)
    else:
        cmd_gauntlet(args.bot, args.full, args.workers, args.out)


if __name__ == "__main__":
    main()
