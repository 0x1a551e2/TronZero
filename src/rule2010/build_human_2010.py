"""build_human_2010.py — Faithfully wrap 2010 Google AI Challenge top human C++ bots into tron.hpp decide().

Zero algorithmic changes to search/evaluation — only adapts stdin/stdout map parsing to tron::State
(with 1-cell '#' border matching 2010 map format) and Linux SIGALRM timeout to Windows budget_left() / chrono.
"""
from pathlib import Path

BASE = Path(__file__).resolve().parent / "human_2010"
OUT = BASE / "wrapped"
OUT.mkdir(parents=True, exist_ok=True)

BUDGET_FLAG_CODE = r"""
#include <chrono>
#include <cstdint>
namespace human_adapt {
struct BudgetFlag {
    mutable uint32_t cnt = 0;
    mutable bool hit = false;
    double custom_ms = -1.0; // <0 => use tron::budget_left() < margin; >0 => wall ms
    double margin_ms = 3.5;
    std::chrono::steady_clock::time_point t0;
    void reset(double ms = -1.0, double margin = 3.5) {
        cnt = 0;
        hit = false;
        custom_ms = ms;
        margin_ms = margin;
        if (ms > 0.0) t0 = std::chrono::steady_clock::now();
    }
    inline operator bool() const {
        if (hit) return true;
        if ((++cnt & 7u) == 0u) {
            if (custom_ms > 0.0) {
                double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (dt >= custom_ms) hit = true;
            } else {
                if (tron::budget_left() < margin_ms) hit = true;
            }
        }
        return hit;
    }
};
} // namespace human_adapt
"""


def split_includes(txt: str):
    incs, body = [], []
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("#include <"):
            if s not in ('#include <sys/time.h>', '#include <signal.h>', '#include <unistd.h>', '#include <fcntl.h>', '#include <ext/hash_map>'):
                incs.append(line)
        else:
            body.append(line)
    return "\n".join(incs), "\n".join(body)


def build_a1k0n(custom_ms: float, out_name: str):
    art = (BASE / "a1k0n" / "artictbl.h").read_text(encoding="utf-8")
    src = (BASE / "a1k0n" / "MyTronBot.cc").read_text(encoding="utf-8")

    # Strip headers we replace or don't exist on MinGW
    src = src.replace('#include "artictbl.h"', art)
    src = src.replace('#define VERBOSE 2', '#define VERBOSE 0')
    # Replace timing block cleanly
    old_timer = """// {{{ run timing
long _get_time()
{
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_usec + tv.tv_sec*1000000;
}

static long _timer, _timeout;
static volatile bool _timed_out = false;
static int _ab_runs=0;
static int _spacefill_runs=0;

static void _alrm_handler(int sig) { _timed_out = true; }

static void reset_timer(long t)
{
  _timer = _get_time();
  itimerval timer;
  memset(&timer, 0, sizeof(timer));
  timer.it_value.tv_sec = t/1000000;
  timer.it_value.tv_usec = t%1000000;
  setitimer(ITIMER_REAL, &timer, NULL);
  _timed_out = false;
  _ab_runs = 0;
  _spacefill_runs = 0;
  _timeout = t;
}

static long elapsed_time() { return _get_time() - _timer; }
// }}}"""
    assert old_timer in src, "a1k0n timer block not found"
    new_timer = """// {{{ run timing (adapted to Windows tron::budget_left / chrono)
static human_adapt::BudgetFlag _timed_out;
static int _ab_runs = 0;
static int _spacefill_runs = 0;
static void reset_timer_adapt(double custom_ms) {
  _timed_out.reset(custom_ms, 3.5);
  _ab_runs = 0;
  _spacefill_runs = 0;
}
// }}}"""
    src = src.replace(old_timer, new_timer)

    # Remove original main()
    idx_main = src.index("int main(int argc, char **argv)")
    src = src[:idx_main]
    incs, body = split_includes(src)

    wrapper = f'''// Faithful Windows/tron.hpp adapter for a1k0n (2010 Google AI Challenge #1 Champion)
// custom_ms = {custom_ms} (<0 means exact tron::budget_left() 50ms CPU budget)
#include "tron.hpp"
{incs}
{BUDGET_FLAG_CODE}
namespace a1k0n_bot {{
{body}

static void load_state(const tron::State& s) {{
  const int mw = s.W + 2, mh = s.H + 2;
  if (!M.map) {{
    M.resize(mw, mh);
    dp0.resize(mw, mh);
    dp1.resize(mw, mh);
    num.resize(mw, mh);
    low.resize(mw, mh);
    articd.resize(mw, mh);
    memset(_killer, 0, sizeof(_killer));
  }}
  for (int x = 0; x < mw; ++x) {{ M(x, 0) = 1; M(x, mh - 1) = 1; }}
  for (int y = 0; y < mh; ++y) {{ M(0, y) = 1; M(mw - 1, y) = 1; }}
  for (int y = 0; y < s.H; ++y) {{
    for (int x = 0; x < s.W; ++x) {{
      M(x + 1, y + 1) = (s.cell[y][x] == tron::EMPTY) ? 0 : 1;
    }}
  }}
  int me = s.me;
  int opp = 1 - me;
  if (s.N > 2) {{
    int bestd = 1e9;
    for (int k = 0; k < s.N; ++k) {{
      if (k == me || !s.alive[k]) continue;
      int d = abs(s.x[k] - s.x[me]) + abs(s.y[k] - s.y[me]);
      if (d < bestd) {{ bestd = d; opp = k; }}
    }}
  }}
  curstate.p[0] = position(s.x[me] + 1, s.y[me] + 1);
  curstate.p[1] = position(s.x[opp] + 1, s.y[opp] + 1);
  curstate.m[0] = 0;
  curstate.m[1] = 0;
  M(curstate.p[0]) = 0;
  M(curstate.p[1]) = 0;
}}

}} // namespace a1k0n_bot

int decide(const tron::State& s) {{
  a1k0n_bot::load_state(s);
  double limit = {custom_ms:.1f};
  a1k0n_bot::reset_timer_adapt(limit);
  int m = a1k0n_bot::next_move();
  int gac_dir = a1k0n_bot::move_permute[m]; // 1=N(U), 2=E(R), 3=S(D), 4=W(L)
  int d = gac_dir - 1;
  if (d >= 0 && d < 4 && tron::can_move(s, s.me, d)) return d;
  for (int k = 0; k < 4; ++k) if (tron::can_move(s, s.me, k)) return k;
  return s.last_dir[s.me];
}}
'''
    (OUT / out_name).write_text(wrapper, encoding="utf-8")
    print(f"Wrote {out_name}")


def build_ebrahim(custom_ms: float, out_name: str):
    maph = (BASE / "ebrahim" / "Map.h").read_text(encoding="utf-8")
    src = (BASE / "ebrahim" / "MyTronBot.cc").read_text(encoding="utf-8")

    maph = maph.replace(
        "Map()\n\t{\n\t\tread_from_file(stdin);\n\t}",
        """Map() {}
\tvoid load_from_tron(const tron::State& s) {
\t\twidth = s.W + 2; height = s.H + 2;
\t\tmemset(map, 0, sizeof(map));
\t\tfor (int x = 0; x < width; ++x) { map[x][0] = true; map[x][height - 1] = true; }
\t\tfor (int y = 0; y < height; ++y) { map[0][y] = true; map[width - 1][y] = true; }
\t\tfor (int y = 0; y < s.H; ++y)
\t\t\tfor (int x = 0; x < s.W; ++x)
\t\t\t\tmap[x + 1][y + 1] = (s.cell[y][x] != tron::EMPTY);
\t\tint me = s.me, opp = 1 - me;
\t\tplayer_one_x = s.x[me] + 1; player_one_y = s.y[me] + 1;
\t\tplayer_two_x = s.x[opp] + 1; player_two_y = s.y[opp] + 1;
\t\tmap[player_one_x][player_one_y] = false;
\t\tmap[player_two_x][player_two_y] = false;
\t}""",
    )

    src = src.replace('#include "Map.h"', maph)
    src = src.replace('#define LOG 1', '#define LOG 0')
    src = src.replace('INFINITY', 'EB_INF')
    src = src.replace('__gnu_cxx::hash_map', 'std::unordered_map')
    src = src.replace('static bool timed_out = false;', 'static human_adapt::BudgetFlag timed_out;')
    src = src.replace(
        'hash ^= (map[x] << x) | (map[x] >> (64 - x));',
        'hash ^= (x == 0) ? map[x] : ((map[x] << x) | (map[x] >> (64 - x)));'
    )
    idx = src.index('void timeout_handler')
    src = src[:idx]
    incs, body = split_includes(src)

    wrapper = f'''// Faithful Windows/tron.hpp adapter for ebrahim (2010 Google AI Challenge #7)
#include "tron.hpp"
#include <unordered_map>
{incs}
{BUDGET_FLAG_CODE}
namespace ebrahim_bot {{
{body}
}} // namespace ebrahim_bot

int decide(const tron::State& s) {{
  ebrahim_bot::Map m;
  m.load_from_tron(s);
  ebrahim_bot::timed_out.reset({custom_ms:.1f}, 3.5);
  ebrahim_bot::AlphaBeta ab(m);
  int d = ab.run(); // 0=N(U), 1=E(R), 2=S(D), 3=W(L)
  if (d >= 0 && d < 4 && tron::can_move(s, s.me, d)) return d;
  for (int k = 0; k < 4; ++k) if (tron::can_move(s, s.me, k)) return k;
  return s.last_dir[s.me];
}}
'''
    (OUT / out_name).write_text(wrapper, encoding="utf-8")
    print(f"Wrote {out_name}")


def build_grogers(custom_ms: float, out_name: str):
    pos_h = (BASE / "grogers" / "position.h").read_text(encoding="utf-8")
    map_h = (BASE / "grogers" / "Map.h").read_text(encoding="utf-8")
    md_h = (BASE / "grogers" / "MoveDeciders.h").read_text(encoding="utf-8")
    map_cc = (BASE / "grogers" / "Map.cc").read_text(encoding="utf-8")
    reach_cc = (BASE / "grogers" / "ReachableSquares.cc").read_text(encoding="utf-8")
    iso_cc = (BASE / "grogers" / "OpponentIsolated.cc").read_text(encoding="utf-8")
    tree_cc = (BASE / "grogers" / "GameTree.cc").read_text(encoding="utf-8")

    def strip_all_inc(txt):
        out = []
        for line in txt.splitlines():
            s = line.strip()
            if s.startswith('#include '):
                continue
            out.append(line)
        return "\n".join(out)

    pos_h = strip_all_inc(pos_h)
    map_h = strip_all_inc(map_h).replace("bool readFromFile(FILE *file_handle);", "bool loadFromTron(const tron::State& s);")
    md_h = strip_all_inc(md_h).replace("extern volatile bool time_expired;", "extern human_adapt::BudgetFlag time_expired;")
    map_cc = strip_all_inc(map_cc)
    old_z = """    int fd = open("/dev/urandom", O_RDONLY);

    if (fd == -1) {
        perror("failed to open /dev/urandom for reading");
        exit(1);
    }

    read(fd, &wall_hashes.front(), width*height*sizeof(HASH_TYPE));
    read(fd, &player_hashes[0].front(), width*height*sizeof(HASH_TYPE));
    read(fd, &player_hashes[1].front(), width*height*sizeof(HASH_TYPE));

    close(fd);"""
    assert old_z in map_cc
    new_z = """    std::mt19937_64 rng(0x2010A1C0ULL);
    for (auto &v : wall_hashes) v = rng();
    for (auto &v : player_hashes[0]) v = rng();
    for (auto &v : player_hashes[1]) v = rng();"""
    map_cc = map_cc.replace(old_z, new_z)
    idx_rf = map_cc.index("bool Map::readFromFile")
    map_cc = map_cc[:idx_rf] + """
bool Map::loadFromTron(const tron::State& s) {
    width = s.W + 2;
    height = s.H + 2;
    static bool first_time = true;
    if (first_time) { zobrist_init(); first_time = false; }
    current_hash = 0;
    is_wall.assign(width * height, false);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            position pos(x, y);
            bool w = (x == 0 || x == width - 1 || y == 0 || y == height - 1) || (s.cell[y - 1][x - 1] != tron::EMPTY);
            if (w) {
                is_wall[index(pos)] = true;
                current_hash ^= wall_hashes[index(pos)];
            }
        }
    }
    int me = s.me, opp = 1 - me;
    player_pos[0] = position(s.x[me] + 1, s.y[me] + 1);
    player_pos[1] = position(s.x[opp] + 1, s.y[opp] + 1);
    is_wall[index(player_pos[0])] = true;
    is_wall[index(player_pos[1])] = true;
    current_hash ^= player_hashes[0][index(player_pos[0])];
    current_hash ^= player_hashes[1][index(player_pos[1])];
    return true;
}
"""
    reach_cc = strip_all_inc(reach_cc)
    iso_cc = strip_all_inc(iso_cc)
    tree_cc = strip_all_inc(tree_cc)

    wrapper = f'''// Faithful Windows/tron.hpp adapter for grogers (2010 Google AI Challenge #11)
#include "tron.hpp"
#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <list>
#include <map>
#include <queue>
#include <random>
#include <set>
#include <stdint.h>
#include <string>
#include <utility>
#include <vector>
{BUDGET_FLAG_CODE}
namespace grogers_bot {{
human_adapt::BudgetFlag time_expired;
{pos_h}
{map_h}
{md_h}
{map_cc}
{reach_cc}
{iso_cc}
{tree_cc}
}} // namespace grogers_bot

int decide(const tron::State& s) {{
  grogers_bot::Map m;
  m.loadFromTron(s);
  grogers_bot::time_expired.reset({custom_ms:.1f}, 3.5);
  grogers_bot::Direction dir = grogers_bot::isOpponentIsolated(m)
      ? grogers_bot::decideMoveIsolatedFromOpponent(m)
      : grogers_bot::decideMoveMinimax(m);
  int d = 0;
  switch (dir) {{
    case grogers_bot::NORTH: d = tron::U; break;
    case grogers_bot::EAST:  d = tron::R; break;
    case grogers_bot::SOUTH: d = tron::D; break;
    case grogers_bot::WEST:  d = tron::L; break;
  }}
  if (tron::can_move(s, s.me, d)) return d;
  for (int k = 0; k < 4; ++k) if (tron::can_move(s, s.me, k)) return k;
  return s.last_dir[s.me];
}}
'''
    (OUT / out_name).write_text(wrapper, encoding="utf-8")
    print(f"Wrote {out_name}")


if __name__ == "__main__":
    build_a1k0n(-1.0, "a1k0n_50ms.cpp")
    build_a1k0n(250.0, "a1k0n_250ms.cpp")
    build_a1k0n(950.0, "a1k0n_1000ms.cpp")
    build_ebrahim(-1.0, "ebrahim_50ms.cpp")
    build_grogers(-1.0, "grogers_50ms.cpp")
    print("All 2010 human bots built successfully!")
