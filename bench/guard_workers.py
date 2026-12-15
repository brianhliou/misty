"""Time the two commit guards on one core and on N worker processes, in a real game.

  python bench/guard_workers.py --seed 0 --workers 4 [--budget 5] [--max-plies 60]

Misty (profile v1.6, a flat --budget seconds per move) plays a small EngineV2
opponent. On each Misty move, _commit_material_check and _catastrophe_prune run
TWICE on the same inputs: once with FOW_GUARD_WORKERS unset and once with
FOW_GUARD_WORKERS=N (the order alternates per move). The engine RNG is restored
between the two runs, and the script stops if the two runs commit different
moves or leave the RNG in different states. The game continues with the result.

One line per Misty move: |P|, search seconds, guard seconds on 1 core and on N
workers. Then a summary, and the RSS of the main process and of the workers.
"""

from __future__ import annotations

import argparse
import os
import statistics
import time


def rss_mb(pid="self"):
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--max-plies", type=int, default=60)
    ap.add_argument("--profile", default="v1.6")
    args = ap.parse_args()

    os.environ.pop("FOW_GUARD_WORKERS", None)
    os.environ["FOW_V2_CLOCK_TIME"] = "0"  # a flat budget per move
    for flag in ("FOW_BOTTOMK_LOW_WATERMARK", "FOW_BOTTOMK_APPEND", "FOW_PSTATE_COMPACT"):
        os.environ.setdefault(flag, "1")

    import chess
    import fow_chess.engine_v2 as ev2
    from fow_chess import engine_profile
    from fow_chess.cfr import commit_risk
    from fow_chess.engine_v2 import EngineV2Strategy
    from fow_chess.selfplay import play_game

    # Start the pool before the game, and time it: a live worker pays this once.
    os.environ["FOW_GUARD_WORKERS"] = str(args.workers)
    t = time.perf_counter()
    fen = chess.Board().fen()
    commit_risk.counts([fen] * args.workers, [chess.Board(fen)] * args.workers,
                       [chess.Move.from_uci("e2e4")], chess.WHITE, 300.0)
    pool_start_s = time.perf_counter() - t
    del os.environ["FOW_GUARD_WORKERS"]

    turn = {"one": 0.0, "par": 0.0, "n": 0}

    def both(name):
        inner = getattr(ev2.EngineV2, name)

        def run(self, *a):
            rng0 = self.rng.getstate()
            res = {}
            order = ("one", "par") if turn["n"] % 2 == 0 else ("par", "one")
            for mode in order:
                self.rng.setstate(rng0)
                if mode == "par":
                    os.environ["FOW_GUARD_WORKERS"] = str(args.workers)
                t0 = time.perf_counter()
                move = inner(self, *a)
                turn[mode] += time.perf_counter() - t0
                os.environ.pop("FOW_GUARD_WORKERS", None)
                res[mode] = (move, self.rng.getstate())
            if res["one"] != res["par"]:
                raise SystemExit(f"{name}: 1 core {res['one'][0]} != workers {res['par'][0]}")
            return res["one"][0]

        setattr(ev2.EngineV2, name, run)

    both("_commit_material_check")
    both("_catastrophe_prune")

    misty = engine_profile.PROFILES[args.profile].build_strategy(
        seed=args.seed + 7, time_budget_seconds=args.budget,
        p_max_size=16_000_000, capture_telemetry=False)
    opp = EngineV2Strategy(seed=args.seed + 13, iterations=150, i_sample_size=8,
                           time_budget_seconds=None, p_max_size=1_000_000)

    rows = []
    inner_pick = misty.pick_move

    def pick(view):
        eng = misty._engine
        p = eng.enumerator.size if eng is not None else 0
        turn.update(one=0.0, par=0.0)
        mv = inner_pick(view)
        sol = misty._engine.last_solution
        search = sol.elapsed_seconds if sol is not None else 0.0
        rows.append((len(rows) + 1, p, search, turn["one"], turn["par"], mv.uci()))
        turn["n"] += 1
        print(f"move {rows[-1][0]:>2}  |P| {p:>7}  search {search:5.2f} s  "
              f"guards 1 core {turn['one']:5.2f} s  {args.workers} workers {turn['par']:5.2f} s  "
              f"{mv.uci()}", flush=True)
        return mv

    misty.pick_move = pick
    white, black = (misty, opp) if args.seed % 2 == 0 else (opp, misty)
    res = play_game(white, black, max_plies=args.max_plies, room_id=f"gw-{args.seed}", seed=args.seed)

    one = [r[3] for r in rows]
    par = [r[4] for r in rows]
    heavy = [i for i, r in enumerate(rows) if r[3] >= 0.5]
    pool = commit_risk._POOL[0]
    workers_rss = sum(rss_mb(pid) for pid in pool._processes)
    print(f"\ngame: {res.plies} plies, {res.end_reason}; {len(rows)} Misty moves; "
          f"all guard results identical")
    print(f"guards, sum:  1 core {sum(one):.1f} s, {args.workers} workers {sum(par):.1f} s "
          f"({sum(one) / max(sum(par), 1e-9):.2f}x)")
    print(f"guards, max:  1 core {max(one):.2f} s, {args.workers} workers {max(par):.2f} s")
    if heavy:
        print(f"moves with guards >= 0.5 s on 1 core: {len(heavy)}; median speed-up "
              f"{statistics.median(one[i] / par[i] for i in heavy):.2f}x")
    print(f"move time (search + guards), mean: 1 core "
          f"{statistics.mean(r[2] + r[3] for r in rows):.2f} s, {args.workers} workers "
          f"{statistics.mean(r[2] + r[4] for r in rows):.2f} s; max: 1 core "
          f"{max(r[2] + r[3] for r in rows):.2f} s, {args.workers} workers "
          f"{max(r[2] + r[4] for r in rows):.2f} s")
    print(f"pool start {pool_start_s:.2f} s (once per process); RSS main {rss_mb()} MB, "
          f"{len(pool._processes)} workers {workers_rss} MB")
    misty.close()
    opp.close()


if __name__ == "__main__":
    main()
