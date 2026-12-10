"""Per-move risk counts for the two commit guards, on one core or on several.

``EngineV2._commit_material_check`` and ``EngineV2._catastrophe_prune`` score
candidate moves over a sample of belief worlds (up to 1000 boards): play the
move, then ask "can the opponent take our king, or win >= cp of material, on the
next ply?". That is pure Python and it runs after the search budget, so on a
heavy-fog position it adds seconds to the move, on one core.

``FOW_GUARD_WORKERS=N`` (N >= 2) splits the worlds over N worker processes. The
counts are integer sums over worlds, so the split gives the same numbers and the
guards commit the same move. Unset, 0 or 1: the single-core path, as before.
"""

from __future__ import annotations

import os

import chess

from .gt_cfr import _SEE_VAL, _max_opponent_material_gain
from .leaf_eval import king_capture_imminent


def move_counts(worlds, moves, perspective, cp, *, net_floor=0.0, king_only=False):
    """``(king_hits, material_hits, material_loss, used)`` for each move in ``moves``.

    ``used``: the worlds where the move is (pseudo-)legal. ``king_hits``: the move
    leaves our king capturable next ply. Else ``material_hits``: the opponent wins
    >= ``cp`` next ply, net of what the move captured (or, with ``net_floor`` > 0,
    a piece >= ``cp`` is at stake and the net loss is >= ``net_floor``);
    ``material_loss`` adds that net loss. ``king_only`` skips the material test.
    """
    out = []
    for m in moves:
        kf = mf = used = 0
        em = 0.0
        for w in worlds:
            if m not in w.pseudo_legal_moves and m not in w.legal_moves:
                continue
            used += 1
            # Credit the piece m captures in this world: Rxf2 winning a queen then
            # losing the rook is +9-5, not a hang. _max_opponent_material_gain sees
            # only the recapture, so without the credit the guards veto winning
            # captures (the engine declined Rxf2/Qxc2, games 56f30e52/57d77bdc).
            victim = w.piece_at(m.to_square)
            cap_val = _SEE_VAL[victim.piece_type] if victim else 0
            w2 = w.copy()
            try:
                w2.push(m)
            except Exception:
                pc = w2.piece_at(m.from_square)
                if pc is None:
                    used -= 1
                    continue
                w2.remove_piece_at(m.from_square)
                w2.set_piece_at(m.to_square, pc)
                w2.turn = not w2.turn
            if king_capture_imminent(w2, perspective) is not None:
                kf += 1
            elif not king_only:
                gross = _max_opponent_material_gain(w2, perspective, cp)
                loss = gross - cap_val
                if loss >= cp or (net_floor > 0 and gross >= cp and loss >= net_floor):
                    mf += 1
                    em += loss
        out.append((kf, mf, em, used))
    return out


def _move_counts_from_fens(fens, moves, perspective, cp, net_floor, king_only):
    worlds = [chess.Board(f) for f in fens]
    return move_counts(worlds, moves, perspective, cp, net_floor=net_floor, king_only=king_only)


_POOL = None  # (executor, workers), made on first use


def _pool():
    try:
        n = int(os.environ.get("FOW_GUARD_WORKERS") or 0)
    except ValueError:
        n = 0
    if n < 2:
        return None, 0
    global _POOL
    if _POOL is None or _POOL[1] != n:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        if _POOL is not None:
            _POOL[0].shutdown(wait=False)
        # Not "fork": the engine process has Rust threads and a Stockfish child.
        method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
        _POOL = (ProcessPoolExecutor(n, mp_context=mp.get_context(method)), n)
    return _POOL


def counts(fens, worlds, moves, perspective, cp, *, net_floor=0.0, king_only=False):
    """``move_counts(worlds, ...)``; split over FOW_GUARD_WORKERS processes when set.

    ``worlds[i]`` is ``chess.Board(fens[i])``. If the pool fails, the counts are
    made on this core, so a guard never drops for a pool error.
    """
    global _POOL
    pool, n = _pool()
    n = min(n, len(fens))
    if pool is not None and n >= 2 and moves:
        size = -(-len(fens) // n)
        try:
            futures = [
                pool.submit(_move_counts_from_fens, fens[i:i + size], moves,
                            perspective, cp, net_floor, king_only)
                for i in range(0, len(fens), size)
            ]
            parts = [f.result() for f in futures]
            return [tuple(map(sum, zip(*per_chunk))) for per_chunk in zip(*parts)]
        except Exception:
            pool.shutdown(wait=False, cancel_futures=True)
            _POOL = None
    return move_counts(worlds, moves, perspective, cp, net_floor=net_floor, king_only=king_only)
