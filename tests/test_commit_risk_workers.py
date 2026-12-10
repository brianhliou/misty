"""FOW_GUARD_WORKERS: the commit guards on several processes give the same counts
and commit the same move as on one core."""
import random

import chess
import pytest

from fow_chess.cfr import commit_risk
from fow_chess.engine_v2 import EngineV2


def _random_worlds(n, seed=7):
    rng, fens = random.Random(seed), []
    while len(fens) < n:
        b = chess.Board()
        for _ in range(rng.randint(10, 40)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if not b.is_game_over() and b.turn == chess.WHITE:
            fens.append(b.fen())
    return fens


class _FakeEnum:
    def __init__(self, fens):
        self._fens = fens
        self.size = len(fens)

    def sample_root_fens(self, n, rng):
        return self._fens[:n]


def _engine(fens):
    eng = object.__new__(EngineV2)
    eng.perspective = chess.WHITE
    eng.enumerator = _FakeEnum(fens)
    eng.rng = random.Random(0)
    eng._hv_prune_frac = None
    eng._hv_prune_adaptive = True
    eng._hv_prune_tau = 12.0
    eng._hv_prune_pref = 100.0
    eng._hv_prune_pmax = 8.0
    eng._hv_prune_king_floor = 0.02
    return eng


FENS = _random_worlds(120)
# Moves from several worlds: legal in some worlds, not in others.
MOVES = list({m.uci(): m for f in FENS[:6] for m in chess.Board(f).legal_moves}.values())


@pytest.fixture
def workers(monkeypatch):
    def use(n):
        monkeypatch.setenv("FOW_GUARD_WORKERS", str(n))
    return use


@pytest.mark.parametrize("net_floor,king_only", [(0.0, False), (300.0, False), (0.0, True)])
def test_split_counts_equal_one_core(workers, net_floor, king_only):
    worlds = [chess.Board(f) for f in FENS]
    one = commit_risk.move_counts(worlds, MOVES, chess.WHITE, 300.0,
                                  net_floor=net_floor, king_only=king_only)
    workers(4)
    split = commit_risk.counts(FENS, worlds, MOVES, chess.WHITE, 300.0,
                               net_floor=net_floor, king_only=king_only)
    assert split == one
    assert any(c[0] for c in one) and any(c[3] < len(FENS) for c in one)
    assert king_only or any(c[1] for c in one)


def _guards(fens, monkeypatch):
    monkeypatch.setenv("FOW_COMMIT_KING_GAP", "0.2")
    monkeypatch.setenv("FOW_COMMIT_VALUE_GAP", "0.3")
    monkeypatch.setenv("FOW_HV_PRUNE_NET_FLOOR", "300")
    eng = _engine(fens)
    rng = random.Random(3)
    out, switched = [], 0
    for start in range(0, 60, 3):
        moves = MOVES[start:start + 12]
        avals = {m: rng.uniform(-1, 1) for m in moves}
        strategy = {m: 1.0 / len(moves) for m in moves}
        best = max(avals, key=avals.get)
        guarded = eng._commit_material_check(best, avals)
        pruned = eng._catastrophe_prune(guarded, avals, 0.0, strategy)
        out += [guarded, pruned]
        switched += (guarded != best) + (pruned != guarded)
    return out, eng.rng.getstate(), switched


def test_guards_commit_same_moves(workers, monkeypatch):
    workers(0)
    one = _guards(FENS, monkeypatch)
    assert one[2] >= 5  # the guards really switch moves in this set
    workers(4)
    assert _guards(FENS, monkeypatch) == one


def test_pool_error_falls_back_to_one_core(workers, monkeypatch):
    class Broken:
        def submit(self, *a, **k):
            raise RuntimeError("pool down")

        def shutdown(self, *a, **k):
            pass

    worlds = [chess.Board(f) for f in FENS]
    one = commit_risk.move_counts(worlds, MOVES, chess.WHITE, 300.0)
    workers(4)
    monkeypatch.setattr(commit_risk, "_POOL", (Broken(), 4))
    assert commit_risk.counts(FENS, worlds, MOVES, chess.WHITE, 300.0) == one
    assert commit_risk._POOL is None
