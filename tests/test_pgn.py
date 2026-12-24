"""PGN export: python-chess must read back exactly the moves that were played."""

from __future__ import annotations

import io

import chess
import chess.pgn
import pytest
from fow_chess.pgn import FogOfWarBoard
from fow_chess.selfplay import GameResult, TimeControlSpec, _move_to_event, play_game
from fow_chess.strategies import RandomStrategy


def _result(ucis: list[str], winner: str | None = None, end_reason: str = "truncated") -> GameResult:
    """A GameResult for a scripted game, with events built the way play_game builds them."""
    board = chess.Board()
    events = [{"type": "room-created", "at": 0}]
    for ply, uci in enumerate(ucis, start=1):
        move = chess.Move.from_uci(uci)
        events.append({"type": "move-played", "at": ply, "move": _move_to_event(move, board)})
        board.push(move)
    return GameResult(events, len(ucis), winner, end_reason, truncated=end_reason == "truncated")


def _read(pgn: str) -> chess.pgn.Game:
    game = chess.pgn.read_game(io.StringIO(pgn))
    assert game is not None
    assert game.errors == []
    return game


def _ucis(game: chess.pgn.Game) -> list[str]:
    return [move.uci() for move in game.mainline_moves()]


def test_king_capture_round_trips() -> None:
    # 1. e4 f6 2. Qh5+ is ignored by Black, and 3. Qxe8 takes the king.
    ucis = ["e2e4", "f7f6", "d1h5", "a7a6", "h5e8"]
    pgn = _result(ucis, winner="white", end_reason="king-captured").to_pgn()

    assert '[Variant "Fog of War"]' in pgn
    assert '[Result "1-0"]' in pgn
    assert '[Termination "normal"]' in pgn
    assert "2. Qh5 a6 3. Qxe8# 1-0" in pgn
    game = _read(pgn)
    assert _ucis(game) == ucis
    assert game.end().board().king(chess.BLACK) is None


def test_castling_reads_back_as_king_two_squares() -> None:
    ucis = ["g1f3", "b8c6", "g2g3", "b7b6", "f1g2", "c8b7", "e1g1", "e7e6", "a2a3", "d8e7", "a3a4", "e8c8"]
    result = _result(ucis)
    # The event log keeps Mistboard's king-takes-rook form.
    assert result.events[7]["move"] == {"from": "e1", "to": "h1"}

    pgn = result.to_pgn()
    assert "4. O-O " in pgn and "O-O-O *" in pgn
    assert _ucis(_read(pgn)) == ucis


def test_castling_into_an_attack_round_trips() -> None:
    # Black's bishop on c5 attacks g1 once the f2 pawn has gone.
    ucis = ["f2f4", "e7e5", "g1f3", "f8c5", "g2g3", "a7a6", "f1g2", "a6a5", "e1g1", "c5g1"]
    pgn = _result(ucis, winner="black", end_reason="king-captured").to_pgn()

    assert "5. O-O Bxg1# 0-1" in pgn
    assert _ucis(_read(pgn)) == ucis


@pytest.mark.parametrize("seed", range(20))
def test_random_games_round_trip(seed: int) -> None:
    result = play_game(RandomStrategy(seed=seed), RandomStrategy(seed=seed + 100), max_plies=300)
    game = _read(result.to_pgn())

    expected = chess.Board()
    for event in result.events:
        if event["type"] == "move-played":
            move = chess.Move.from_uci(_ucis(game)[expected.ply()])
            assert _move_to_event(move, expected) == event["move"]
            expected.push(move)
    assert expected.ply() == result.plies == len(_ucis(game))


def test_truncated_game_is_unterminated() -> None:
    headers = _read(_result(["e2e4"]).to_pgn()).headers
    assert (headers["Result"], headers["Termination"]) == ("*", "unterminated")


def test_draw_header() -> None:
    headers = _read(_result(["e2e4"], end_reason="draw").to_pgn()).headers
    assert (headers["Result"], headers["Termination"]) == ("1/2-1/2", "normal")


def test_clock_expired_before_any_move() -> None:
    result = play_game(
        RandomStrategy(seed=1),
        RandomStrategy(seed=2),
        time_control=TimeControlSpec(initial_seconds=0, increment_seconds=0),
    )
    game = _read(result.to_pgn())
    assert (game.headers["Result"], game.headers["Termination"]) == ("0-1", "time forfeit")
    assert _ucis(game) == []


def test_disambiguation_counts_pieces_that_standard_chess_would_pin() -> None:
    # The e2 knight is pinned to its king, so standard SAN would call Nbc3 just "Nc3".
    board = FogOfWarBoard("4r1k1/8/8/8/8/8/4N3/1N2K3 w - - 0 1")
    assert board.san(chess.Move.from_uci("b1c3")) == "Nbc3"
    assert board.parse_san("Nec3") == chess.Move.from_uci("e2c3")
