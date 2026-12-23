"""PGN export for fog-of-war games.

Fog of war has no check: a king may stay in, move into or castle into an attack, and the
game ends when it is captured. SAN is defined in terms of legal moves, so python-chess's
standard board can neither write nor read such a game. `FogOfWarBoard` treats every
fog-of-war move as legal. It is registered under the PGN variant name "Fog of War", so once
this module is imported `chess.pgn.read_game` replays an exported game like any other.

Two notational choices:

- Castling is written O-O / O-O-O and read back as python-chess's king-two-squares move.
  The king-takes-rook form in the event log is Mistboard's own.
- A king capture is written as a capture of the king's square with python-chess's
  variant-win suffix (`Qxe8#`), the way it writes an exploded king in Atomic. No other
  move gets a `+` or `#`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterator

import chess
import chess.pgn
import chess.variant

from .event_log import replay_canonical
from .rules import ChessRules

if TYPE_CHECKING:
    from .selfplay import GameResult

VARIANT_NAME = "Fog of War"

# PGN standard section 9.8.1 values. Reasons not listed ended by the rules of the game.
_TERMINATIONS = {
    "clock-expired": "time forfeit",
    "truncated": "unterminated",
}

_RULES = ChessRules()


class FogOfWarBoard(chess.Board):
    """A board on which every fog-of-war move is legal and nothing is ever check."""

    aliases = [VARIANT_NAME, "Dark Chess"]
    uci_variant = "fogofwar"
    xboard_variant = "fogofwar"

    def generate_legal_moves(
        self, from_mask: chess.Bitboard = chess.BB_ALL, to_mask: chess.Bitboard = chess.BB_ALL
    ) -> Iterator[chess.Move]:
        if self.is_variant_end():
            return
        for move in _RULES.pseudo_legal_moves(self):
            if chess.BB_SQUARES[move.from_square] & from_mask and chess.BB_SQUARES[move.to_square] & to_mask:
                yield move

    def generate_castling_moves(
        self, from_mask: chess.Bitboard = chess.BB_ALL, to_mask: chess.Bitboard = chess.BB_ALL
    ) -> Iterator[chess.Move]:
        # Overridden for `parse_san`, which looks O-O up here. ChessRules needs the standard
        # castles from a plain board, or the two would call each other forever.
        for move in _RULES.pseudo_legal_moves(chess.Board(self.fen())):
            if (
                self.is_castling(move)
                and chess.BB_SQUARES[move.from_square] & from_mask
                and chess.BB_SQUARES[move.to_square] & to_mask
            ):
                yield move

    def is_legal(self, move: chess.Move) -> bool:
        return move in self.generate_legal_moves()

    def checkers_mask(self) -> chess.Bitboard:
        return chess.BB_EMPTY

    def is_variant_end(self) -> bool:
        return self.king(chess.WHITE) is None or self.king(chess.BLACK) is None

    def is_variant_win(self) -> bool:
        return self.king(self.turn) is not None and self.king(not self.turn) is None

    def is_variant_loss(self) -> bool:
        return self.king(self.turn) is None and self.king(not self.turn) is not None


# `chess.pgn` resolves the [Variant] header through this list.
if FogOfWarBoard not in chess.variant.VARIANTS:
    chess.variant.VARIANTS.append(FogOfWarBoard)


def game_to_pgn(result: GameResult) -> str:
    """The game as PGN text. Raises NotImplementedError for non-standard starts."""
    game = chess.pgn.Game()
    game.setup(FogOfWarBoard())
    game.headers["Variant"] = VARIANT_NAME

    if result.winner is not None:
        game.headers["Result"] = "1-0" if result.winner == "white" else "0-1"
    elif result.truncated:
        game.headers["Result"] = "*"
    else:
        game.headers["Result"] = "1/2-1/2"
    game.headers["Termination"] = _TERMINATIONS.get(result.end_reason, "normal")

    boards = list(replay_canonical(result.events))
    if len(boards) > 1:
        game.add_line(boards[-1].move_stack)
    return str(game) + "\n"
