import sys
import math
import chess
import chess.pgn
import pandas as pd

piece_values = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def win_chance(cp):
    return 2 / (1 + math.exp(-0.00368208 * cp)) - 1


def centipawns(score, color):
    cp = score.pov(color).score(mate_score=10000)
    return max(-1000, min(1000, cp))


def game_to_rows(game):
    first = game.next()
    if first is None or first.eval() is None or first.clock() is None:
        return None
    time_control = game.headers.get("TimeControl", "-")
    if time_control == "-":
        return None
    initial, increment = map(int, time_control.split("+"))
    if initial == 0:
        return None

    game_id = game.headers["Site"].split("/")[-1]
    names = {chess.WHITE: game.headers["White"], chess.BLACK: game.headers["Black"]}
    ratings = {chess.WHITE: int(game.headers["WhiteElo"]), chess.BLACK: int(game.headers["BlackElo"])}
    clocks = {chess.WHITE: initial, chess.BLACK: initial}
    board = game.board()
    prev_eval = None
    rows = []

    for node in game.mainline():
        mover = board.turn
        if node.eval() is None or node.clock() is None:
            break
        if prev_eval is not None and win_chance(centipawns(prev_eval, mover)) - win_chance(-1000) >= 0.3:
            before = centipawns(prev_eval, mover)
            after = centipawns(node.eval(), mover)
            material = sum(len(board.pieces(p, c)) * v for p, v in piece_values.items() for c in chess.COLORS)
            rows.append({
                "game_id": game_id,
                "player": names[mover],
                "player_rating": ratings[mover],
                "rating_diff": ratings[mover] - ratings[not mover],
                "clock_before": clocks[mover],
                "initial_time": initial,
                "increment": increment,
                "move_number": board.fullmove_number,
                "eval_before": before,
                "num_legal_moves": board.legal_moves.count(),
                "material_total": material,
                "in_check": int(board.is_check()),
                "is_blunder": int(win_chance(before) - win_chance(after) >= 0.3),
                "fen": board.fen(),
            })
        clocks[mover] = node.clock()
        prev_eval = node.eval()
        board.push(node.move)

    return rows


if __name__ == "__main__":
    max_games = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    rows = []
    games = 0
    while games < max_games:
        game = chess.pgn.read_game(sys.stdin)
        if game is None:
            break
        game_rows = game_to_rows(game)
        if game_rows is None:
            continue
        rows += game_rows
        games += 1
        if games % 100 == 0:
            print(f"{games} games", file=sys.stderr)

    pd.DataFrame(rows).to_csv("moves.csv", index=False)
    print(f"wrote {len(rows)} moves from {games} games", file=sys.stderr)
