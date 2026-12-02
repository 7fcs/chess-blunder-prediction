import os
import sys
import io
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd
import torch
import chess.engine
import chess.pgn
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from build_moves import game_to_rows
from cnn import BlunderCNN, add_features, encode_board, features

username = sys.argv[1]
max_games = int(sys.argv[2]) if len(sys.argv) > 2 else 100
min_games = 30

url = (
    f"https://lichess.org/api/games/user/{urllib.parse.quote(username)}"
    f"?max={max_games}&rated=true&clocks=true&perfType=bullet,blitz,rapid,classical"
)
pgn = io.StringIO(urllib.request.urlopen(url).read().decode("utf-8"))

engine = chess.engine.SimpleEngine.popen_uci("stockfish")
rows = []
games = 0
while games < max_games:
    game = chess.pgn.read_game(pgn)
    if game is None:
        break
    board = game.board()
    for node in game.mainline():
        board.push(node.move)
        node.set_eval(engine.analyse(board, chess.engine.Limit(depth=12))["score"])
    game_rows = game_to_rows(game)
    if game_rows is None:
        continue
    rows += [row for row in game_rows if row["player"].lower() == username.lower()]
    games += 1
    print(f"analyzed {games} games", file=sys.stderr)
engine.quit()

if games < min_games:
    print(f"only {games} usable games found, need at least {min_games}")
    sys.exit()

moves = pd.DataFrame(rows)
add_features(moves)

checkpoint = torch.load("cnn.pt")
model = BlunderCNN(len(features))
model.load_state_dict(checkpoint["state"])
model.eval()
boards = torch.from_numpy(np.array([encode_board(f) for f in moves["fen"]], dtype=np.uint8))
scaled = (moves[features].values - np.array(checkpoint["mean"])) / np.array(checkpoint["scale"])
scalars = torch.tensor(scaled, dtype=torch.float32)
with torch.no_grad():
    moves["expected"] = torch.sigmoid(model(boards, scalars)).numpy()

moves["all"] = "All moves"
moves["time left"] = pd.cut(
    moves["clock_before"], [-1, 30, 120, np.inf], labels=["Under 30 s", "30 s to 2 min", "Over 2 min"]
)
moves["phase"] = pd.Categorical(
    np.select([moves["move_number"] <= 10, moves["material_total"] <= 30], ["Opening", "Endgame"], "Middlegame"),
    ["Opening", "Middlegame", "Endgame"],
)
moves["position"] = pd.Categorical(
    np.where(moves["abs_eval"] < 150, "Roughly equal", "One side better"), ["Roughly equal", "One side better"]
)

report = []
for column in ["all", "time left", "phase", "position"]:
    for value, group in moves.groupby(column, observed=True):
        n = len(group)
        actual = group["is_blunder"].sum() / n
        expected = group["expected"].sum() / n
        margin = 1.96 * np.sqrt((group["expected"] * (1 - group["expected"])).sum()) / n
        if actual - expected > margin:
            verdict = "worse than expected"
        elif expected - actual > margin:
            verdict = "better than expected"
        else:
            verdict = "as expected"
        report.append({
            "situation": value,
            "moves": n,
            "actual": actual,
            "expected": expected,
            "margin": margin,
            "verdict": verdict,
        })
report = pd.DataFrame(report)

print(f"\n{username}: {games} games, {len(moves)} moves\n")
for _, r in report.iterrows():
    print(
        f"{r['situation']:<16} {r['moves']:>5} moves   actual {r['actual']:6.1%}   "
        f"expected {r['expected']:6.1%} ± {r['margin']:.1%}   {r['verdict']}"
    )

moves["cnn_logit"] = np.log(moves["expected"] / (1 - moves["expected"]))
personal_features = ["cnn_logit", "log_clock", "clock_frac", "move_number", "material_total", "abs_eval"]
split = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=0)
train_idx, test_idx = next(split.split(moves, groups=moves["game_id"]))
train = moves.iloc[train_idx]
test = moves.iloc[test_idx]

scaler = StandardScaler()
scaler.fit(train[personal_features])
personal = LogisticRegression(C=0.1, max_iter=1000)
personal.fit(scaler.transform(train[personal_features]), train["is_blunder"])
p_personal = personal.predict_proba(scaler.transform(test[personal_features]))[:, 1]

global_loss = log_loss(test["is_blunder"], test["expected"], labels=[0, 1])
personal_loss = log_loss(test["is_blunder"], p_personal, labels=[0, 1])
print(f"\nheld-out log loss   global CNN {global_loss:.4f}   personal {personal_loss:.4f}")

overall = report.iloc[0]
result = pd.DataFrame([{
    "player": username,
    "games": games,
    "moves": len(moves),
    "actual_rate": overall["actual"],
    "expected_rate": overall["expected"],
    "margin": overall["margin"],
    "global_log_loss": global_loss,
    "personal_log_loss": personal_loss,
}])
result.to_csv("personal_results.csv", mode="a", header=not os.path.exists("personal_results.csv"), index=False)

x = np.arange(len(report))
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.bar(x - 0.21, report["expected"] * 100, 0.4, color="#00b894", label="Expected (global CNN)")
ax.errorbar(x - 0.21, report["expected"] * 100, yerr=report["margin"] * 100, fmt="none", ecolor="#191919",
            elinewidth=1, capsize=3, label="95% range for a typical player")
ax.bar(x + 0.21, report["actual"] * 100, 0.4, color="#4d4d4d", label="Actual")
ax.set_xticks(x, report["situation"], rotation=30, ha="right")
ax.set_ylabel("Blunder rate (%)")
ax.set_title(f"Actual vs. Expected Blunder Rate by Situation: {username}", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color("#c2c2c2")
ax.tick_params(colors="#666666")
ax.grid(axis="y", color="#e7e7e7")
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncols=3)
fig.savefig(f"report_{username}.png", dpi=200, bbox_inches="tight")
