import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, log_loss, roc_curve
from sklearn.calibration import calibration_curve
from cnn import BlunderCNN, add_features, encode_board, features as cnn_features

os.makedirs("images", exist_ok=True)

model_colors = {"Logistic regression": "#257de0", "Gradient boosting": "#f47230", "CNN": "#00b894"}
personal_color = "#6a4ce2"
train_color = "#9c9c9c"
data_color = "#4d4d4d"
reference_color = "#c2c2c2"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": "#191919",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e7e7e7",
    "grid.linewidth": 0.8,
    "xtick.color": "#666666",
    "ytick.color": "#666666",
    "legend.frameon": False,
    "lines.linewidth": 2,
    "lines.markersize": 6,
    "figure.figsize": (7, 4.2),
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})

feature_names = {
    "player_rating": "Player rating",
    "rating_diff": "Rating difference",
    "log_clock": "Log time remaining",
    "clock_frac": "Fraction of time remaining",
    "clock_before": "Time remaining",
    "initial_time": "Initial time",
    "increment": "Increment",
    "move_number": "Move number",
    "eval_before": "Engine evaluation",
    "abs_eval": "Absolute evaluation",
    "num_legal_moves": "Legal moves",
    "material_total": "Total material",
    "in_check": "In check",
}


def save(fig, name):
    fig.savefig(f"images/{name}.png")
    plt.close(fig)
    print(f"saved images/{name}.png")


df = pd.read_csv("moves.csv").merge(pd.read_csv("splits.csv"), on="game_id")
add_features(df)
splits = {"Train": "train", "Validation": "val", "Test": "test"}
parts = {name: df[df["split"] == key] for name, key in splits.items()}
y = {name: part["is_blunder"].values for name, part in parts.items()}

bins = np.arange(-450, 1001, 50)
groups = df.groupby(pd.cut(df["eval_before"], bins), observed=True)["is_blunder"].agg(["mean", "size"])
groups = groups[groups["size"] >= 500]
fig, ax = plt.subplots()
ax.plot([b.mid for b in groups.index], groups["mean"] * 100, color=data_color, marker="o")
ax.set_title("Blunder Rate by Engine Evaluation Before the Move")
ax.set_xlabel("Engine evaluation from the moving player's side (centipawns)")
ax.set_ylabel("Blunder rate (%)")
save(fig, "01_blunder_rate_by_evaluation")

edges = [0, 10, 30, 60, 120, 300, 600, np.inf]
time_labels = ["0–10", "10–30", "30–60", "60–120", "120–300", "300–600", "600+"]
groups = df.groupby(pd.cut(df["clock_before"], edges, labels=time_labels, right=False), observed=True)["is_blunder"].mean()
fig, ax = plt.subplots()
ax.bar(groups.index.astype(str), groups.values * 100, color=data_color, width=0.7)
ax.set_title("Blunder Rate by Time Remaining")
ax.set_xlabel("Time remaining before the move (seconds)")
ax.set_ylabel("Blunder rate (%)")
ax.grid(axis="x", visible=False)
save(fig, "02_blunder_rate_by_time_remaining")

groups = df.groupby(pd.cut(df["player_rating"], np.arange(400, 3201, 200)), observed=True)["is_blunder"].agg(["mean", "size"])
groups = groups[groups["size"] >= 500]
fig, ax = plt.subplots()
ax.plot([b.mid for b in groups.index], groups["mean"] * 100, color=data_color, marker="o")
ax.set_title("Blunder Rate by Player Rating")
ax.set_xlabel("Player rating")
ax.set_ylabel("Blunder rate (%)")
save(fig, "03_blunder_rate_by_rating")

preds = {}

lr_features = [
    "player_rating", "rating_diff", "log_clock", "clock_frac", "increment",
    "move_number", "abs_eval", "num_legal_moves", "material_total", "in_check",
]
scaler = StandardScaler()
scaler.fit(parts["Train"][lr_features])
X = {name: scaler.transform(part[lr_features]) for name, part in parts.items()}
c_values = [0.001, 0.01, 0.1, 1, 10]
c_losses = []
best_lr = None
for c in c_values:
    model = LogisticRegression(C=c, max_iter=1000)
    model.fit(X["Train"], y["Train"])
    loss = log_loss(y["Validation"], model.predict_proba(X["Validation"])[:, 1])
    if best_lr is None or loss < min(c_losses):
        best_lr = model
    c_losses.append(loss)
preds["Logistic regression"] = {name: best_lr.predict_proba(X[name])[:, 1] for name in parts}

fig, ax = plt.subplots()
ax.plot(c_values, c_losses, color=model_colors["Logistic regression"], marker="o")
ax.set_xscale("log")
ax.set_title("Logistic Regression: Regularization Search")
ax.set_xlabel("Inverse regularization strength C (log scale)")
ax.set_ylabel("Validation log loss")
ax.yaxis.set_major_formatter("{x:.5f}")
save(fig, "04_logistic_regression_regularization")

coefs = pd.Series(best_lr.coef_[0], index=[feature_names[f] for f in lr_features]).sort_values()
fig, ax = plt.subplots()
ax.barh(coefs.index, coefs.values, color=model_colors["Logistic regression"], height=0.6)
ax.axvline(0, color=reference_color, linewidth=1)
ax.set_title("Logistic Regression Coefficients")
ax.set_xlabel("Coefficient on standardized feature (positive means more blunders)")
ax.grid(axis="y", visible=False)
save(fig, "13_logistic_regression_coefficients")

gb_features = [
    "player_rating", "rating_diff", "clock_before", "clock_frac", "initial_time", "increment",
    "move_number", "eval_before", "abs_eval", "num_legal_moves", "material_total", "in_check",
]
gb = HistGradientBoostingClassifier(
    learning_rate=0.03, max_leaf_nodes=63, max_iter=300, min_samples_leaf=100, early_stopping=False, random_state=0
)
gb.fit(parts["Train"][gb_features], y["Train"])
preds["Gradient boosting"] = {name: gb.predict_proba(part[gb_features])[:, 1] for name, part in parts.items()}

train_curve = [log_loss(y["Train"], p[:, 1]) for p in gb.staged_predict_proba(parts["Train"][gb_features])]
val_curve = [log_loss(y["Validation"], p[:, 1]) for p in gb.staged_predict_proba(parts["Validation"][gb_features])]
trees = np.arange(1, len(train_curve) + 1)
fig, ax = plt.subplots()
ax.plot(trees, train_curve, color=train_color, label="Training")
ax.plot(trees, val_curve, color=model_colors["Gradient boosting"], label="Validation")
ax.set_title("Gradient Boosting: Log Loss by Number of Trees")
ax.set_xlabel("Number of trees")
ax.set_ylabel("Log loss")
ax.legend()
save(fig, "05_gradient_boosting_learning_curve")

importance = permutation_importance(
    gb, parts["Validation"][gb_features], y["Validation"], scoring="neg_log_loss", n_repeats=5, random_state=0
)
importance = pd.Series(importance.importances_mean, index=[feature_names[f] for f in gb_features]).sort_values()
fig, ax = plt.subplots()
ax.barh(importance.index, importance.values, color=model_colors["Gradient boosting"], height=0.6)
ax.set_title("Gradient Boosting Permutation Feature Importance")
ax.set_xlabel("Increase in validation log loss when the feature is shuffled")
ax.grid(axis="y", visible=False)
save(fig, "14_gradient_boosting_feature_importance")

checkpoint = torch.load("cnn.pt")
cnn = BlunderCNN(len(cnn_features))
cnn.load_state_dict(checkpoint["state"])
cnn.eval()
mean = np.array(checkpoint["mean"])
scale = np.array(checkpoint["scale"])
preds["CNN"] = {}
for name, part in parts.items():
    boards = torch.from_numpy(np.array([encode_board(f) for f in part["fen"]], dtype=np.uint8))
    scalars = torch.tensor((part[cnn_features].values - mean) / scale, dtype=torch.float32)
    probs = []
    with torch.no_grad():
        for i in range(0, len(boards), 8192):
            probs.append(torch.sigmoid(cnn(boards[i:i + 8192], scalars[i:i + 8192])))
    preds["CNN"][name] = torch.cat(probs).numpy()

history = pd.DataFrame(checkpoint["history"])
best_epoch = history.loc[history["val_loss"].idxmin(), "epoch"]
for metric, label, title, name in [
    ("loss", "Log loss", "Log Loss", "06_cnn_learning_curve_log_loss"),
    ("auc", "AUC", "AUC", "07_cnn_learning_curve_auc"),
]:
    fig, ax = plt.subplots()
    ax.plot(history["epoch"], history[f"train_{metric}"], color=train_color, marker="o", label="Training")
    ax.plot(history["epoch"], history[f"val_{metric}"], color=model_colors["CNN"], marker="o", label="Validation")
    ax.axvline(best_epoch, color=reference_color, linewidth=1)
    ax.annotate("Selected epoch", (best_epoch, ax.get_ylim()[1]), xytext=(4, -12), textcoords="offset points",
                color="#666666")
    ax.set_title(f"CNN: {title} by Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(label)
    ax.set_xticks(history["epoch"])
    ax.legend(loc="center right")
    save(fig, name)

models = list(model_colors)
for label, title, fn, name in [
    ("AUC", "AUC", roc_auc_score, "08_auc_by_split"),
    ("Log loss", "Log Loss", log_loss, "09_log_loss_by_split"),
]:
    fig, ax = plt.subplots()
    x = np.arange(len(parts))
    for i, model in enumerate(models):
        values = [fn(y[name], preds[model][name]) for name in parts]
        bars = ax.bar(x + (i - 1) * 0.27, values, 0.25, color=model_colors[model], label=model)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(x, ["Training", "Validation", "Test"])
    ax.set_title(f"{title} on Training, Validation, and Test Sets")
    ax.set_ylabel(label)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=3)
    save(fig, name)

test = parts["Test"]
codes = pd.factorize(test["game_id"])[0]
n_games = codes.max() + 1
rng = np.random.default_rng(0)
boot = {model: {"auc": [], "loss": []} for model in models}
for _ in range(200):
    weights = np.bincount(rng.integers(0, n_games, n_games), minlength=n_games)[codes]
    for model in models:
        boot[model]["auc"].append(roc_auc_score(y["Test"], preds[model]["Test"], sample_weight=weights))
        boot[model]["loss"].append(log_loss(y["Test"], preds[model]["Test"], sample_weight=weights))

base_loss = log_loss(y["Test"], np.full(len(y["Test"]), y["Train"].mean()))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, metric, label, fn in [(axes[0], "auc", "Test AUC (higher is better)", roc_auc_score),
                              (axes[1], "loss", "Test log loss (lower is better)", log_loss)]:
    for i, model in enumerate(models):
        value = fn(y["Test"], preds[model]["Test"])
        low, high = np.percentile(boot[model][metric], [2.5, 97.5])
        ax.errorbar(value, i, xerr=[[value - low], [high - value]], fmt="o", color=model_colors[model],
                    ecolor=model_colors[model], elinewidth=2, capsize=4, markersize=8)
        ax.annotate(f"{value:.3f}", (value, i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
    ax.set_yticks(range(len(models)), models)
    ax.set_ylim(-0.6, len(models) - 0.4)
    ax.set_xlabel(label)
    ax.grid(axis="y", visible=False)
axes[1].axvline(base_loss, color=reference_color, linewidth=1)
axes[1].annotate("Base rate", (base_loss, len(models) - 0.5), xytext=(-4, 0), textcoords="offset points",
                 ha="right", color="#666666")
fig.suptitle("Test Set Performance with 95% Bootstrap Confidence Intervals", fontweight="bold")
fig.tight_layout()
save(fig, "10_test_performance_comparison")

fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot([0, 1], [0, 1], color=reference_color, linewidth=1, label="Random guessing")
for model in models:
    fpr, tpr, _ = roc_curve(y["Test"], preds[model]["Test"])
    auc = roc_auc_score(y["Test"], preds[model]["Test"])
    ax.plot(fpr, tpr, color=model_colors[model], label=f"{model} (AUC = {auc:.3f})")
ax.set_title("ROC Curves on the Test Set")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.legend(loc="lower right")
save(fig, "11_roc_curves")

fig, ax = plt.subplots(figsize=(5.5, 5))
top = 0
for model in models:
    actual, predicted = calibration_curve(y["Test"], preds[model]["Test"], n_bins=10, strategy="quantile")
    ax.plot(predicted * 100, actual * 100, color=model_colors[model], marker="o", label=model)
    top = max(top, predicted.max(), actual.max())
ax.plot([0, top * 100], [0, top * 100], color=reference_color, linewidth=1, label="Perfect calibration")
ax.set_title("Calibration on the Test Set")
ax.set_xlabel("Predicted blunder probability (%)")
ax.set_ylabel("Observed blunder rate (%)")
ax.legend(loc="upper left")
save(fig, "12_calibration_curves")

results = pd.read_csv("personal_results.csv").drop_duplicates("player", keep="last")
results["improvement"] = results["global_log_loss"] - results["personal_log_loss"]
results = results.sort_values("improvement")
fig, ax = plt.subplots(figsize=(7, 4.8))
for i, row in enumerate(results.itertuples()):
    ax.plot([row.global_log_loss, row.personal_log_loss], [i, i], color=reference_color, linewidth=2, zorder=1)
ax.scatter(results["global_log_loss"], range(len(results)), color=model_colors["CNN"], s=50, zorder=2,
           label="Global CNN")
ax.scatter(results["personal_log_loss"], range(len(results)), color=personal_color, s=50, zorder=2,
           label="Personalized model")
ax.set_yticks(range(len(results)), results["player"])
ax.set_title("Held-Out Log Loss per Player: Global vs. Personalized")
ax.set_xlabel("Log loss on the player's held-out games (lower is better)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2)
save(fig, "15_personalization_log_loss")

results = results.sort_values("expected_rate")
fig, ax = plt.subplots(figsize=(7, 4.8))
positions = np.arange(len(results))
ax.errorbar(results["expected_rate"] * 100, positions, xerr=results["margin"] * 100, fmt="o", color=model_colors["CNN"],
            elinewidth=2, capsize=4, label="Expected (global CNN, 95% range)")
ax.scatter(results["actual_rate"] * 100, positions, color=data_color, marker="D", s=40, zorder=3, label="Actual")
ax.set_yticks(positions, results["player"])
ax.set_title("Actual vs. Expected Blunder Rate per Player")
ax.set_xlabel("Blunder rate across all moves (%)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2)
save(fig, "16_player_actual_vs_expected")
