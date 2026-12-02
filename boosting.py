import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.calibration import calibration_curve

df = pd.read_csv("moves.csv")
splits = pd.read_csv("splits.csv")
df = df.merge(splits, on="game_id")

df["clock_frac"] = df["clock_before"] / df["initial_time"]
df["abs_eval"] = df["eval_before"].clip(-1000, 1000).abs()

features = [
    "player_rating",
    "rating_diff",
    "clock_before",
    "clock_frac",
    "initial_time",
    "increment",
    "move_number",
    "eval_before",
    "abs_eval",
    "num_legal_moves",
    "material_total",
    "in_check",
]

train = df[df["split"] == "train"]
val = df[df["split"] == "val"]
test = df[df["split"] == "test"]

best_model = None
best_loss = None
for learning_rate in [0.03, 0.1]:
    for max_leaf_nodes in [15, 31, 63]:
        for max_iter in [100, 300]:
            model = HistGradientBoostingClassifier(
                learning_rate=learning_rate,
                max_leaf_nodes=max_leaf_nodes,
                max_iter=max_iter,
                min_samples_leaf=100,
                early_stopping=False,
                random_state=0,
            )
            model.fit(train[features], train["is_blunder"])
            loss = log_loss(val["is_blunder"], model.predict_proba(val[features])[:, 1])
            print(f"lr={learning_rate}  leaves={max_leaf_nodes}  trees={max_iter}  val log loss={loss:.4f}")
            if best_loss is None or loss < best_loss:
                best_loss = loss
                best_model = model

y_test = test["is_blunder"]
p_test = best_model.predict_proba(test[features])[:, 1]
p_base = np.full(len(y_test), train["is_blunder"].mean())

print(f"\nchosen lr={best_model.learning_rate}  leaves={best_model.max_leaf_nodes}  trees={best_model.max_iter}")
print(f"test AUC        {roc_auc_score(y_test, p_test):.4f}")
print(f"test log loss   {log_loss(y_test, p_test):.4f}")
print(f"base log loss   {log_loss(y_test, p_base):.4f}")
print(f"test Brier      {brier_score_loss(y_test, p_test):.4f}")

importance = permutation_importance(
    best_model, val[features], val["is_blunder"], scoring="neg_log_loss", n_repeats=5, random_state=0
)
print("\nimportance (increase in val log loss when shuffled)")
print(pd.Series(importance.importances_mean, index=features).sort_values(ascending=False))

frac_pos, mean_pred = calibration_curve(y_test, p_test, n_bins=10, strategy="quantile")
plt.plot(mean_pred, frac_pos, marker="o", label="gradient boosting")
plt.plot([0, mean_pred.max()], [0, mean_pred.max()], linestyle="--", label="perfect")
plt.xlabel("predicted blunder probability")
plt.ylabel("actual blunder rate")
plt.legend()
plt.savefig("boosting_calibration.png")
