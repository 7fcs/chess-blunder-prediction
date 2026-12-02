import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.calibration import calibration_curve

features = [
    "player_rating",
    "rating_diff",
    "log_clock",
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

pieces = "PNBRQKpnbrqk"


def add_features(df):
    df["log_clock"] = np.log(df["clock_before"] + 1)
    df["clock_frac"] = df["clock_before"] / df["initial_time"]
    df["abs_eval"] = df["eval_before"].clip(-1000, 1000).abs()


def encode_board(fen):
    placement, turn = fen.split()[:2]
    ranks = placement.split("/")
    if turn == "b":
        ranks = [rank.swapcase() for rank in reversed(ranks)]
    squares = []
    for rank in ranks:
        for ch in rank:
            if ch.isdigit():
                squares += [0] * int(ch)
            else:
                squares.append(pieces.index(ch) + 1)
    return squares


class BlunderCNN(nn.Module):
    def __init__(self, n_scalars):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(12, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(128 + n_scalars, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, boards, scalars):
        x = nn.functional.one_hot(boards.long(), 13)[:, :, 1:]
        x = x.permute(0, 2, 1).reshape(-1, 12, 8, 8).float()
        x = self.conv(x)
        return self.head(torch.cat([x, scalars], dim=1)).squeeze(1)


if __name__ == "__main__":
    torch.manual_seed(0)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    df = pd.read_csv("moves.csv")
    splits = pd.read_csv("splits.csv")
    df = df.merge(splits, on="game_id")
    add_features(df)

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    test = df[df["split"] == "test"]

    scaler = StandardScaler()
    scaler.fit(train[features])

    def to_tensors(part):
        boards = torch.from_numpy(np.array([encode_board(f) for f in part["fen"]], dtype=np.uint8))
        scalars = torch.tensor(scaler.transform(part[features]), dtype=torch.float32)
        labels = torch.tensor(part["is_blunder"].values, dtype=torch.float32)
        return boards, scalars, labels

    train_boards, train_scalars, train_labels = to_tensors(train)
    val_boards, val_scalars, val_labels = to_tensors(val)
    test_boards, test_scalars, test_labels = to_tensors(test)

    model = BlunderCNN(len(features)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    def predict(boards, scalars):
        model.eval()
        probs = []
        with torch.no_grad():
            for i in range(0, len(boards), 4096):
                logits = model(boards[i:i + 4096].to(device), scalars[i:i + 4096].to(device))
                probs.append(torch.sigmoid(logits).cpu())
        return torch.cat(probs).numpy()

    best_loss = None
    best_state = None
    bad_epochs = 0
    history = []
    for epoch in range(20):
        model.train()
        order = torch.randperm(len(train_labels))
        for i in range(0, len(order), 512):
            idx = order[i:i + 512]
            logits = model(train_boards[idx].to(device), train_scalars[idx].to(device))
            loss = loss_fn(logits, train_labels[idx].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        p_train = predict(train_boards, train_scalars)
        p_val = predict(val_boards, val_scalars)
        val_loss = log_loss(val_labels.numpy(), p_val)
        history.append({
            "epoch": epoch + 1,
            "train_loss": log_loss(train_labels.numpy(), p_train),
            "val_loss": val_loss,
            "train_auc": roc_auc_score(train_labels.numpy(), p_train),
            "val_auc": roc_auc_score(val_labels.numpy(), p_val),
        })
        print(f"epoch {epoch + 1}  val log loss={val_loss:.4f}")
        if best_loss is None or val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs == 2:
                break

    model.load_state_dict(best_state)
    torch.save(
        {"state": best_state, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "history": history},
        "cnn.pt",
    )

    y_test = test_labels.numpy()
    p_test = predict(test_boards, test_scalars)
    p_base = np.full(len(y_test), train_labels.mean().item())

    print(f"\ntest AUC        {roc_auc_score(y_test, p_test):.4f}")
    print(f"test log loss   {log_loss(y_test, p_test):.4f}")
    print(f"base log loss   {log_loss(y_test, p_base):.4f}")
    print(f"test Brier      {brier_score_loss(y_test, p_test):.4f}")

    frac_pos, mean_pred = calibration_curve(y_test, p_test, n_bins=10, strategy="quantile")
    plt.plot(mean_pred, frac_pos, marker="o", label="cnn")
    plt.plot([0, mean_pred.max()], [0, mean_pred.max()], linestyle="--", label="perfect")
    plt.xlabel("predicted blunder probability")
    plt.ylabel("actual blunder rate")
    plt.legend()
    plt.savefig("cnn_calibration.png")
