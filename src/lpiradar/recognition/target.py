from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

TARGET_CLASS_NAMES = ["missile", "uav", "aircraft", "surface"]


# Synthetic feature schema: [log_rcs_m2, snr_db, dist_norm_0_1, micro_hint_0_1]
_CLASS_FEATURE_MEAN = {
    "missile": np.array([-0.70, 8.0, 0.70, 0.80], dtype=np.float32),
    "uav": np.array([0.00, 12.0, 0.55, 0.65], dtype=np.float32),
    "aircraft": np.array([0.70, 18.0, 0.45, 0.40], dtype=np.float32),
    "surface": np.array([1.00, 22.0, 0.35, 0.15], dtype=np.float32),
}
_CLASS_FEATURE_STD = {
    "missile": np.array([0.20, 4.0, 0.15, 0.10], dtype=np.float32),
    "uav": np.array([0.20, 3.0, 0.15, 0.12], dtype=np.float32),
    "aircraft": np.array([0.20, 3.0, 0.12, 0.12], dtype=np.float32),
    "surface": np.array([0.25, 2.5, 0.10, 0.08], dtype=np.float32),
}


class TargetMLP(nn.Module):
    def __init__(self, in_dim: int = 4, n_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


@dataclass
class TargetRecognizer:
    model: TargetMLP
    mean: np.ndarray
    std: np.ndarray
    class_names: list[str]

    @classmethod
    def load(cls, ckpt_path: str | Path) -> "TargetRecognizer":
        try:
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        except TypeError:
            ckpt = torch.load(str(ckpt_path), map_location="cpu")
        class_names = ckpt["class_names"]
        model = TargetMLP(in_dim=4, n_classes=len(class_names))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return cls(
            model=model,
            mean=np.asarray(ckpt["feature_mean"], dtype=np.float32),
            std=np.asarray(ckpt["feature_std"], dtype=np.float32),
            class_names=list(class_names),
        )

    def predict_proba(self, rcs_m2: float, snr_db: float, distance_m: float, micro_hint: float = 0.5) -> np.ndarray:
        x = np.array(
            [
                np.log10(max(float(rcs_m2), 1e-8)),
                float(snr_db),
                np.clip(float(distance_m) / 150e3, 0.0, 1.0),
                np.clip(float(micro_hint), 0.0, 1.0),
            ],
            dtype=np.float32,
        )
        x = (x - self.mean) / (self.std + 1e-8)
        with torch.no_grad():
            logits = self.model(torch.from_numpy(x).unsqueeze(0))
            probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
        return probs.astype(np.float32)


def _generate_synthetic_target_dataset(num_per_class: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    xs = []
    ys = []

    for idx, name in enumerate(TARGET_CLASS_NAMES):
        mean = _CLASS_FEATURE_MEAN[name]
        std = _CLASS_FEATURE_STD[name]
        feat = rng.normal(loc=mean, scale=std, size=(num_per_class, 4)).astype(np.float32)

        # feature clamping for physical plausibility
        feat[:, 2] = np.clip(feat[:, 2], 0.0, 1.0)  # dist norm
        feat[:, 3] = np.clip(feat[:, 3], 0.0, 1.0)  # micro

        xs.append(feat)
        ys.append(np.full((num_per_class,), idx, dtype=np.int64))

    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)

    # shuffle
    perm = rng.permutation(len(x))
    return x[perm], y[perm]


def train_target_recognizer(
    output_path: str | Path,
    num_per_class: int = 4000,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    val_ratio: float = 0.2,
    seed: int = 42,
):
    x, y = _generate_synthetic_target_dataset(num_per_class=num_per_class, seed=seed)

    split = int((1.0 - val_ratio) * len(x))
    x_train, y_train = x[:split], y[:split]
    x_val, y_val = x[split:], y[split:]

    feat_mean = x_train.mean(axis=0).astype(np.float32)
    feat_std = x_train.std(axis=0).astype(np.float32) + 1e-6

    x_train_n = (x_train - feat_mean) / feat_std
    x_val_n = (x_val - feat_mean) / feat_std

    train_x = torch.from_numpy(x_train_n)
    train_y = torch.from_numpy(y_train)
    val_x = torch.from_numpy(x_val_n)
    val_y = torch.from_numpy(y_val)

    model = TargetMLP(in_dim=4, n_classes=len(TARGET_CLASS_NAMES))
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None

    rng = np.random.default_rng(seed)
    n_train = len(train_x)

    for _ in range(int(epochs)):
        model.train()
        idx = rng.permutation(n_train)
        for s in range(0, n_train, batch_size):
            b = idx[s : s + batch_size]
            logits = model(train_x[b])
            loss = criterion(logits, train_y[b])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred = model(val_x).argmax(dim=1)
            val_acc = (pred == val_y).float().mean().item()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        best_state = model.state_dict()

    model.load_state_dict(best_state)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_mean": feat_mean.tolist(),
            "feature_std": feat_std.tolist(),
            "class_names": TARGET_CLASS_NAMES,
            "seed": int(seed),
            "num_per_class": int(num_per_class),
        },
        str(output_path),
    )

    return {
        "model_path": str(output_path),
        "val_accuracy": float(best_val_acc),
        "num_per_class": int(num_per_class),
        "epochs": int(epochs),
        "seed": int(seed),
    }


def evaluate_target_recognizer(
    ckpt_path: str | Path,
    num_per_class: int = 1000,
    seed: int = 123,
):
    rec = TargetRecognizer.load(ckpt_path)
    x, y = _generate_synthetic_target_dataset(num_per_class=num_per_class, seed=seed)

    probs = []
    for row in x:
        p = rec.predict_proba(
            rcs_m2=float(10.0 ** row[0]),
            snr_db=float(row[1]),
            distance_m=float(np.clip(row[2], 0.0, 1.0) * 150e3),
            micro_hint=float(row[3]),
        )
        probs.append(p)

    probs = np.asarray(probs)
    pred = probs.argmax(axis=1)

    acc = float((pred == y).mean())

    per_class_acc = {}
    for idx, name in enumerate(rec.class_names):
        mask = y == idx
        if mask.sum() == 0:
            per_class_acc[name] = 0.0
        else:
            per_class_acc[name] = float((pred[mask] == y[mask]).mean())

    return {
        "model_path": str(ckpt_path),
        "overall_accuracy": acc,
        "per_class_accuracy": per_class_acc,
        "num_per_class": int(num_per_class),
        "seed": int(seed),
    }
