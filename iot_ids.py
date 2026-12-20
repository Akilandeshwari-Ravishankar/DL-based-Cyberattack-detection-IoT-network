"""PyTorch MLP experiments for 8-class CICIoT2023 attack classification.

The architecture stays an MLP. The six studied hyperparameters are learning
rate, optimizer, depth, width, dropout, and activation. Everything else
(loss, batch size, epoch budget, split, scaling) is fixed so that a change
in validation Macro F1 can be attributed to the factor under study.
"""

from __future__ import annotations

import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, TensorDataset

CLASS_NAMES = [
    "BENIGN",
    "DDoS",
    "DoS",
    "Reconnaissance",
    "Web-based",
    "Brute Force",
    "Spoofing",
    "Mirai",
]

METRIC_NAMES = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "mcc",
    "false_alarm_rate",
]

# Fixed training choices. They are not part of the six hyperparameters.
BATCH_SIZE = 1024
MAX_EPOCHS = 15
PATIENCE = 3
WEIGHT_DECAY = 0.0

# Fixed attention settings. They are not a new search over the six MLP hyperparameters.
EMBEDDING_DIM = 32
N_HEADS = 4
ATTENTION_DROPOUT = 0.1
MINORITY_CLASSES = ["Web-based", "Reconnaissance", "Brute Force", "Spoofing"]

BASELINE = {
    "lr": 1e-3,
    "optimizer": "adam",
    "n_layers": 2,
    "n_neurons": 128,
    "dropout": 0.2,
    "activation": "relu",
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def activation_module(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "leaky_relu":
        # Default negative slope used in the course (PyTorch default).
        return nn.LeakyReLU(negative_slope=0.01)
    raise ValueError(f"Unknown activation: {name}")


class MLP(nn.Module):
    """Fully connected network for one tabular feature vector per flow window.

    Hidden layers all have the same width. Dropout is applied after each
    hidden activation and is inactive at evaluation time. The output layer
    returns logits; CrossEntropyLoss applies log-softmax internally.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        n_layers: int,
        n_neurons: int,
        dropout: float,
        activation: str,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be at least 1")
        blocks: list[nn.Module] = []
        in_dim = n_features
        for _ in range(n_layers):
            blocks.append(nn.Linear(in_dim, n_neurons))
            blocks.append(activation_module(activation))
            if dropout > 0:
                blocks.append(nn.Dropout(p=dropout))
            in_dim = n_neurons
        blocks.append(nn.Linear(in_dim, n_classes))
        self.net = nn.Sequential(*blocks)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: [batch, n_features] -> logits: [batch, n_classes]
        return self.net(features)


# The reference classifier keeps its original name, MLP. This alias is the
# name used when the attention models talk about the same head.
MLPClassifier = MLP


class FeatureEmbedding(nn.Module):
    """Turn each scalar traffic feature into its own learned vector.

    Input [batch, 39] becomes [batch, 39, embedding_dim]. Feature j uses its
    own weight and bias, so Rate and SYN count stay different even when their
    values are similar. This is not positional encoding: nothing in this layer
    says that column 3 comes after column 2 in time.
    """

    def __init__(self, n_features: int, embedding_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, embedding_dim))
        self.bias = nn.Parameter(torch.zeros(n_features, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: [batch, 39]
        # unsqueeze -> [batch, 39, 1], broadcast over embedding_dim
        # output: [batch, 39, embedding_dim]
        return features.unsqueeze(-1) * self.weight + self.bias


class AttentionBlock(nn.Module):
    """One self-attention block over the 39 feature vectors.

    Query, key, and value are the same tensor: each feature can read the
    others. The residual connection keeps the original feature vector, and
    LayerNorm keeps the scale stable. There is no decoder and no positional
    encoding.
    """

    def __init__(self, embedding_dim: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if embedding_dim % n_heads != 0:
            raise ValueError("embedding_dim must be divisible by n_heads")
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: [batch, 39, embedding_dim]
        # attended has the same shape. Self-attention: Q = K = V = features.
        attended, _ = self.attention(
            features, features, features, need_weights=False
        )
        # LayerNorm(x + attention_output), still [batch, 39, embedding_dim]
        return self.norm(features + attended)


class AttentionMLPClassifier(nn.Module):
    """Self-attention over the 39 features, then the already chosen MLP.

    The MLP hyperparameters (depth, width, dropout, activation) come from the
    selected plain MLP. Its first layer now receives the pooled embedding,
    not the original 39 scalars. The six MLP hyperparameters are not retuned.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        mlp_config: dict,
        n_blocks: int,
        embedding_dim: int = EMBEDDING_DIM,
        n_heads: int = N_HEADS,
        attention_dropout: float = ATTENTION_DROPOUT,
        debug_shapes: bool = False,
    ) -> None:
        super().__init__()
        if n_blocks < 0:
            raise ValueError("n_blocks must be non-negative")
        self.debug_shapes = debug_shapes
        self._printed = False
        self.n_blocks = n_blocks
        self.embedding = FeatureEmbedding(n_features, embedding_dim)
        self.blocks = nn.ModuleList(
            [
                AttentionBlock(embedding_dim, n_heads, attention_dropout)
                for _ in range(n_blocks)
            ]
        )
        self.mlp = MLPClassifier(
            n_features=embedding_dim,
            n_classes=n_classes,
            n_layers=int(mlp_config["n_layers"]),
            n_neurons=int(mlp_config["n_neurons"]),
            dropout=float(mlp_config["dropout"]),
            activation=str(mlp_config["activation"]),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # features: [batch, 39]
        show = self.debug_shapes and not self._printed
        if show:
            print("input", tuple(features.shape))
        hidden = self.embedding(features)
        # hidden: [batch, 39, embedding_dim]
        if show:
            print("embeddings", tuple(hidden.shape))
        for block in self.blocks:
            hidden = block(hidden)
        # hidden: [batch, 39, embedding_dim] after every block
        if show:
            print("attention output", tuple(hidden.shape))
        pooled = hidden.mean(dim=1)
        # pooled: [batch, embedding_dim]
        if show:
            print("pooled output", tuple(pooled.shape))
        logits = self.mlp(pooled)
        # logits: [batch, 8]
        if show:
            print("final logits", tuple(logits.shape))
            self._printed = True
        return logits


def make_loader(features: np.ndarray, labels: np.ndarray, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(features.astype(np.float32)),
        torch.from_numpy(labels.astype(np.int64)),
    )
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0)


def per_class_scores(y_true: np.ndarray, y_pred: np.ndarray) -> list[dict]:
    """Precision, recall, and F1 for each of the 8 classes, in CLASS_NAMES order."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        zero_division=0,
    )
    rows = []
    for index, name in enumerate(CLASS_NAMES):
        rows.append(
            {
                "class": name,
                "support": int(support[index]),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
            }
        )
    return rows


def compute_metrics(y_true, y_pred):
    benign_id = CLASS_NAMES.index("BENIGN")
    benign_mask = y_true == benign_id

    far = (
        float(np.mean(y_pred[benign_mask] != benign_id))
        if benign_mask.any()
        else float("nan")
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "macro_precision": float(
            precision_score(
                y_true, y_pred,
                average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true, y_pred,
                average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true, y_pred,
                average="macro", zero_division=0
            )
        ),
        "mcc": float(
            matthews_corrcoef(y_true, y_pred)
        ),
        "false_alarm_rate": far,
    }


@torch.no_grad()
def predict(model: nn.Module, features: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    loader = make_loader(features, np.zeros(len(features), dtype=np.int64), shuffle=False)
    predictions = []
    for batch_features, _ in loader:
        logits = model(batch_features.to(device))
        predictions.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions)


def build_optimizer(model: nn.Module, name: str, lr: float) -> torch.optim.Optimizer:
    if name == "sgd":
        # Mini-batch SGD without momentum, so the comparison is against Adam
        # and not against SGD-with-momentum.
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0, weight_decay=WEIGHT_DECAY)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    raise ValueError(f"Unknown optimizer: {name}")


def train_model(
    config: dict,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    seed: int = 42,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
    model: nn.Module | None = None,
) -> dict:
    """Train one classifier. Early stopping restores the best validation Macro F1.

    Passing model=None builds the standard MLP after the seed is set, which is
    what the original hyperparameter search does. An AttentionMLPClassifier
    must be constructed after set_seed: this function sets the seed again for
    the training shuffle, and that call does not reinitialize an existing
    module. The six MLP hyperparameters are not retuned.
    """
    set_seed(seed)
    if model is None:
        model = MLP(
            n_features=x_train.shape[1],
            n_classes=len(CLASS_NAMES),
            n_layers=int(config["n_layers"]),
            n_neurons=int(config["n_neurons"]),
            dropout=float(config["dropout"]),
            activation=str(config["activation"]),
        )
    model = model.to(device)
    optimizer = build_optimizer(model, str(config["optimizer"]), float(config["lr"]))
    criterion = nn.CrossEntropyLoss()
    train_loader = make_loader(x_train, y_train, shuffle=True)

    history = {"train_loss": [], "val_loss": [], "train_macro_f1": [], "val_macro_f1": []}
    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    stale = 0
    started = time.time()

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_labels)
            seen += len(batch_labels)
        train_loss = total_loss / seen

        model.eval()
        val_loss_sum = 0.0
        val_seen = 0
        val_loader = make_loader(x_val, y_val, shuffle=False)
        with torch.no_grad():
            for batch_features, batch_labels in val_loader:
                batch_features = batch_features.to(device)
                batch_labels = batch_labels.to(device)
                logits = model(batch_features)
                loss = criterion(logits, batch_labels)
                val_loss_sum += float(loss.item()) * len(batch_labels)
                val_seen += len(batch_labels)
        val_loss = val_loss_sum / val_seen

        train_pred = predict(model, x_train, device)
        val_pred = predict(model, x_val, device)
        train_f1 = compute_metrics(y_train, train_pred)["macro_f1"]
        val_f1 = compute_metrics(y_val, val_pred)["macro_f1"]
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_macro_f1"].append(train_f1)
        history["val_macro_f1"].append(val_f1)
        print(
            f"    epoch {epoch:02d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"train_macro_f1={train_f1:.4f}  val_macro_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1 + 1e-4:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"    early stop at epoch {epoch} (best epoch {best_epoch})")
                break

    if best_state is None:
        best_state = deepcopy(model.state_dict())
        best_epoch = len(history["val_macro_f1"])
    model.load_state_dict(best_state)
    val_pred = predict(model, x_val, device)
    train_pred = predict(model, x_train, device)
    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "seconds": time.time() - started,
        "val_metrics": compute_metrics(y_val, val_pred),
        "train_metrics": compute_metrics(y_train, train_pred),
        "state_dict": best_state,
    }


def experiment_grid() -> list[dict]:
    """One-factor-at-a-time grid around the baseline. 14 distinct runs."""
    grid = [{**BASELINE, "factor": "baseline", "varied": "baseline"}]
    variations = [
        ("learning_rate", "lr", [1e-4, 1e-2]),
        ("optimizer", "optimizer", ["sgd"]),
        ("hidden_layers", "n_layers", [1, 3]),
        ("neurons", "n_neurons", [64, 256, 512]),
        ("dropout", "dropout", [0.0, 0.3, 0.5]),
        ("activation", "activation", ["tanh", "leaky_relu"]),
    ]
    for factor, key, values in variations:
        for value in values:
            config = {**BASELINE, "factor": factor, "varied": f"{key}={value}"}
            config[key] = value
            grid.append(config)
    # Learning rate and optimizer interact. These two runs are not part of the
    # one-factor slices; they only answer "does SGD want a different step size?"
    for lr in (1e-4, 1e-2):
        grid.append({
            **BASELINE,
            "optimizer": "sgd",
            "lr": lr,
            "factor": "interaction",
            "varied": f"sgd, lr={lr}",
        })
    return grid


def config_key(config: dict) -> tuple:
    return (
        float(config["lr"]),
        str(config["optimizer"]),
        int(config["n_layers"]),
        int(config["n_neurons"]),
        float(config["dropout"]),
        str(config["activation"]),
    )


def ofat_slice(records: list[dict], factor: str, key: str) -> list[dict]:
    """Baseline plus the runs that change only this hyperparameter."""
    selected = []
    for record in records:
        same = True
        for field in ("lr", "optimizer", "n_layers", "n_neurons", "dropout", "activation"):
            if field == key:
                continue
            if record[field] != BASELINE[field]:
                same = False
                break
        if same:
            selected.append(record)
    return selected


def best_of(records: list[dict]) -> dict:
    return max(records, key=lambda record: (record["val_macro_f1"], record["val_mcc"]))


def combined_config(records: list[dict]) -> dict:
    """Take the best value of each factor on its own one-factor slice."""
    chosen = dict(BASELINE)
    factors = [
        ("learning_rate", "lr"),
        ("optimizer", "optimizer"),
        ("hidden_layers", "n_layers"),
        ("neurons", "n_neurons"),
        ("dropout", "dropout"),
        ("activation", "activation"),
    ]
    for factor, key in factors:
        winner = best_of(ofat_slice(records, factor, key))
        chosen[key] = winner[key]
    chosen["factor"] = "combined"
    chosen["varied"] = "best of each factor"
    return chosen


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
