"""Multilayer perceptron (MLP) for MNIST digit classification.

Script version of mlp_mnist.ipynb: the same code, run from start to finish, plus a final summary
step (Step 13) that prints every key number in one place.

    python mlp_mnist.py            # full run (about 17 minutes on a T4 GPU, much longer on a CPU)
    python mlp_mnist.py --quick    # 2 epochs per run: checks the pipeline, numbers not meaningful

Figures are saved to figures/; every result is printed to the console, ending with the summary of
Step 13. The test set is used only in Step 10; every earlier decision uses the validation set.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # save figures to files instead of opening windows

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--quick", action="store_true", help="2 epochs per run (smoke test only)")
ARGS = parser.parse_args()

FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)


def save_figure(name):
    """Save the current figure to figures/<name>.png and close it."""
    import matplotlib.pyplot as plt
    plt.savefig(FIG_DIR / f"{name}.png", dpi=100, bbox_inches="tight")
    plt.close()
    print(f"[saved figures/{name}.png]")




# ==================================================================================================
# Step 1 — Imports, device and settings
# ==================================================================================================

import copy, random, time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision import datasets
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print("PyTorch", torch.__version__, "| device:", device,
      "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "")

QUICK = ARGS.quick   # True = 2 epochs per run (smoke test only)

CONFIG = {
    "hidden_dims": [512, 256],   # one number per hidden layer
    "dropout": 0.2,
    "batch_norm": True,
    "optimizer": "adamw",        # "adam", "adamw" or "sgd"
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 128,
    "max_epochs": 2 if QUICK else 50,
    "patience": 8,               # early stopping: epochs without val-loss improvement
}
SEEDS = [42, 43, 44]

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



# ==================================================================================================
# Step 2 — Load MNIST and split it without leakage
# ==================================================================================================

train_file = datasets.MNIST("data", train=True, download=True)
test_file = datasets.MNIST("data", train=False, download=True)

perm = torch.randperm(60_000, generator=torch.Generator().manual_seed(42))
train_idx, val_idx = perm[:54_000], perm[54_000:]

train_pixels = train_file.data[train_idx].float() / 255
MEAN, STD = train_pixels.mean().item(), train_pixels.std().item()   # train split only

def preprocess(images):
    return ((images.float() / 255 - MEAN) / STD).reshape(len(images), -1)

X_train, y_train = preprocess(train_file.data[train_idx]), train_file.targets[train_idx]
X_val, y_val = preprocess(train_file.data[val_idx]), train_file.targets[val_idx]
X_test, y_test = preprocess(test_file.data), test_file.targets      # untouched until Step 10

assert not set(train_idx.tolist()) & set(val_idx.tolist())
print(f"train {tuple(X_train.shape)} | val {tuple(X_val.shape)} | test {tuple(X_test.shape)}")
print(f"normalisation from train split: mean={MEAN:.4f}, std={STD:.4f}")
print("train class counts:", torch.bincount(y_train).tolist())

fig, axes = plt.subplots(2, 8, figsize=(10, 3))
for ax, i in zip(axes.flat, range(16)):
    ax.imshow(train_file.data[train_idx[i]], cmap="gray")
    ax.set_title(int(y_train[i]))
    ax.axis("off")
save_figure("01_sample_digits")



# ==================================================================================================
# Step 3 — The MLP
# ==================================================================================================

class MLP(nn.Module):
    def __init__(self, hidden_dims=(512, 256), dropout=0.2, batch_norm=True):
        super().__init__()
        layers, width = [], 784
        for h in hidden_dims:
            layers.append(nn.Linear(width, h))
            if batch_norm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            width = h
        layers.append(nn.Linear(width, 10))   # logits
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1))

def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(MLP())
print(f"trainable parameters: {n_params(MLP()):,}")



# ==================================================================================================
# Step 4 — The training loop
# ==================================================================================================

def make_optimizer(model, cfg):
    if cfg["optimizer"] == "sgd":   # momentum makes SGD a fair comparison
        return torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9,
                               weight_decay=cfg["weight_decay"])
    opt = torch.optim.AdamW if cfg["optimizer"] == "adamw" else torch.optim.Adam
    return opt(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

@torch.no_grad()
def evaluate(model, X, y, batch_size=4096):
    model.eval()
    logits = torch.cat([model(X[i:i + batch_size].to(device)) for i in range(0, len(X), batch_size)])
    y = y.to(device)
    preds = logits.argmax(1)
    return nn.functional.cross_entropy(logits, y).item(), (preds == y).float().mean().item(), preds.cpu()

def train(cfg, seed=42, verbose=False):
    set_seed(seed)
    model = MLP(cfg["hidden_dims"], cfg["dropout"], cfg["batch_norm"]).to(device)
    optimizer = make_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    loss_fn = nn.CrossEntropyLoss()
    Xtr, ytr = X_train.to(device), y_train.to(device)
    gen = torch.Generator().manual_seed(seed)

    history = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc", "grad_norm"]}
    best_loss, best_state, bad_epochs, start = float("inf"), None, 0, time.time()

    for epoch in range(cfg["max_epochs"]):
        model.train()
        order = torch.randperm(len(Xtr), generator=gen).to(device)
        total_loss, correct, norms = 0.0, 0, []
        for i in range(0, len(Xtr), cfg["batch_size"]):
            idx = order[i:i + cfg["batch_size"]]
            if len(idx) < 2:   # BatchNorm cannot train on a batch of one
                continue
            logits = model(Xtr[idx])
            loss = loss_fn(logits, ytr[idx])
            optimizer.zero_grad()
            loss.backward()
            norms.append(torch.norm(torch.stack([p.grad.norm() for p in model.parameters()])).item())
            optimizer.step()
            total_loss += loss.item() * len(idx)
            correct += (logits.argmax(1) == ytr[idx]).sum().item()

        val_loss, val_acc, _ = evaluate(model, X_val, y_val)
        for k, v in zip(history, [total_loss / len(Xtr), correct / len(Xtr), val_loss, val_acc, np.mean(norms)]):
            history[k].append(v)
        if verbose:
            print(f"epoch {epoch + 1:2d} | train loss {history['train_loss'][-1]:.4f} "
                  f"acc {history['train_acc'][-1]:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f} | "
                  f"grad norm {history['grad_norm'][-1]:.3f} | lr {optimizer.param_groups[0]['lr']:.1e}")

        scheduler.step(val_loss)
        if val_loss < best_loss - 1e-4:
            best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                break

    model.load_state_dict(best_state)
    best = int(np.argmin(history["val_loss"]))
    return model, history, {
        "params": n_params(model), "val_acc": history["val_acc"][best],
        "val_loss": history["val_loss"][best], "train_acc": history["train_acc"][best],
        "best_epoch": best + 1, "epochs": len(history["val_loss"]), "time_s": time.time() - start,
    }



# ==================================================================================================
# Step 5 — Sanity checks
# ==================================================================================================

m = MLP()
out = m(torch.randn(8, 1, 28, 28))
assert out.shape == (8, 10)
assert not torch.allclose(out.sum(1), torch.ones(8))
nn.functional.cross_entropy(out, torch.randint(0, 10, (8,))).backward()
assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())

set_seed(0); a = MLP()
set_seed(0); b = MLP()
assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
assert n_params(MLP(hidden_dims=[])) == 7850   # logistic regression = one linear layer
print("all sanity checks passed")



# ==================================================================================================
# Step 6 — Train the initial model
# ==================================================================================================

runs = []   # every training run is recorded here

def record(stage, name, cfg, seed, info):
    runs.append({"stage": stage, "name": name, "hidden_dims": str(cfg["hidden_dims"]),
                 "optimizer": cfg["optimizer"], "lr": cfg["lr"], "batch": cfg["batch_size"],
                 "dropout": cfg["dropout"], "wd": cfg["weight_decay"], "seed": seed, **info})

_, _, info = train(CONFIG, verbose=True)
record("initial", "B", CONFIG, 42, info)
print(f"\nbest epoch {info['best_epoch']}: val acc {info['val_acc']:.4f} ({info['time_s']:.0f}s)")



# ==================================================================================================
# Step 7 — Architecture experiments
# ==================================================================================================

ARCHS = {"A": [256], "B": [512, 256], "C": [1024, 512, 256], "D": [512, 512, 256, 128]}

arch_results = {}
for name, dims in ARCHS.items():
    cfg = {**CONFIG, "hidden_dims": dims}
    _, _, info = train(cfg)
    record("architecture", name, cfg, 42, info)
    arch_results[name] = (cfg, info)
    print(f"{name}: {str(dims):22s} params {info['params']:>9,} | val acc {info['val_acc']:.4f} | "
          f"train-val gap {info['train_acc'] - info['val_acc']:+.4f} | {info['time_s']:.0f}s")

best_arch = max(arch_results, key=lambda k: arch_results[k][1]["val_acc"])
best_cfg, best_info = arch_results[best_arch]
print("\nbest architecture:", best_arch, best_cfg["hidden_dims"])



# ==================================================================================================
# Step 8 — Hyperparameter experiments
# ==================================================================================================

CHANGES = {
    "lr=3e-4": {"lr": 3e-4}, "lr=3e-3": {"lr": 3e-3},
    "batch=64": {"batch_size": 64}, "batch=256": {"batch_size": 256},
    "dropout=0.1": {"dropout": 0.1}, "dropout=0.3": {"dropout": 0.3},
    "wd=0": {"weight_decay": 0.0}, "wd=1e-3": {"weight_decay": 1e-3},
    "adam": {"optimizer": "adam"},
    "sgd lr=0.01": {"optimizer": "sgd", "lr": 0.01},
    "sgd lr=0.1": {"optimizer": "sgd", "lr": 0.1},
}

candidates = {f"reference ({best_arch})": (best_cfg, best_info)}
for name, change in CHANGES.items():
    cfg = {**best_cfg, **change}
    _, _, info = train(cfg)
    record("hyperparameter", name, cfg, 42, info)
    candidates[name] = (cfg, info)
    print(f"{name:12s} val acc {info['val_acc']:.4f} | val loss {info['val_loss']:.4f} | {info['time_s']:.0f}s")

winner = max(candidates, key=lambda k: candidates[k][1]["val_acc"])
FINAL_CFG = candidates[winner][0]
print("\nselected:", winner)
print(FINAL_CFG)



# ==================================================================================================
# Step 9 — Final model and baselines (3 seeds each)
# ==================================================================================================

GROUPS = {
    "Logistic regression": {**FINAL_CFG, "hidden_dims": [], "dropout": 0.0, "batch_norm": False},
    "Single-hidden-layer MLP": {**FINAL_CFG, "hidden_dims": [256]},
    "Final model": FINAL_CFG,
}

trained = {}
for group, cfg in GROUPS.items():
    trained[group] = []
    for seed in SEEDS:
        model, history, info = train(cfg, seed)
        record("final" if group == "Final model" else "baseline", group, cfg, seed, info)
        trained[group].append({"seed": seed, "model": model, "history": history, "info": info})
        print(f"{group:24s} seed {seed} | val acc {info['val_acc']:.4f} | epochs {info['epochs']}")

best_run = max(trained["Final model"], key=lambda r: r["info"]["val_acc"])
final_model, final_history, final_seed = best_run["model"], best_run["history"], best_run["seed"]
print(f"\nmodel examined in detail: seed {final_seed} (val acc {best_run['info']['val_acc']:.4f})")



# ==================================================================================================
# Step 10 — Evaluate on the untouched test set
# ==================================================================================================

def test_scores(model):
    _, acc, preds = evaluate(model, X_test, y_test)
    p, r, f1, _ = precision_recall_fscore_support(y_test.numpy(), preds.numpy(), average="macro")
    return {"accuracy": acc, "precision": p, "recall": r, "f1": f1}, preds

comparison = []
for group, group_runs in trained.items():
    accs = [test_scores(r["model"])[0]["accuracy"] for r in group_runs]
    comparison.append({
        "model": group, "params": group_runs[0]["info"]["params"],
        "val_acc_mean": np.mean([r["info"]["val_acc"] for r in group_runs]),
        "test_acc_mean": np.mean(accs), "test_acc_std": np.std(accs, ddof=1),
        "test_accs": [round(a, 4) for a in accs],
        "train_time_s": np.mean([r["info"]["time_s"] for r in group_runs]),
    })
comparison = pd.DataFrame(comparison)

scores, test_preds = test_scores(final_model)
cm = confusion_matrix(y_test.numpy(), test_preds.numpy())
pc_p, pc_r, pc_f1, support = precision_recall_fscore_support(y_test.numpy(), test_preds.numpy())

@torch.no_grad()
def latency_ms(model, batch_size, repeats=100):
    model.eval()
    x = torch.randn(batch_size, 784, device=device)
    for _ in range(10):
        model(x)
    times = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))

size_mb = sum(t.numel() * t.element_size() for t in final_model.state_dict().values()) / 1024**2
print(comparison.round(4).to_string(index=False))
print(f"\nseed {final_seed}: " + " | ".join(f"{k} {v:.4f}" for k, v in scores.items()))



# ==================================================================================================
# Step 11 — Plots
# ==================================================================================================

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, key, title in zip(axes.flat, ["train_loss", "val_loss", "train_acc", "val_acc"],
                          ["Training loss", "Validation loss", "Training accuracy", "Validation accuracy"]):
    for r in trained["Final model"]:
        ax.plot(range(1, len(r["history"][key]) + 1), r["history"][key],
                alpha=1 if r["seed"] == final_seed else 0.35, label=f"seed {r['seed']}")
    ax.set_title(title); ax.set_xlabel("epoch"); ax.legend()
plt.tight_layout(); save_figure("02_training_curves_3_seeds")

epochs = range(1, len(final_history["train_loss"]) + 1)
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 3.5))
ax1.plot(epochs, final_history["train_loss"], label="train"); ax1.plot(epochs, final_history["val_loss"], label="validation")
ax2.plot(epochs, final_history["train_acc"], label="train"); ax2.plot(epochs, final_history["val_acc"], label="validation")
ax3.plot(epochs, final_history["grad_norm"])
for ax, title in [(ax1, "Loss"), (ax2, "Accuracy"), (ax3, "Mean gradient norm")]:
    ax.set_title(title); ax.set_xlabel("epoch")
ax1.legend(); ax2.legend()
plt.tight_layout(); save_figure("03_training_curves_selected_seed")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
ax1.imshow(cm, cmap="Blues", norm=plt.matplotlib.colors.PowerNorm(0.3))
for i in range(10):
    for j in range(10):
        if cm[i, j]:
            ax1.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                     color="white" if i == j else "black")
ax1.set(xticks=range(10), yticks=range(10), xlabel="predicted", ylabel="true", title="Confusion matrix (test)")

for values, label, dx in [(pc_p, "precision", -0.2), (pc_r, "recall", 0), (pc_f1, "F1", 0.2)]:
    ax2.plot(np.arange(10) + dx, values, "o", label=label)
ax2.set(xticks=range(10), xlabel="digit", title="Per-class performance (test)")
ax2.legend()
plt.tight_layout(); save_figure("04_confusion_matrix_per_class")

names = list(ARCHS)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
ax1.scatter([arch_results[n][1]["params"] for n in names], [arch_results[n][1]["val_acc"] for n in names])
for n in names:
    ax1.annotate(n, (arch_results[n][1]["params"], arch_results[n][1]["val_acc"]), xytext=(5, 5), textcoords="offset points")
ax1.set(xscale="log", xlabel="parameters", ylabel="validation accuracy", title="Architectures")
ax2.errorbar(comparison["test_acc_mean"], comparison["model"], xerr=comparison["test_acc_std"], fmt="o", capsize=4)
ax2.set(xlabel="test accuracy (mean ± std, 3 seeds)", title="Final model vs baselines")
plt.tight_layout(); save_figure("05_architectures_and_baselines")

def show_examples(indices, title, name):
    with torch.no_grad():
        conf = torch.softmax(final_model(X_test[indices].to(device)), 1).max(1).values.cpu()
    fig, axes = plt.subplots(2, 8, figsize=(11, 3.4))
    for ax, i, c in zip(axes.flat, indices, conf):
        ax.imshow(test_file.data[i], cmap="gray")
        ax.set_title(f"true {int(y_test[i])} → {int(test_preds[i])}\n{float(c):.0%}", fontsize=8)
        ax.axis("off")
    fig.suptitle(title); plt.tight_layout(); save_figure(name)

correct = torch.where(test_preds == y_test)[0]
wrong = torch.where(test_preds != y_test)[0]
show_examples(correct[torch.randperm(len(correct), generator=torch.Generator().manual_seed(0))[:16]], "Correctly classified",
              "06_correct_examples")
show_examples(wrong[:16], "Misclassified", "07_misclassified_examples")



# ==================================================================================================
# Step 12 — Inference demo
# ==================================================================================================

@torch.no_grad()
def predict(model, image, invert=False):
    x = torch.as_tensor(np.asarray(image), dtype=torch.float32)
    x = x / 255 if x.max() > 1 else x
    x = 1 - x if invert else x
    x = ((x - MEAN) / STD).reshape(1, 784).to(device)
    probs = torch.softmax(model.eval()(x), 1)[0].cpu()
    return {"digit": int(probs.argmax()), "confidence": round(float(probs.max()), 4),
            "probabilities": [round(float(p), 4) for p in probs]}

for i in range(5):
    print(f"true {int(test_file.targets[i])} ->", predict(final_model, test_file.data[i].numpy()))



# ==================================================================================================
# Step 13 — Results summary
# ==================================================================================================

pd.set_option("display.width", 250)
table = pd.DataFrame(runs)
table["gap"] = table["train_acc"] - table["val_acc"]
cols = ["stage", "name", "hidden_dims", "optimizer", "lr", "batch", "dropout", "wd", "seed",
        "params", "val_acc", "val_loss", "gap", "best_epoch", "epochs", "time_s"]

print("=== ENVIRONMENT ===")
print(f"device {device} | PyTorch {torch.__version__} | QUICK={QUICK}")
print(f"split: train {len(X_train)} / val {len(X_val)} / test {len(X_test)} | mean {MEAN:.4f} | std {STD:.4f}")

print("\n=== ALL TRAINING RUNS (selection used validation accuracy only) ===")
print(table[cols].round(4).to_string(index=False))

print(f"\n=== SELECTED CONFIGURATION: {winner} ===")
print(FINAL_CFG)

print("\n=== FINAL MODEL VS BASELINES (test set, 3 seeds) ===")
print(comparison.round(4).to_string(index=False))

print(f"\n=== FINAL MODEL, SEED {final_seed} (chosen by validation accuracy), TEST SET ===")
for k, v in scores.items():
    print(f"{k:10s} {v:.4f}")
print(f"errors     {len(wrong)} / {len(y_test)}")
print(f"params     {n_params(final_model):,} | {size_mb:.2f} MB")
print(f"latency    batch 1: {latency_ms(final_model, 1):.3f} ms | batch 1024: {latency_ms(final_model, 1024):.3f} ms ({device})")

print("\n=== PER-CLASS (test set; accuracy = recall) ===")
print(pd.DataFrame({"digit": range(10), "accuracy": pc_r, "precision": pc_p, "f1": pc_f1,
                    "support": support}).round(4).to_string(index=False))

print("\n=== CONFUSION MATRIX (rows = true, columns = predicted) ===")
print(pd.DataFrame(cm).to_string())
