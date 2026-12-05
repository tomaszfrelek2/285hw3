import matplotlib.pyplot as plt
import numpy as np
from torchvision.utils import save_image

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "savefig.dpi": 300, "savefig.bbox": "tight",
})


def moving_avg(y, w):
    w = max(1, min(w, len(y)))
    c = np.cumsum(np.insert(np.asarray(y, dtype=float), 0, 0.0))
    return (c[w:] - c[:-w]) / w


def save_grid(images_u8, path, nrow=8):
    save_image(images_u8.float() / 255, path, nrow=nrow, padding=2, pad_value=1.0)


def plot_loss(log, path, window=500):
    steps, loss = np.array(log["step"]), np.array(log["loss"])
    avg = moving_avg(loss, window)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot(steps, loss, color="#b6d5f8", lw=0.4, label="per step")
    ax.plot(steps[len(steps) - len(avg):], avg, color=BLUE, lw=1.5, label=f"{window}-step avg.")
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("MSE loss")
    ax.legend(frameon=False)
    fig.savefig(path)
    plt.show()


def plot_loss_by_timestep(log, path):
    # Mean loss per timestep bucket, averaged over the last 10% of training
    bl = np.array(log["bucket_loss"])
    tail = bl[-max(1, len(bl) // 10):].mean(0)
    n = len(tail)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot(np.arange(n) * 1000 / n + 500 / n, tail, marker="o", ms=4, color=BLUE)
    ax.set_yscale("log")
    ax.set_xlabel("timestep t")
    ax.set_ylabel("MSE loss")
    fig.savefig(path)
    plt.show()


def plot_fid_is(log, path, real_fid=None, real_is=None):
    # FID and IS during training; dashed lines are the real-data values
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.3))
    for ax, key, color, ref, name in [(axs[0], "eval_fid", BLUE, real_fid, "FID"),
                                      (axs[1], "eval_is", ORANGE, real_is, "IS")]:
        ax.plot(log["eval_step"], log[key], marker="o", ms=4, color=color)
        if ref is not None:
            ax.axhline(ref, color=GRAY, ls="--", lw=0.8)
        ax.set_xlabel("training step")
        ax.set_ylabel(name)
    fig.tight_layout()
    fig.savefig(path)
    plt.show()
