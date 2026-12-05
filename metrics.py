import time

import PIL.Image as Image
import torch
import torchvision.transforms as T
from ignite.engine import Engine, Events
from ignite.metrics import FID, InceptionScore
from torch.utils.data import DataLoader, TensorDataset


def resize_299(batch):
    # uint8 (B, 3, H, W) -> float (B, 3, 299, 299) in [0, 1], PIL bilinear as in the Ignite tutorial
    to_pil, to_tensor = T.ToPILImage(), T.ToTensor()
    return torch.stack([to_tensor(to_pil(img).resize((299, 299), Image.BILINEAR)) for img in batch])


class FidIs:
    """FID and Inception Score with PyTorch-Ignite. Call with (fake_uint8, real_uint8)."""

    def __init__(self, device):
        self.device = device
        self.verbose = True
        self.engine = Engine(self._step)
        FID(device=device).attach(self.engine, "fid")
        InceptionScore(device=device, output_transform=lambda out: out[0]).attach(self.engine, "is")
        self.engine.add_event_handler(Events.EPOCH_STARTED, self._on_start)
        self.engine.add_event_handler(Events.ITERATION_COMPLETED, self._on_iter)

    def _step(self, engine, batch):
        fake, real = batch
        return resize_299(fake).to(self.device), resize_299(real).to(self.device)

    def _on_start(self, engine):
        self.t0 = time.time()

    def _on_iter(self, engine):
        # Print progress about 10 times per run
        i, n = engine.state.iteration, engine.state.epoch_length
        if self.verbose and (i % max(1, n // 10) == 0 or i == n):
            elapsed = time.time() - self.t0
            print(f"  FID/IS batch {i}/{n} | {elapsed / 60:.1f} min | ETA {elapsed / i * (n - i) / 60:.1f} min", flush=True)

    def __call__(self, fake_u8, real_u8, batch_size=50, verbose=True):
        n = min(len(fake_u8), len(real_u8))
        loader = DataLoader(TensorDataset(fake_u8[:n], real_u8[:n]), batch_size=batch_size)
        self.verbose = verbose
        self.engine.state.max_epochs = None  # start a fresh run, even after an interrupted one
        self.engine.run(loader, max_epochs=1)
        return float(self.engine.state.metrics["fid"]), float(self.engine.state.metrics["is"])


def real_baseline(fid_is, images, n=1000, seed=2024):
    """FID/IS between two disjoint random sets of n real images (best case for the same n)."""
    perm = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed))
    return fid_is(images[perm[:n]], images[perm[n:2 * n]])
