import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image

DATASET = "rushilprajapati/data-final"
IMG_SIZE = 64
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def download_dataset(name):
    # kagglehub reads KAGGLE_API_TOKEN from the environment.
    # On Colab, fall back to the secret with the same name.
    if not os.environ.get("KAGGLE_API_TOKEN"):
        try:
            from google.colab import userdata
            os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN")
        except Exception:
            pass
    import kagglehub
    return Path(kagglehub.dataset_download(name))


def list_images(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)


def find_histo_dir(root):
    # Outermost folder with "histo" in its name
    dirs = [d for d in [root, *root.rglob("*")] if d.is_dir() and "histo" in d.name.lower()]
    if not dirs:
        raise FileNotFoundError(f"No folder with 'histo' in its name under {root}")
    return min(dirs, key=lambda d: len(d.parts))


def load_image(path, size):
    tf = T.Compose([
        T.Resize(size, interpolation=T.InterpolationMode.BICUBIC, antialias=True),
        T.CenterCrop(size),
        T.PILToTensor(),
    ])
    with Image.open(path) as im:
        return tf(im.convert("RGB"))


def load_dataset(cache_path):
    """All training images as a uint8 tensor (N, 3, S, S). Cached after the first run."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        return torch.load(cache_path)
    folder = find_histo_dir(download_dataset(DATASET))
    paths = list_images(folder)
    print(f"Using {folder} ({len(paths)} images)")
    with ThreadPoolExecutor(16) as ex:
        images = torch.stack(list(ex.map(partial(load_image, size=IMG_SIZE), paths)))
    torch.save(images, cache_path)
    return images


def to_float(x_u8):
    # uint8 [0, 255] -> float [-1, 1]
    return x_u8.float() / 127.5 - 1.0


def to_uint8(x):
    # float [-1, 1] -> uint8 [0, 255]
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def augment(x):
    # Random flips and 90-degree rotations (tissue has no fixed orientation)
    def coin():
        return torch.rand(x.shape[0], 1, 1, 1, device=x.device) < 0.5
    x = torch.where(coin(), x.flip(3), x)
    x = torch.where(coin(), x.flip(2), x)
    x = torch.where(coin(), x.transpose(2, 3), x)
    return x
