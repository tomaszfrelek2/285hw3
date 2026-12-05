import numpy as np
import torch

from data import IMG_SIZE, to_uint8

T = 1000
BETA_START, BETA_END = 1e-4, 0.02


class Diffusion:
    """Gaussian diffusion with a linear beta schedule (Ho et al., 2020)."""

    def __init__(self, device, amp_dtype=None):
        self.T = T
        self.img_size = IMG_SIZE
        self.device = device
        self.amp_dtype = amp_dtype

        betas = torch.linspace(BETA_START, BETA_END, T, dtype=torch.float64)
        alphas = 1.0 - betas
        ab = torch.cumprod(alphas, 0)                                  # alpha-bar_t
        ab_prev = torch.cat([torch.ones(1, dtype=torch.float64), ab[:-1]])
        post_var = betas * (1 - ab_prev) / (1 - ab)

        def f(v):
            return v.float().to(device)
        self.alphas_cumprod = f(ab)
        self.sqrt_ab = f(ab.sqrt())
        self.sqrt_1m_ab = f((1 - ab).sqrt())
        # Posterior q(x_{t-1} | x_t, x_0): mean = c1 * x0 + c2 * x_t
        self.post_c1 = f(betas * ab_prev.sqrt() / (1 - ab))
        self.post_c2 = f((1 - ab_prev) * alphas.sqrt() / (1 - ab))
        # Log variance, with the t=0 value replaced by t=1 (it is 0)
        self.post_logvar = f(torch.log(torch.cat([post_var[1:2], post_var[1:]])))

    def eps(self, model, x, t):
        # Model call with mixed precision; output in fp32
        with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None):
            return model(x, t).float()

    def q_sample(self, x0, t, noise):
        # Sample x_t ~ q(x_t | x_0)
        return self.sqrt_ab[t][:, None, None, None] * x0 + self.sqrt_1m_ab[t][:, None, None, None] * noise

    def loss(self, model, x0):
        """Simple loss: MSE between true and predicted noise. Also returns per-sample loss and t."""
        t = torch.randint(0, self.T, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        pred = self.eps(model, self.q_sample(x0, t, noise), t)
        per_sample = (pred - noise).pow(2).mean(dim=(1, 2, 3))
        return per_sample.mean(), per_sample.detach(), t

    def predict_x0(self, x, i, eps):
        return ((x - self.sqrt_1m_ab[i] * eps) / self.sqrt_ab[i]).clamp(-1, 1)

    @torch.no_grad()
    def ddpm_sample(self, model, n, generator=None):
        # Ancestral sampling over all T steps
        shape = (n, 3, self.img_size, self.img_size)
        x = torch.randn(shape, device=self.device, generator=generator)
        for i in reversed(range(self.T)):
            t = torch.full((n,), i, device=self.device, dtype=torch.long)
            x0 = self.predict_x0(x, i, self.eps(model, x, t))
            mean = self.post_c1[i] * x0 + self.post_c2[i] * x
            if i > 0:
                x = mean + torch.exp(0.5 * self.post_logvar[i]) * torch.randn(shape, device=self.device, generator=generator)
            else:
                x = mean
        return x

    @torch.no_grad()
    def ddim_sample(self, model, n, steps=50, generator=None):
        # Deterministic DDIM (eta = 0) on a subsequence of timesteps
        ts = np.linspace(0, self.T - 1, steps).round().astype(int)[::-1].tolist()
        x = torch.randn((n, 3, self.img_size, self.img_size), device=self.device, generator=generator)
        for j, i in enumerate(ts):
            a = self.alphas_cumprod[i]
            a_prev = self.alphas_cumprod[ts[j + 1]] if j + 1 < len(ts) else torch.tensor(1.0, device=self.device)
            t = torch.full((n,), i, device=self.device, dtype=torch.long)
            x0 = self.predict_x0(x, i, self.eps(model, x, t))
            eps = (x - a.sqrt() * x0) / (1 - a).sqrt()  # noise consistent with the clipped x0
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        return x

    @torch.no_grad()
    def generate(self, model, n, sampler="ddim", steps=50, batch=250, seed=0):
        """Generate n images as a uint8 CPU tensor. sampler is "ddim" or "ddpm"."""
        model.eval()
        g = torch.Generator(device=self.device).manual_seed(seed)
        out = []
        for i in range(0, n, batch):
            b = min(batch, n - i)
            if sampler == "ddpm":
                x = self.ddpm_sample(model, b, g)
            else:
                x = self.ddim_sample(model, b, steps, g)
            out.append(to_uint8(x).cpu())
        return torch.cat(out)
