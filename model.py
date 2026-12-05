import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def group_norm(c):
    return nn.GroupNorm(32 if c % 32 == 0 else 8, c)


class TimeEmbedding(nn.Module):
    # Sinusoidal embedding of t, followed by an MLP
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim * 4))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        args = t.float()[:, None] * freqs[None]
        return self.mlp(torch.cat([args.sin(), args.cos()], dim=1))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim, dropout):
        super().__init__()
        self.n1 = group_norm(cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(tdim, cout)
        self.n2 = group_norm(cout)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        # Start each block as the identity
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.temb(F.silu(temb))[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return self.skip(x) + h


class AttnBlock(nn.Module):
    # Multi-head self-attention over pixels
    def __init__(self, c, heads):
        super().__init__()
        self.heads = heads
        self.norm = group_norm(c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W)
        q, k, v = qkv.permute(1, 0, 2, 4, 3).unbind(0)  # each (B, heads, HW, C/heads)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    """Noise predictor eps(x_t, t), following the DDPM U-Net."""

    def __init__(self, img_ch=3, base=64, mult=(1, 2, 3, 4), nres=2, attn_res=(16, 8),
                 heads=4, dropout=0.1, img_size=64):
        super().__init__()
        tdim = base * 4
        self.temb = TimeEmbedding(base)
        self.inc = nn.Conv2d(img_ch, base, 3, padding=1)

        # Encoder; chs tracks the channels of each skip connection
        self.down = nn.ModuleList()
        chs, ch, res = [base], base, img_size
        for i, m in enumerate(mult):
            for _ in range(nres):
                block = nn.ModuleList([ResBlock(ch, base * m, tdim, dropout)])
                ch = base * m
                if res in attn_res:
                    block.append(AttnBlock(ch, heads))
                self.down.append(block)
                chs.append(ch)
            if i != len(mult) - 1:
                self.down.append(Downsample(ch))
                chs.append(ch)
                res //= 2

        self.mid = nn.ModuleList([ResBlock(ch, ch, tdim, dropout), AttnBlock(ch, heads),
                                  ResBlock(ch, ch, tdim, dropout)])

        # Decoder
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mult))):
            for _ in range(nres + 1):
                block = nn.ModuleList([ResBlock(ch + chs.pop(), base * m, tdim, dropout)])
                ch = base * m
                if res in attn_res:
                    block.append(AttnBlock(ch, heads))
                self.up.append(block)
            if i != 0:
                self.up.append(Upsample(ch))
                res *= 2

        self.out = nn.Sequential(group_norm(ch), nn.SiLU(), nn.Conv2d(ch, img_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t):
        temb = self.temb(t)
        h = self.inc(x)
        skips = [h]
        for layer in self.down:
            if isinstance(layer, Downsample):
                h = layer(h)
            else:
                h = layer[0](h, temb)
                for attn in layer[1:]:
                    h = attn(h)
            skips.append(h)

        h = self.mid[0](h, temb)
        h = self.mid[1](h)
        h = self.mid[2](h, temb)

        for layer in self.up:
            if isinstance(layer, Upsample):
                h = layer(h)
            else:
                h = layer[0](torch.cat([h, skips.pop()], dim=1), temb)
                for attn in layer[1:]:
                    h = attn(h)
        return self.out(h)

