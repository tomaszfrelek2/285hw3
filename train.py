import copy
import os
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

from data import augment, to_float
from diffusion import Diffusion
from model import UNet

BATCH_SIZE = 64
LR = 2e-4
WARMUP_STEPS = 1000
TRAIN_STEPS = 22000
GRAD_CLIP = 1.0
EMA_DECAY = 0.9995

LOG_EVERY = 100
CKPT_EVERY = 2000
EVAL_EVERY = 5000        # FID/IS during training
EVAL_N = 1000            # samples per evaluation
EVAL_DDIM_STEPS = 50
N_BUCKETS = 10           # timestep buckets for the loss-by-timestep log


def new_log():
    return dict(step=[], loss=[],                    # loss at every step
                bucket_step=[], bucket_loss=[],      # mean loss per timestep bucket, every log_every steps
                eval_step=[], eval_fid=[], eval_is=[])


def train(images, out_dir, device, amp_dtype, fid_is):
    """Train the DDPM and return (ema_model, log, state).

    Resumes from out_dir/ckpt.pt if it exists. If that checkpoint already
    reached TRAIN_STEPS, nothing is trained and the saved model is returned.
    """
    out = Path(out_dir)
    ckpt_path = out / "ckpt.pt"
    (out / "samples_during_training").mkdir(parents=True, exist_ok=True)

    diffusion = Diffusion(device, amp_dtype)
    model = UNet().to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    log, state = new_log(), dict(step=0, train_time_s=0.0)

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        if scaler.is_enabled() and ck["scaler"]:
            scaler.load_state_dict(ck["scaler"])
        log, state = ck["log"], ck["state"]
        print(f"Loaded checkpoint at step {state['step']} ({state['train_time_s'] / 3600:.2f} h trained)")

    def save_checkpoint():
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                        scaler=scaler.state_dict(), log=log, state=state), tmp)
        os.replace(tmp, ckpt_path)

    def evaluate_during_training(step):
        # Sample grid + FID/IS of eval_n DDIM samples against random training images
        fake = diffusion.generate(ema, EVAL_N, "ddim", EVAL_DDIM_STEPS, seed=step)
        save_image(fake[:64].float() / 255, out / "samples_during_training" / f"step_{step:06d}.png",
                   nrow=8, padding=2, pad_value=1.0)
        idx = torch.randperm(len(images), generator=torch.Generator().manual_seed(step))[:EVAL_N]
        fid, isc = fid_is(fake, images[idx], verbose=False)
        log["eval_step"].append(step)
        log["eval_fid"].append(fid)
        log["eval_is"].append(isc)
        print(f"  [eval @ {step}] FID = {fid:.4f} | IS = {isc:.3f}")
        model.train()

    if state["step"] >= TRAIN_STEPS:
        return ema, log, state

    data = images.to(device)
    losses = []
    bucket_sum = torch.zeros(N_BUCKETS, device=device)
    bucket_cnt = torch.zeros(N_BUCKETS, device=device)
    t_last, step_last = time.time(), state["step"]
    model.train()

    while state["step"] < TRAIN_STEPS:
        step = state["step"]
        lr = LR * min(1.0, (step + 1) / WARMUP_STEPS)  # linear warm-up, then constant
        for g in opt.param_groups:
            g["lr"] = lr

        x = augment(to_float(data[torch.randint(0, len(data), (BATCH_SIZE,), device=device)]))
        loss, per_sample, t = diffusion.loss(model, x)

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(opt)
        scaler.update()

        with torch.no_grad():
            # EMA, with a smaller decay early on
            d = min(EMA_DECAY, (1 + step) / (10 + step))
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - d)
            b = t * N_BUCKETS // diffusion.T
            bucket_sum.index_add_(0, b, per_sample)
            bucket_cnt.index_add_(0, b, torch.ones_like(per_sample))
        losses.append(loss.detach())
        state["step"] = step = step + 1

        if step % LOG_EVERY == 0 or step == TRAIN_STEPS:
            vals = torch.stack(losses).cpu().tolist()
            log["step"] += list(range(step - len(vals) + 1, step + 1))
            log["loss"] += vals
            log["bucket_step"].append(step)
            log["bucket_loss"].append((bucket_sum / bucket_cnt.clamp(min=1)).cpu().tolist())
            losses = []
            bucket_sum.zero_()
            bucket_cnt.zero_()

            now = time.time()
            state["train_time_s"] += now - t_last
            speed = (step - step_last) / (now - t_last)
            t_last, step_last = now, step
            eta = (TRAIN_STEPS - step) / speed / 60
            print(f"step {step:6d}/{TRAIN_STEPS} | loss {np.mean(vals):.4f} | {speed:.2f} it/s | ETA {eta:.0f} min")

        if step % EVAL_EVERY == 0 or step == TRAIN_STEPS:
            evaluate_during_training(step)
            t_last = time.time()  # evaluation time does not count as training time
        if step % CKPT_EVERY == 0 or step == TRAIN_STEPS:
            save_checkpoint()

    print(f"Done: {state['step']} steps, {state['train_time_s'] / 3600:.2f} h")
    return ema, log, state
