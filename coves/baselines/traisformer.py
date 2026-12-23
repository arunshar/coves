"""TrAISformer as an anomaly scorer.

TrAISformer (D. Nguyen and R. Fablet, arXiv 2109.03958) predicts vessel trajectories. It is not an
anomaly detector. This wrapper trains the authors' model on genuine tracks and scores a track by
its mean negative log-likelihood, so this use of it is an adaptation.

The model code is not copied, because its license is CeCILL-C. It is loaded from a local download
of github.com/CIA-Oceanix/TrAISformer, commit 433de392, and its hash is checked first. The
training loop follows the authors' ``trainers.py``: their loss with blur, AdamW, gradient clipping
at 1, a token-based warm-up and cosine schedule, and the checkpoint with the best validation loss.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from coves.baselines.fourhot import BINS, BURN_IN, to_unit

MODEL_FILE = Path(__file__).resolve().parents[2] / "data" / "external" / "TrAISformer" / "models.py"
MODEL_SHA256 = "490d42e1687ea326e9178459f080de26dbd9cfb14a4aa7e153b09b0cb3f8d0af"


def load_model_class(path: Path = MODEL_FILE):
    """Import the authors' TrAISformer class after checking that the file is the pinned one."""
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError(f"{path} is not the pinned TrAISformer models.py")
    spec = importlib.util.spec_from_file_location("traisformer_models", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TrAISformer


def make_config(max_seqlen: int, layers: int = 8, heads: int = 8, width: int = 1,
                epochs: int = 50, batch: int = 32) -> SimpleNamespace:
    """The authors' settings with this study's bins. ``width`` divides the embedding sizes."""
    emb = [256 // width, 256 // width, 128 // width, 128 // width]
    return SimpleNamespace(
        lat_size=BINS[0], lon_size=BINS[1], sog_size=BINS[2], cog_size=BINS[3],
        full_size=sum(BINS), n_lat_embd=emb[0], n_lon_embd=emb[1], n_sog_embd=emb[2],
        n_cog_embd=emb[3], n_embd=sum(emb), n_head=heads, n_layer=layers, max_seqlen=max_seqlen,
        mode="pos", blur=True, blur_learnable=False, blur_n=2, blur_loss_w=1.0,
        embd_pdrop=0.1, resid_pdrop=0.1, attn_pdrop=0.1, learning_rate=6e-4, betas=(0.9, 0.95),
        grad_norm_clip=1.0, weight_decay=0.1, warmup_tokens=512 * 20, max_epochs=epochs,
        batch_size=batch)


def lr_multiplier(tokens: int, warmup: int, final: int) -> float:
    """The authors' schedule: linear warm-up, then cosine decay to a floor of 0.1."""
    if tokens < warmup:
        return tokens / max(1, warmup)
    progress = (tokens - warmup) / max(1, final - warmup)
    return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))


class TrAISformerScorer:
    """Unsupervised baseline. It trains on genuine tracks only."""

    def __init__(self, layers: int = 8, heads: int = 8, width: int = 1, epochs: int = 50,
                 batch: int = 32, val_frac: float = 0.1, device: str = "cpu",
                 encode=to_unit, patience: int | None = None):
        """With ``patience`` training stops after that many epochs without a gain in validation
        loss. The kept weights are the best ones either way, as published."""
        self.kw = dict(layers=layers, heads=heads, width=width, epochs=epochs, batch=batch)
        self.val_frac, self.device = val_frac, device
        self.encode, self.patience = encode, patience

    def fit(self, genuine: torch.Tensor, seed: int = 0) -> "TrAISformerScorer":
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        x = self.encode(genuine).to(self.device)
        n_val = max(1, int(self.val_frac * len(x)))
        train, val = x[n_val:], x[:n_val]
        T = x.shape[1]
        cfg = make_config(T, **self.kw)
        self.model = load_model_class()(cfg).to(self.device)
        opt = self.model.configure_optimizers(cfg)
        # the authors set 2 * tracks * max_seqlen and count tokens over all 4 channels
        final = 2 * len(train) * T
        tokens, best, self.history = 0, float("inf"), []
        for epoch in range(cfg.max_epochs):
            self.model.train()
            order, total = torch.randperm(len(train), generator=g), 0.0
            for i in range(0, len(train), cfg.batch_size):
                b = train[order[i:i + cfg.batch_size]]
                _, loss = self.model(b, with_targets=True)
                self.model.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_norm_clip)
                opt.step()
                tokens += b.numel()
                for group in opt.param_groups:
                    group["lr"] = cfg.learning_rate * lr_multiplier(tokens, cfg.warmup_tokens, final)
                total += loss.item() * len(b)
            val_loss = self._loss(val, cfg.batch_size)
            self.history.append((total / len(train), val_loss))
            if val_loss < best:
                best, state, best_epoch = val_loss, copy.deepcopy(self.model.state_dict()), epoch
            elif self.patience and best < float("inf") and epoch - best_epoch >= self.patience:
                break
        if not math.isfinite(best):
            raise FloatingPointError("TrAISformer training diverged")
        self.model.load_state_dict(state)
        return self

    @torch.no_grad()
    def _loss(self, x: torch.Tensor, batch: int) -> float:
        self.model.eval()
        return sum(self.model(x[i:i + batch], with_targets=True)[1].item() * len(x[i:i + batch])
                   for i in range(0, len(x), batch)) / len(x)

    @torch.no_grad()
    def scores(self, x: torch.Tensor, chunk: int = 256) -> dict[str, np.ndarray]:
        """Mean negative log-likelihood of steps after the burn-in, summed over the 4 channels."""
        self.model.eval()
        unit = self.encode(x).to(self.device)
        out = []
        for i in range(0, len(unit), chunk):
            u = unit[i:i + chunk]
            target = (u * torch.tensor(BINS, device=u.device)).long()[:, 1:]
            logits = self.model(u)[0][:, :-1]
            nll = sum(F.cross_entropy(part.transpose(1, 2), target[..., c], reduction="none")
                      for c, part in enumerate(logits.split(BINS, dim=-1)))
            out.append(nll[:, BURN_IN - 1:].mean(1).cpu())
        return {"nll": torch.cat(out).numpy()}
