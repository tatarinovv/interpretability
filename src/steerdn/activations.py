"""Collecting the natural-activation dataset the denoiser is trained on."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import torch
from torch import Tensor

from .model import HookedLM
from .utils import ensure_dir, torch_load

FALLBACK_CORPUS = [
    "The history of the printing press is a history of falling costs.",
    "In the morning the fog lay over the harbour like a grey sheet.",
    "A neural network is a parameterised function fitted by gradient descent.",
    "She opened the letter and read it twice before saying anything.",
    "The committee met on Tuesday to review the quarterly figures.",
    "Photosynthesis converts light energy into chemical energy in plants.",
]


def load_corpus(
    name: str = "NeelNanda/pile-10k",
    n_docs: int = 4000,
    min_chars: int = 400,
    split: str = "train",
    text_key: str = "text",
) -> List[str]:
    """Load a plain-text corpus, with graceful fallbacks for offline runs."""
    if name == "__fallback__":
        return [" ".join(FALLBACK_CORPUS) for _ in range(max(n_docs, 8))]
    try:
        from datasets import load_dataset

        if name in ("wikitext", "wikitext-103-raw-v1"):
            ds = load_dataset("wikitext", "wikitext-103-raw-v1", split=split, streaming=True)
        else:
            ds = load_dataset(name, split=split, streaming=True)
        texts: List[str] = []
        for row in ds:
            t = row.get(text_key) or ""
            if len(t) >= min_chars:
                texts.append(t[:4000])
            if len(texts) >= n_docs:
                break
        if texts:
            return texts
    except Exception as e:  # pragma: no cover - offline / dataset unavailable
        print(f"[activations] corpus '{name}' unavailable ({e}); using fallback corpus")
    return [" ".join(FALLBACK_CORPUS) for _ in range(max(n_docs // 10, 8))]


@dataclass
class ActivationStats:
    """Per-dimension statistics + a PCA basis of the natural activation manifold."""

    mean: Tensor          # [D]
    std: Tensor           # [D]
    mean_norm: float      # E[||h||]
    pca_components: Tensor  # [k, D] (rows orthonormal, on centred data)
    pca_eigvals: Tensor     # [k]

    def to(self, device, dtype=torch.float32) -> "ActivationStats":
        return ActivationStats(
            self.mean.to(device, dtype), self.std.to(device, dtype), float(self.mean_norm),
            self.pca_components.to(device, dtype), self.pca_eigvals.to(device, dtype),
        )

    def save(self, path: str | Path) -> None:
        ensure_dir(Path(path).parent)
        torch.save(
            {
                "mean": self.mean.cpu(), "std": self.std.cpu(), "mean_norm": self.mean_norm,
                "pca_components": self.pca_components.cpu(), "pca_eigvals": self.pca_eigvals.cpu(),
            },
            path,
        )

    @staticmethod
    def load(path: str | Path) -> "ActivationStats":
        d = torch_load(path, map_location="cpu")
        return ActivationStats(d["mean"], d["std"], float(d["mean_norm"]),
                               d["pca_components"], d["pca_eigvals"])


@torch.no_grad()
def collect_activations(
    lm: HookedLM,
    texts: Sequence[str],
    max_tokens: int = 200_000,
    seq_len: int = 128,
    batch_size: int = 8,
    keep_prob: float = 1.0,
    seed: int = 0,
    verbose: bool = True,
) -> Tensor:
    """Residual-stream activations at the steering site. -> [N, D] float16 (CPU).

    ``keep_prob`` subsamples token positions so that a long corpus can be covered
    without storing every activation.
    """
    g = torch.Generator().manual_seed(seed)
    chunks: List[Tensor] = []
    total = 0
    for i in range(0, len(texts), batch_size):
        enc = lm.encode(texts[i : i + batch_size], max_length=seq_len)
        h = lm.hidden_states(enc["input_ids"], enc["attention_mask"])
        mask = enc["attention_mask"].bool()
        h = h[mask].to(torch.float32).cpu()
        if keep_prob < 1.0:
            sel = torch.rand(h.shape[0], generator=g) < keep_prob
            h = h[sel]
        chunks.append(h.to(torch.float16))
        total += h.shape[0]
        if verbose and (i // batch_size) % 25 == 0:
            print(f"[activations] {total}/{max_tokens} tokens", flush=True)
        if total >= max_tokens:
            break
    acts = torch.cat(chunks, 0)[:max_tokens]
    if verbose:
        print(f"[activations] collected {tuple(acts.shape)}")
    return acts


def compute_stats(acts: Tensor, n_components: int = 128) -> ActivationStats:
    x = acts.to(torch.float32)
    mean = x.mean(0)
    std = x.std(0).clamp_min(1e-5)
    mean_norm = float(x.norm(dim=-1).mean())
    xc = x - mean
    # randomised SVD would be faster, but D=768 makes the exact one cheap enough
    n = min(50_000, xc.shape[0])
    idx = torch.randperm(xc.shape[0])[:n]
    cov = (xc[idx].T @ xc[idx]) / max(n - 1, 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    order = torch.argsort(eigvals, descending=True)[:n_components]
    return ActivationStats(mean, std, mean_norm, eigvecs[:, order].T.contiguous(), eigvals[order])


@torch.no_grad()
def tokenize_corpus(
    lm: HookedLM, texts: Sequence[str], seq_len: int = 128, max_sequences: int = 4000
) -> Tensor:
    """Pack the corpus into fixed-length token blocks (for LM-loss training / KL eval)."""
    ids: List[int] = []
    eos = lm.tokenizer.eos_token_id
    for t in texts:
        ids.extend(lm.tokenizer(t, truncation=True, max_length=seq_len * 4)["input_ids"])
        ids.append(eos)
        if len(ids) >= seq_len * max_sequences:
            break
    n = len(ids) // seq_len
    if n == 0:
        raise ValueError("corpus too small for the requested seq_len")
    return torch.tensor(ids[: n * seq_len], dtype=torch.long).view(n, seq_len)


class ActivationBuffer:
    """Minimal shuffled buffer over a big [N, D] activation tensor."""

    def __init__(self, acts: Tensor, batch_size: int = 4096, device="cuda", seed: int = 0):
        self.acts = acts
        self.batch_size = batch_size
        self.device = device
        self.g = torch.Generator().manual_seed(seed)

    def __iter__(self):
        return self

    def __next__(self) -> Tensor:
        idx = torch.randint(0, self.acts.shape[0], (self.batch_size,), generator=self.g)
        return self.acts[idx].to(self.device, dtype=torch.float32)

    def sample(self, n: Optional[int] = None) -> Tensor:
        n = n or self.batch_size
        idx = torch.randint(0, self.acts.shape[0], (n,), generator=self.g)
        return self.acts[idx].to(self.device, dtype=torch.float32)
