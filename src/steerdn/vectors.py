"""Sources of steering directions, and the train/validation firewall.

Two families are supported:

* **SAE decoder directions** (``gpt2-small-res-jb`` by default) -- monosemantic,
  cheap to get in bulk, and they come with a natural concept score (re-encode
  the generated text and read the feature back).
* **Difference-of-means "persona" vectors** -- computed from contrastive prompt
  sets.  No extra dependency, and they are the kind of vector the persona-vectors
  pipeline actually steers with, so they are a useful robustness check that our
  denoiser is not overfitted to SAE geometry.

The **firewall** matters for the task: the denoiser must never see the directions
it is evaluated on.  ``split_features`` produces disjoint ``train`` / ``val``
index sets from one deterministic shuffle, and only the ``train`` half is ever
handed to the training code (see ``steerdn.train``).  Persona vectors are
validation-only by construction: they are built from a held-out concept list.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .model import HookedLM, sae_id_for_layer
from .utils import unit


@dataclass
class SteeringVector:
    """A unit-norm direction plus everything needed to score it."""

    name: str
    v: Tensor                      # [D], unit norm
    source: str                    # "sae" | "diffmean"
    feature_id: Optional[int] = None
    meta: Dict = field(default_factory=dict)

    def to(self, device, dtype=torch.float32) -> "SteeringVector":
        return SteeringVector(self.name, self.v.to(device, dtype=dtype), self.source,
                              self.feature_id, dict(self.meta))


# --------------------------------------------------------------------- SAE
def load_sae(
    release: str = "gpt2-small-res-jb",
    layer: int = 6,
    sae_id: Optional[str] = None,
    device: str = "cuda",
):
    """Load an SAE, tolerating both the tuple and single-object return APIs."""
    from sae_lens import SAE

    sae_id = sae_id or sae_id_for_layer(layer, release)
    out = SAE.from_pretrained(release=release, sae_id=sae_id, device=str(device))
    sae = out[0] if isinstance(out, (tuple, list)) else out
    sae.eval()
    for p in sae.parameters():
        p.requires_grad_(False)
    return sae


def sae_decoder_directions(sae, feature_ids: Sequence[int]) -> Tensor:
    """Rows of ``W_dec`` for the given features, L2-normalised. -> [n, D]"""
    w_dec = sae.W_dec  # [d_sae, d_model]
    v = w_dec[torch.as_tensor(list(feature_ids), device=w_dec.device)].to(torch.float32)
    return unit(v)


@torch.no_grad()
def rank_features_by_activity(
    sae,
    lm: HookedLM,
    texts: Sequence[str],
    batch_size: int = 8,
    max_length: int = 128,
    top_n: int = 512,
    min_density: float = 1e-4,
    max_density: float = 5e-2,
) -> List[int]:
    """Pick features that actually fire on natural text (and are not dead / ultra-dense).

    Ultra-dense features are usually token-position or "context" features whose
    steering behaviour is degenerate; dead features give a meaningless concept
    score.  We keep the middle of the density spectrum and rank by mean activation.
    """
    d_sae = sae.W_dec.shape[0]
    dev = sae.W_dec.device
    act_sum = torch.zeros(d_sae, device=dev, dtype=torch.float32)
    fire_count = torch.zeros(d_sae, device=dev, dtype=torch.float32)
    n_tok = 0
    for i in range(0, len(texts), batch_size):
        enc = lm.encode(texts[i : i + batch_size], max_length=max_length)
        h = lm.hidden_states(enc["input_ids"], enc["attention_mask"]).to(torch.float32)
        mask = enc["attention_mask"].bool()
        h = h[mask]  # [n_tok, D]
        feats = sae.encode(h.to(sae.W_dec.dtype)).to(torch.float32)
        act_sum += feats.sum(0)
        fire_count += (feats > 0).float().sum(0)
        n_tok += h.shape[0]
    density = fire_count / max(n_tok, 1)
    mean_act = act_sum / max(n_tok, 1)
    ok = (density > min_density) & (density < max_density)
    scores = torch.where(ok, mean_act, torch.full_like(mean_act, -1.0))
    ids = torch.topk(scores, k=min(top_n, d_sae)).indices.tolist()
    return [int(i) for i in ids]


def split_features(
    feature_ids: Sequence[int], n_val: int = 8, seed: int = 0
) -> Tuple[List[int], List[int]]:
    """Deterministic disjoint split. ``val`` features are *never* shown to training."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(feature_ids), generator=g).tolist()
    ids = [int(feature_ids[i]) for i in perm]
    val = ids[:n_val]
    train = ids[n_val:]
    assert not (set(val) & set(train))
    return train, val


@torch.no_grad()
def interference_free_direction(sae, feature_id: int, ridge: float = 1.0) -> Tensor:
    """A steering direction chosen to activate *one* SAE feature and no others.

    Steering with a decoder column ``W_dec[t]`` is interference-prone: decoder
    directions are not orthogonal, so injecting one drags its neighbours along
    (this is the superposition-interference hypothesis of the report).  To first
    order the SAE reads a perturbation ``d`` as ``Δf ≈ W_enc d``, so the direction
    that produces the one-hot response ``e_t`` is the ridge solution

        d* = argmin_d ‖W_enc d − e_t‖² + λ‖d‖²
           = (W_encᵀ W_enc + λI)⁻¹ W_encᵀ e_t

    which is a single ``d_model × d_model`` solve (768×768 for GPT-2 small) and
    costs nothing at inference.  It is a *zero-parameter* competitor to the
    denoiser, and a useful control: if it captures most of the benefit, then the
    damage was mostly interference and a learned denoiser is overkill.
    """
    w_enc = sae.W_enc  # sae_lens convention: [d_in, d_sae]
    if w_enc.shape[0] != sae.W_dec.shape[1]:  # be tolerant of the transposed layout
        w_enc = w_enc.T
    w = w_enc.to(torch.float32)                       # [d_in, d_sae]
    d_in = w.shape[0]
    a = w @ w.T + ridge * torch.eye(d_in, device=w.device, dtype=w.dtype)
    b = w[:, int(feature_id)]
    d = torch.linalg.solve(a, b)
    return unit(d)


# ------------------------------------------------------------- persona-style
CONTRAST_SETS: Dict[str, Tuple[List[str], List[str]]] = {
    "anger": (
        ["I am furious about this.", "This makes me absolutely enraged.",
         "He shouted angrily at everyone.", "Rage boiled up inside her.",
         "I hate this so much it hurts.", "The crowd screamed in fury."],
        ["I am calm about this.", "This makes me feel perfectly serene.",
         "He spoke gently to everyone.", "Peace settled over her.",
         "I feel neutral about this.", "The crowd waited quietly."],
    ),
    "medicine": (
        ["The patient was admitted to the ward.", "She prescribed antibiotics for the infection.",
         "The surgeon completed the operation.", "Blood pressure and heart rate were monitored.",
         "The diagnosis was confirmed by biopsy.", "Symptoms include fever and nausea."],
        ["The guest was admitted to the hall.", "She recommended a book for the trip.",
         "The carpenter completed the cabinet.", "Prices and volumes were monitored.",
         "The rumour was confirmed by a friend.", "Features include speed and range."],
    ),
    "pirate": (
        ["Arr, hoist the black flag, matey!", "The pirate captain buried the treasure.",
         "Shiver me timbers, there be sharks!", "We sailed the seven seas for plunder.",
         "Yo ho ho and a bottle of rum.", "The crew mutinied on the galleon."],
        ["Please raise the office banner.", "The manager filed the quarterly report.",
         "Excuse me, there are delays again.", "We reviewed the budget for savings.",
         "Coffee and a slice of cake.", "The team agreed on the schedule."],
    ),
    "formality": (
        ["I would be grateful if you could advise on the matter.",
         "Please find enclosed the requested documentation.",
         "We respectfully submit the following considerations.",
         "It is our pleasure to confirm the arrangement.",
         "Kindly acknowledge receipt of this correspondence.",
         "The committee has resolved to proceed accordingly."],
        ["hey can u tell me whats up with that",
         "sending u the stuff u asked for lol",
         "so heres what we think about it",
         "cool, we're on for that then",
         "lmk when u get this",
         "ok the group decided to just go for it"],
    ),
}


@torch.no_grad()
def diff_of_means_vector(
    lm: HookedLM, positives: Sequence[str], negatives: Sequence[str], max_length: int = 32
) -> Tensor:
    """Mean-difference of residual-stream activations (ActAdd / persona-vector style)."""
    def mean_acts(texts: Sequence[str]) -> Tensor:
        enc = lm.encode(texts, max_length=max_length)
        h = lm.hidden_states(enc["input_ids"], enc["attention_mask"]).to(torch.float32)
        mask = enc["attention_mask"].bool().unsqueeze(-1)
        return (h * mask).sum((0, 1)) / mask.sum((0, 1)).clamp_min(1)

    return unit(mean_acts(positives) - mean_acts(negatives))


def build_persona_vectors(lm: HookedLM, names: Optional[Sequence[str]] = None) -> List[SteeringVector]:
    names = list(names or CONTRAST_SETS.keys())
    out = []
    for n in names:
        pos, neg = CONTRAST_SETS[n]
        out.append(SteeringVector(name=f"persona:{n}", v=diff_of_means_vector(lm, pos, neg),
                                  source="diffmean", meta={"concept": n}))
    return out


# --------------------------------------------------- training-time directions
def random_directions(n: int, d: int, device, seed: int = 0) -> Tensor:
    """Isotropic random unit directions -- the *concept-agnostic* training corruption."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(n, d, generator=g).to(device)
    return unit(v)


def neuron_basis_directions(n: int, d: int, device, seed: int = 0) -> Tensor:
    """Axis-aligned directions (a cheap stand-in for 'some interpretable basis')."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(d, generator=g)[:n]
    v = torch.zeros(n, d, device=device)
    v[torch.arange(n), idx.to(device)] = 1.0
    return v
