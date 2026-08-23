"""A thin hook layer over a HuggingFace decoder LM.

We deliberately do *not* depend on TransformerLens for the main pipeline: the
whole method only needs one intervention point (the residual stream after a
single block), and a plain forward hook on ``model.transformer.h[layer]`` is
both faster and less fragile than a full re-implementation of the model.

Layer convention used everywhere in this repo
---------------------------------------------
``layer = L`` means: intervene on the *output* of HF block ``L`` (0-indexed),
i.e. on the residual stream ``resid_post(L) == resid_pre(L+1)``.  For GPT-2
small (12 blocks) the default is ``L = 6``, the "after the middle layer"
setting requested by the task.  The matching SAE in the ``gpt2-small-res-jb``
release is therefore ``blocks.7.hook_resid_pre`` -- see ``sae_id_for_layer``.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .utils import get_device, get_dtype


@dataclass
class HookContext:
    """Information about the chunk of tokens currently flowing through the hook."""

    pos_offset: int  # absolute index of the first token in this forward chunk
    prompt_len: int  # length of the prompt (used by the "gen"/"prompt" policies)


InterventionFn = Callable[[Tensor, HookContext], Optional[Tensor]]


def sae_id_for_layer(layer: int, release: str = "gpt2-small-res-jb") -> str:
    """Map our layer convention to the SAE hook name of a given release."""
    if release == "gpt2-small-res-jb":
        # resid_post(L) == resid_pre(L+1)
        return f"blocks.{layer + 1}.hook_resid_pre"
    if release in ("gpt2-small-resid-post-v5-32k", "gpt2-small-resid-post-v5-128k"):
        return f"blocks.{layer}.hook_resid_post"
    raise ValueError(f"unknown SAE release {release!r}; pass sae_id explicitly")


def position_mask(seq_len: int, ctx: HookContext, mode: str, device) -> Tensor:
    """Boolean mask over the *current chunk* saying where to intervene."""
    pos = torch.arange(ctx.pos_offset, ctx.pos_offset + seq_len, device=device)
    if mode == "all":
        return torch.ones_like(pos, dtype=torch.bool)
    if mode == "gen":  # only newly generated tokens
        return pos >= ctx.prompt_len
    if mode == "prompt":
        return pos < ctx.prompt_len
    if mode == "last_prompt":  # CAA-style single-position intervention
        return pos == max(ctx.prompt_len - 1, 0)
    raise ValueError(f"unknown position mode {mode!r}")


class HookedLM:
    """A frozen LM plus one steerable residual-stream site."""

    def __init__(
        self,
        model_name: str = "gpt2",
        layer: int = 6,
        device: str | torch.device | None = None,
        dtype: str = "auto",
        tokenizer_name: str | None = None,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = get_device(device) if not isinstance(device, torch.device) else device
        self.dtype = get_dtype(dtype, self.device)
        self.model_name = model_name
        self.layer = layer

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name or model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=self.dtype)
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)

        self._pos = 0
        self._prompt_len = 0
        self._handle = None

    # ------------------------------------------------------------------ misc
    @property
    def d_model(self) -> int:
        return int(self.model.config.hidden_size)

    @property
    def n_layers(self) -> int:
        return int(self.model.config.num_hidden_layers)

    @property
    def blocks(self):
        tr = getattr(self.model, "transformer", None) or getattr(self.model, "model", None)
        for attr in ("h", "layers", "blocks"):
            if hasattr(tr, attr):
                return getattr(tr, attr)
        raise AttributeError("could not locate the transformer block list")

    @property
    def target_block(self):
        return self.blocks[self.layer]

    # ------------------------------------------------------------- hooking
    @contextmanager
    def intervention(self, fn: Optional[InterventionFn], prompt_len: int = 0):
        """Install ``fn`` on the residual stream at ``self.layer``.

        ``fn(hidden[B, T, D], ctx) -> Tensor | None``.  Returning ``None`` means
        "leave unchanged" (useful for pure read-out hooks).
        """
        if fn is None:
            yield self
            return

        self._pos = 0
        self._prompt_len = prompt_len

        def _hook(module, args, output):  # noqa: ANN001
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            ctx = HookContext(pos_offset=self._pos, prompt_len=self._prompt_len)
            new_h = fn(h, ctx)
            self._pos += h.shape[1]
            if new_h is None:
                return output
            new_h = new_h.to(h.dtype)
            return (new_h,) + tuple(output[1:]) if is_tuple else new_h

        handle = self.target_block.register_forward_hook(_hook)
        try:
            yield self
        finally:
            handle.remove()
            self._pos = 0

    def reset_stream(self, prompt_len: int = 0) -> None:
        self._pos = 0
        self._prompt_len = prompt_len

    # ------------------------------------------------------------ tokenising
    def encode(self, texts: Sequence[str], max_length: int = 128, padding: bool = True):
        enc = self.tokenizer(
            list(texts),
            return_tensors="pt",
            padding=padding,
            truncation=True,
            max_length=max_length,
        )
        return {k: v.to(self.device) for k, v in enc.items()}

    # -------------------------------------------------------------- forward
    @staticmethod
    def _position_ids(attention_mask: Optional[Tensor]) -> Optional[Tensor]:
        """Left padding shifts absolute positions, so derive them from the mask.

        (``generate`` does this internally; a plain forward call does not.)
        """
        if attention_mask is None:
            return None
        return (attention_mask.long().cumsum(-1) - 1).clamp_min(0)

    @torch.no_grad()
    def hidden_states(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        layer: Optional[int] = None,
    ) -> Tensor:
        """Residual stream at ``layer`` (default: the steering site)."""
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=self._position_ids(attention_mask),
            output_hidden_states=True,
        )
        # hidden_states[0] is the embedding output, so resid_post(L) == hidden_states[L+1]
        idx = (self.layer if layer is None else layer) + 1
        return out.hidden_states[idx]

    def logits(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        fn: Optional[InterventionFn] = None,
        prompt_len: int = 0,
    ) -> Tensor:
        with self.intervention(fn, prompt_len=prompt_len):
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=self._position_ids(attention_mask),
            )
        return out.logits

    # ------------------------------------------------------------- generate
    @torch.no_grad()
    def generate(
        self,
        prompts: Sequence[str],
        fn: Optional[InterventionFn] = None,
        max_new_tokens: int = 48,
        do_sample: bool = True,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 0,
        batch_size: int = 16,
        seed: Optional[int] = None,
    ) -> List[str]:
        """Generate continuations, optionally under an intervention.

        Continuations only (the prompt is stripped from the returned strings).
        """
        outs: List[str] = []
        for i in range(0, len(prompts), batch_size):
            chunk = list(prompts[i : i + batch_size])
            enc = self.encode(chunk, max_length=64)
            prompt_len = enc["input_ids"].shape[1]
            if seed is not None:
                torch.manual_seed(seed + i)
            with self.intervention(fn, prompt_len=prompt_len):
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=max_new_tokens,  # keep length constant across methods
                    do_sample=do_sample,
                    temperature=temperature,
                    top_p=top_p if top_p and top_p < 1.0 else None,
                    top_k=top_k if top_k else 0,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            new_tokens = gen[:, prompt_len:]
            outs.extend(self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
        return outs

    # ------------------------------------------------------- logit-lens tools
    @torch.no_grad()
    def promoted_tokens(self, v: Tensor, k: int = 32) -> List[int]:
        """Token ids most promoted by writing ``v`` into the residual stream.

        Standard logit lens on a direction: centre it (LayerNorm subtracts the
        mean), rescale by ``ln_f.weight`` and read through the unembedding.
        This gives a *concept probe that never touches the SAE*, which is what
        makes our secondary concept score non-circular.
        """
        v = v.to(self.device, dtype=torch.float32).flatten()
        v = v - v.mean()
        ln_f = self.model.transformer.ln_f if hasattr(self.model, "transformer") else None
        if ln_f is not None and getattr(ln_f, "weight", None) is not None:
            v = v * ln_f.weight.to(torch.float32)
        w_u = self.model.lm_head.weight.to(torch.float32)  # [V, D]
        scores = w_u @ v
        return torch.topk(scores, k=k).indices.tolist()

    @torch.no_grad()
    def nll(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        fn: Optional[InterventionFn] = None,
        prompt_len: int = 0,
        reduce: str = "mean",
    ) -> Tensor:
        """Token-level negative log-likelihood of ``input_ids`` (teacher forcing)."""
        logits = self.logits(input_ids, attention_mask, fn=fn, prompt_len=prompt_len)
        lp = F.log_softmax(logits[:, :-1].to(torch.float32), dim=-1)
        tgt = input_ids[:, 1:]
        nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # [B, T-1]
        if attention_mask is not None:
            mask = attention_mask[:, 1:].to(nll.dtype)
        else:
            mask = torch.ones_like(nll)
        if reduce == "none":
            return nll * mask
        return (nll * mask).sum() / mask.sum().clamp_min(1.0)


def batched(seq: Sequence, size: int) -> Iterable[Sequence]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]
