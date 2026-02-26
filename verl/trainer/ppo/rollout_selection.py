# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Rollout selection algorithms for over-sampling GRPO.

This module provides selection strategies to reduce an over-sampled rollout batch
back to the desired size. During GRPO training with rollout_multiplier > 1, each
prompt generates ``n * rollout_multiplier`` responses, and a selection strategy
picks the best ``n`` responses **per prompt group** for actor updates.

Architecture
------------
Each selection strategy is a function with the unified signature::

    fn(ctx: SelectionContext, group_indices: list[int], n_keep: int) -> list[int]

Where:

- ``ctx`` is a :class:`SelectionContext` providing lazy access to per-sample
  features (reward scores, log-probs, response tokens, etc.).  Each property
  is computed on first access and cached, so strategies only pay for features
  they actually use.
- ``group_indices`` is the list of **global** batch indices belonging to ONE
  prompt group (same uid).  The strategy must select from *this list only*.
- ``n_keep`` is how many responses to keep from this group.
- The return value is a list of exactly ``n_keep`` selected batch indices
  (a subset of ``group_indices``).

The per-group call convention guarantees that selection is always done
**within** each prompt's response group, never across prompts.

Extending
---------
Register a new strategy::

    from verl.trainer.ppo.rollout_selection import register_selection_strategy, SelectionContext

    @register_selection_strategy("my_strategy")
    def my_select(ctx: SelectionContext, group_indices: list[int], n_keep: int) -> list[int]:
        # Freely access any feature from ctx, e.g.:
        #   ctx.reward_scores[group_indices]       — scalar reward per sample
        #   ctx.response_tokens[group_indices]     — token IDs  (n, resp_len)
        #   ctx.rollout_log_probs[group_indices]   — per-token log-probs
        #   ctx.response_mask[group_indices]        — valid-token mask
        #   ctx.response_lengths[group_indices]     — number of valid tokens
        #   ctx.mean_log_prob[group_indices]        — mean log-prob (neg PPL)
        #   ctx.perplexity[group_indices]           — PPL per sample
        #   ctx.extra["tokenizer"]                  — tokenizer (if passed)
        ...
        return selected_indices  # len == n_keep, subset of group_indices

    # Then in config:
    #   algorithm.rollout_selection.strategy=my_strategy

You can also pass extra objects from the training loop through ``**extra``
of :func:`select_rollouts`, and they will be available as ``ctx.extra[key]``.

Efficiency
----------
The training loop can pass **pre-computed** tensors via the ``precomputed``
argument of :func:`select_rollouts`.  These are injected into the
:class:`SelectionContext` cache, so that ``@property`` accessors return
them directly without redundant tensor reductions.  For example, scalar
reward scores are pre-computed from the already-extracted ``reward_tensor``
in ``ray_trainer.py`` and passed as ``precomputed={"reward_scores": ...}``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import torch

from verl import DataProto

__all__ = [
    "SelectionContext",
    "select_rollouts",
    "register_selection_strategy",
    "get_selection_strategy",
]

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

SELECTION_STRATEGY_REGISTRY: dict[str, Callable] = {}


def register_selection_strategy(name: str):
    """Decorator to register a selection strategy function.

    The registered function must have the signature::

        fn(ctx: SelectionContext, group_indices: list[int], n_keep: int) -> list[int]

    Args:
        name: Strategy name used in config ``algorithm.rollout_selection.strategy``.
    """

    def decorator(fn: Callable) -> Callable:
        SELECTION_STRATEGY_REGISTRY[name] = fn
        return fn

    return decorator


def get_selection_strategy(name: str) -> Callable:
    """Look up a registered selection strategy by name."""
    if name not in SELECTION_STRATEGY_REGISTRY:
        raise KeyError(
            f"Selection strategy '{name}' not found. "
            f"Available: {list(SELECTION_STRATEGY_REGISTRY.keys())}"
        )
    return SELECTION_STRATEGY_REGISTRY[name]


# ---------------------------------------------------------------------------
# SelectionContext — lazy feature provider
# ---------------------------------------------------------------------------


@dataclass
class SelectionContext:
    """Lazy context that provides per-sample features for selection strategies.

    Features are computed on first access and cached for reuse.  This avoids
    paying for expensive computations (e.g. mean-log-prob, perplexity) unless
    the strategy actually uses them.

    The training loop can pass **pre-computed** tensors (e.g. scalar reward
    scores that have already been reduced from ``rm_scores``) via the
    ``precomputed`` dict.  These values are injected into the internal cache
    at construction time so that the corresponding ``@property`` accessors
    return them directly without any redundant computation.

    At the selection point in the training loop the batch contains (at minimum):

    Tensor fields (``batch.batch``):
        ==================== ======================== ============================
        Key                  Shape                    Description
        ==================== ======================== ============================
        ``prompts``          ``(bs, prompt_len)``     prompt token IDs
        ``responses``        ``(bs, resp_len)``       response token IDs
        ``input_ids``        ``(bs, total_len)``      concatenated prompt+response
        ``attention_mask``   ``(bs, total_len)``      full attention mask
        ``response_mask``    ``(bs, resp_len)``       valid-token mask for response
        ``position_ids``     ``(bs, total_len)``      position IDs
        ``rm_scores``        ``(bs, resp_len)``       per-token reward scores
        ``rollout_log_probs````(bs, resp_len)``       per-token log-probs (optional)
        ==================== ======================== ============================

    Non-tensor fields (``batch.non_tensor_batch``):
        ====================== =========== ============================
        Key                    Shape       Description
        ====================== =========== ============================
        ``uid``                ``(bs,)``   group identifier per sample
        ``data_source``        ``(bs,)``   data source tag
        ``reward_model``       ``(bs,)``   reward metadata dict
        ``multi_modal_inputs`` ``(bs,)``   multi-modal payload
        ====================== =========== ============================

    Supported pre-computed cache keys (matching ``@property`` names):
        ``reward_scores``    — scalar reward per sample ``(bs,)``
        ``response_lengths`` — number of valid response tokens ``(bs,)``
        ``mean_log_prob``    — mean log-prob over valid tokens ``(bs,)``
        ``sequence_log_prob``— sum of log-probs over valid tokens ``(bs,)``
        ``perplexity``       — per-sample PPL ``(bs,)``

    Attributes:
        batch: The full DataProto batch (read-only, shared across all groups).
        extra: Arbitrary caller-supplied context (e.g. ``tokenizer``).
        precomputed: Dict of previously computed values to inject into cache,
            keyed by the same names as the ``@property`` accessors above.
    """

    batch: DataProto
    extra: dict[str, Any] = field(default_factory=dict)
    precomputed: dict[str, Any] = field(default_factory=dict)

    # ---- internal cache (populated lazily) --------------------------------
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        """Seed the lazy cache with any pre-computed values from the caller.

        This avoids redundant computation of values that the training loop
        has already produced (e.g. scalar reward scores from ``rm_scores``).
        """
        if self.precomputed:
            self._cache.update(self.precomputed)

    # ======================================================================
    # Core tensor accessors (zero-cost views into the batch)
    # ======================================================================

    @property
    def reward_scores(self) -> torch.Tensor:
        """Scalar reward per sample, shape ``(bs,)``.

        Computed as ``rm_scores.sum(dim=-1)``; cached after first call.
        """
        if "reward_scores" not in self._cache:
            self._cache["reward_scores"] = self.batch.batch["rm_scores"].sum(dim=-1)
        return self._cache["reward_scores"]

    @property
    def response_tokens(self) -> torch.Tensor:
        """Response token IDs, shape ``(bs, response_length)``."""
        return self.batch.batch["responses"]

    @property
    def prompt_tokens(self) -> torch.Tensor:
        """Prompt token IDs, shape ``(bs, prompt_length)``."""
        return self.batch.batch["prompts"]

    @property
    def response_mask(self) -> torch.Tensor:
        """Response valid-token mask, shape ``(bs, response_length)``."""
        return self.batch.batch["response_mask"]

    @property
    def response_lengths(self) -> torch.Tensor:
        """Number of valid response tokens per sample, shape ``(bs,)`` int.

        Cached after first call.
        """
        if "response_lengths" not in self._cache:
            self._cache["response_lengths"] = self.response_mask.sum(dim=-1).long()
        return self._cache["response_lengths"]

    @property
    def rollout_log_probs(self) -> Optional[torch.Tensor]:
        """Per-token rollout log-probs, shape ``(bs, response_length)``.

        Returns ``None`` if not produced by the rollout engine.
        """
        return self.batch.batch.get("rollout_log_probs", None)

    # ======================================================================
    # Derived features (computed & cached on first access)
    # ======================================================================

    @property
    def mean_log_prob(self) -> Optional[torch.Tensor]:
        """Mean log-probability over valid response tokens, shape ``(bs,)``.

        ``mean_lp = Σ_t log p(y_t) / L`` where ``L`` is the response length.
        Higher value ⇒ lower perplexity ⇒ more fluent / confident.
        Returns ``None`` if ``rollout_log_probs`` is unavailable.
        """
        if "mean_log_prob" not in self._cache:
            lp = self.rollout_log_probs
            if lp is None:
                self._cache["mean_log_prob"] = None
            else:
                mask = self.response_mask
                lengths = self.response_lengths.float().clamp(min=1.0)
                self._cache["mean_log_prob"] = (lp * mask).sum(dim=-1) / lengths
        return self._cache["mean_log_prob"]

    @property
    def sequence_log_prob(self) -> Optional[torch.Tensor]:
        """Sum of log-probs over valid response tokens, shape ``(bs,)``.

        Returns ``None`` if ``rollout_log_probs`` is unavailable.
        """
        if "sequence_log_prob" not in self._cache:
            lp = self.rollout_log_probs
            if lp is None:
                self._cache["sequence_log_prob"] = None
            else:
                self._cache["sequence_log_prob"] = (lp * self.response_mask).sum(dim=-1)
        return self._cache["sequence_log_prob"]

    @property
    def perplexity(self) -> Optional[torch.Tensor]:
        """Per-sample perplexity, shape ``(bs,)``.

        ``PPL = exp(-mean_log_prob)``.  Lower ⇒ more confident.
        Returns ``None`` if ``rollout_log_probs`` is unavailable.
        """
        if "perplexity" not in self._cache:
            mlp = self.mean_log_prob
            if mlp is None:
                self._cache["perplexity"] = None
            else:
                self._cache["perplexity"] = torch.exp(-mlp)
        return self._cache["perplexity"]

    # ======================================================================
    # Non-tensor accessors
    # ======================================================================

    @property
    def uids(self) -> np.ndarray:
        """Group UIDs, shape ``(bs,)``."""
        return self.batch.non_tensor_batch["uid"]


# ---------------------------------------------------------------------------
# Group-index builder
# ---------------------------------------------------------------------------


def _build_group_indices(uids: np.ndarray) -> dict[str, list[int]]:
    """Map uid → sorted list of batch indices."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, uid in enumerate(uids):
        groups[uid].append(i)
    return groups


# ---------------------------------------------------------------------------
# Built-in strategies
# ---------------------------------------------------------------------------


@register_selection_strategy("max_reward")
def select_max_reward(
    ctx: SelectionContext,
    group_indices: list[int],
    n_keep: int,
) -> list[int]:
    """Keep the ``n_keep`` responses with **highest** reward in this group."""
    scores = ctx.reward_scores[group_indices]
    _, topk = torch.topk(scores, n_keep, largest=True, sorted=False)
    return [group_indices[i] for i in topk.tolist()]


@register_selection_strategy("min_reward")
def select_min_reward(
    ctx: SelectionContext,
    group_indices: list[int],
    n_keep: int,
) -> list[int]:
    """Keep the ``n_keep`` responses with **lowest** reward in this group."""
    scores = ctx.reward_scores[group_indices]
    _, topk = torch.topk(scores, n_keep, largest=False, sorted=False)
    return [group_indices[i] for i in topk.tolist()]


@register_selection_strategy("random")
def select_random(
    ctx: SelectionContext,
    group_indices: list[int],
    n_keep: int,
) -> list[int]:
    """Randomly select ``n_keep`` responses (baseline / ablation)."""
    return np.random.choice(group_indices, size=n_keep, replace=False).tolist()


@register_selection_strategy("diverse_reward")
def select_diverse_reward(
    ctx: SelectionContext,
    group_indices: list[int],
    n_keep: int,
) -> list[int]:
    """Evenly-spaced selection by reward rank → maximises reward diversity."""
    scores = ctx.reward_scores[group_indices]
    sorted_local = torch.argsort(scores).tolist()
    n_total = len(group_indices)
    picks = np.linspace(0, n_total - 1, n_keep, dtype=int)
    return [group_indices[sorted_local[p]] for p in picks]


@register_selection_strategy("low_ppl")
def select_low_ppl(
    ctx: SelectionContext,
    group_indices: list[int],
    n_keep: int,
) -> list[int]:
    """Keep the ``n_keep`` responses with **lowest** perplexity.

    Selects the most fluent / confident generations.
    Requires ``rollout_log_probs`` in the batch.
    """
    mlp = ctx.mean_log_prob
    assert mlp is not None, "low_ppl strategy requires rollout_log_probs in batch"
    scores = mlp[group_indices]
    # highest mean_log_prob ⇒ lowest perplexity
    _, topk = torch.topk(scores, n_keep, largest=True, sorted=False)
    return [group_indices[i] for i in topk.tolist()]


@register_selection_strategy("high_ppl")
def select_high_ppl(
    ctx: SelectionContext,
    group_indices: list[int],
    n_keep: int,
) -> list[int]:
    """Keep the ``n_keep`` responses with **highest** perplexity.

    Selects the most exploratory / surprising generations.
    Requires ``rollout_log_probs`` in the batch.
    """
    mlp = ctx.mean_log_prob
    assert mlp is not None, "high_ppl strategy requires rollout_log_probs in batch"
    scores = mlp[group_indices]
    _, topk = torch.topk(scores, n_keep, largest=False, sorted=False)
    return [group_indices[i] for i in topk.tolist()]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def select_rollouts(
    batch: DataProto,
    n_keep_per_prompt: int,
    strategy: str = "max_reward",
    precomputed: Optional[dict[str, Any]] = None,
    **extra,
) -> DataProto:
    """Select a subset of rollout responses from an over-sampled batch.

    For **each** prompt group (identified by shared ``uid``), the specified
    strategy independently selects ``n_keep_per_prompt`` responses out of
    the available ``n_keep_per_prompt * multiplier`` ones.

    Selection is always **per-group** — groups do not compete with each other.

    Args:
        batch: Full DataProto after rollout + reward.  Must have ``uid`` in
            ``non_tensor_batch`` and ``rm_scores`` in ``batch``.
        n_keep_per_prompt: Responses to keep **per prompt group**.
        strategy: Name of a registered selection strategy.
        precomputed: Optional dict of pre-computed values to inject into the
            :class:`SelectionContext` cache, keyed by property names (e.g.
            ``"reward_scores"``).  Values passed here will be used directly
            instead of being re-derived from the batch, avoiding redundant
            tensor reductions.  Typical usage from the training loop::

                precomputed = {"reward_scores": reward_tensor.sum(dim=-1)}

        **extra: Forwarded to :attr:`SelectionContext.extra`
            (e.g. ``tokenizer=tok`` for text-based strategies).

    Returns:
        A new DataProto containing only the selected responses, with groups
        in the same relative order as the input.
    """
    assert "uid" in batch.non_tensor_batch, "batch must have 'uid' in non_tensor_batch"
    assert "rm_scores" in batch.batch, "batch must have 'rm_scores' for selection"

    ctx = SelectionContext(batch=batch, extra=extra, precomputed=precomputed or {})
    select_fn = get_selection_strategy(strategy)
    group_map = _build_group_indices(ctx.uids)

    selected: list[int] = []
    for uid, indices in group_map.items():
        if len(indices) <= n_keep_per_prompt:
            # Group has fewer or equal responses than required — keep all
            selected.extend(indices)
        else:
            chosen = select_fn(ctx, indices, n_keep_per_prompt)
            assert len(chosen) == n_keep_per_prompt, (
                f"Strategy '{strategy}' returned {len(chosen)} indices for group "
                f"'{uid}' (expected {n_keep_per_prompt})"
            )
            selected.extend(chosen)

    selected.sort()  # deterministic order
    return batch[selected]
