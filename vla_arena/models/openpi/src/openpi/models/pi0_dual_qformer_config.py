"""Config for the TUD model (pi0 + Q-Former)."""

import dataclasses
from typing import TYPE_CHECKING
from typing_extensions import override

import flax.nnx as nnx
from openpi.models import pi0_config
from openpi.shared import array_typing as at


if TYPE_CHECKING:
    from openpi.models.pi0_dual_qformer import Pi0DualQFormer


@dataclasses.dataclass(frozen=True)
class Pi0DualQFormerConfig(pi0_config.Pi0Config):
    qformer_num_queries: int = 8
    # Matches the action-expert width so Q-Former tokens can join the suffix.
    qformer_dim: int = 1024
    qformer_num_heads: int = 8
    qformer_num_layers: int = 2
    qformer_mlp_dim: int = 2048

    @override
    def create(self, rng: at.KeyArrayLike) -> 'Pi0DualQFormer':
        from openpi.models.pi0_dual_qformer import Pi0DualQFormer

        return Pi0DualQFormer(self, rngs=nnx.Rngs(rng))
