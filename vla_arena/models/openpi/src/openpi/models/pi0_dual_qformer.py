"""TUD model: pi0 with a Q-Former bridge between prefix and current images.

The generalist call (`sample_actions_and_cache`) runs the full pi0 prefix and
caches its KV cache and the SigLIP features of the prefix image. The specialist
call (`sample_actions_with_qformer`) reuses that cache, encodes only the current
image, and lets learnable Q-Former queries cross-attend to the concatenation of
current and prefix SigLIP features. The resulting tokens are prepended to the
action-expert suffix.
"""

import logging
from typing_extensions import override

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import openpi.models.gemma as _gemma
from openpi.models import model as _model
from openpi.models import pi0 as _pi0
from openpi.models import pi0_dual_qformer_config
from openpi.shared import array_typing as at


logger = logging.getLogger('openpi')


class QFormerLayer(nnx.Module):
    """Self-attention over queries, cross-attention to [current; prefix], FFN."""

    def __init__(self, dim: int, num_heads: int, mlp_dim: int, *, rngs: nnx.Rngs):
        self.self_attn = nnx.MultiHeadAttention(
            num_heads=num_heads, in_features=dim, qkv_features=dim,
            decode=False, rngs=rngs,
        )
        self.norm_self = nnx.LayerNorm(dim, rngs=rngs)

        self.cross_attn = nnx.MultiHeadAttention(
            num_heads=num_heads, in_features=dim, qkv_features=dim,
            decode=False, rngs=rngs,
        )
        self.norm_cross = nnx.LayerNorm(dim, rngs=rngs)

        # Row 0 tags current-image tokens, row 1 tags prefix-image tokens.
        self.type_embed = nnx.Param(
            jax.random.normal(rngs.params(), (2, dim)) * 0.02
        )

        self.norm_ffn = nnx.LayerNorm(dim, rngs=rngs)
        self.ffn_dense1 = nnx.Linear(dim, mlp_dim, rngs=rngs)
        self.ffn_dense2 = nnx.Linear(mlp_dim, dim, rngs=rngs)

    def __call__(self, queries, img_features, ctx_features):
        q = self.norm_self(queries)
        queries = queries + self.self_attn(q, q)

        img_with_type = img_features + self.type_embed.value[0]
        ctx_with_type = ctx_features + self.type_embed.value[1]
        combined = jnp.concatenate([img_with_type, ctx_with_type], axis=1)

        q = self.norm_cross(queries)
        queries = queries + self.cross_attn(q, combined)

        q = self.norm_ffn(queries)
        q = nnx.gelu(self.ffn_dense1(q))
        q = self.ffn_dense2(q)
        return queries + q


class QFormerBridge(nnx.Module):
    """Learnable queries that summarize current vs. prefix SigLIP features."""

    def __init__(
        self,
        siglip_dim: int,
        qformer_dim: int,
        num_queries: int,
        num_heads: int,
        num_layers: int,
        mlp_dim: int,
        *,
        rngs: nnx.Rngs,
    ):
        self.num_queries = num_queries
        self.queries = nnx.Param(
            jax.random.normal(rngs.params(), (1, num_queries, qformer_dim)) * 0.02
        )
        self.input_proj = nnx.Linear(siglip_dim, qformer_dim, rngs=rngs)
        self.context_proj = nnx.Linear(siglip_dim, qformer_dim, rngs=rngs)

        self.num_layers = num_layers
        for i in range(num_layers):
            setattr(self, f'layer_{i}',
                    QFormerLayer(qformer_dim, num_heads, mlp_dim, rngs=rngs))

        self.output_proj = nnx.Linear(qformer_dim, qformer_dim, rngs=rngs)

    def __call__(
        self,
        current_siglip: at.Float[at.Array, 'b s_img d_sig'],
        prefix_siglip: at.Float[at.Array, 'b s_ctx d_sig'],
    ) -> at.Float[at.Array, 'b n_q d_qf']:
        batch_size = current_siglip.shape[0]
        img_feat = self.input_proj(current_siglip)
        ctx_feat = self.context_proj(prefix_siglip)

        queries = jnp.broadcast_to(
            self.queries.value, (batch_size, self.num_queries, img_feat.shape[-1])
        )
        for i in range(self.num_layers):
            queries = getattr(self, f'layer_{i}')(queries, img_feat, ctx_feat)

        return self.output_proj(queries)


class Pi0DualQFormer(_pi0.Pi0):
    def __init__(
        self, config: pi0_dual_qformer_config.Pi0DualQFormerConfig, rngs: nnx.Rngs
    ):
        super().__init__(config, rngs)

        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)

        self.qformer = QFormerBridge(
            siglip_dim=paligemma_config.width,
            qformer_dim=action_expert_config.width,
            num_queries=config.qformer_num_queries,
            num_heads=config.qformer_num_heads,
            num_layers=config.qformer_num_layers,
            mlp_dim=config.qformer_mlp_dim,
            rngs=rngs,
        )

    def compute_siglip_features(
        self, image: at.Float[at.Array, 'b h w 3']
    ) -> at.Float[at.Array, 'b s d']:
        """SigLIP image tokens only (no PaliGemma LLM)."""
        image_tokens, _ = self.PaliGemma.img(image, train=False)
        return image_tokens

    @at.typecheck
    def embed_suffix_with_qformer(
        self,
        obs: _model.Observation,
        noisy_actions: _model.Actions,
        timestep: at.Float[at.Array, ' b'],
        qf_tokens: at.Float[at.Array, 'b n_q expert_d'] | None = None,
    ) -> tuple[
        at.Float[at.Array, 'b s emb'],
        at.Bool[at.Array, 'b s'],
        at.Bool[at.Array, ' s'],
        at.Float[at.Array, 'b emb'] | None,
    ]:
        """Suffix tokens laid out as [Q-Former tokens][state][actions]."""
        tokens, input_mask, ar_mask, adarms_cond = super().embed_suffix(
            obs, noisy_actions, timestep
        )
        if qf_tokens is not None:
            batch_size = tokens.shape[0]
            n_q = qf_tokens.shape[1]
            tokens = jnp.concatenate(
                [qf_tokens.astype(tokens.dtype), tokens], axis=1
            )
            input_mask = jnp.concatenate(
                [jnp.ones((batch_size, n_q), dtype=jnp.bool_), input_mask],
                axis=1,
            )
            ar_mask = jnp.concatenate([jnp.array([True] * n_q), ar_mask])

        return tokens, input_mask, ar_mask, adarms_cond

    @override
    def compute_loss(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
        *,
        train: bool = False,
    ) -> at.Float[at.Array, '*b ah']:
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)

        # The *_delta images must be read before preprocess_observation, which
        # keeps only the standard camera keys.
        primary_key = next(iter(observation.images))
        delta_key = primary_key + '_delta'
        if delta_key in observation.images:
            prefix_siglip = self.compute_siglip_features(
                observation.images[primary_key]
            )
            current_siglip = self.compute_siglip_features(
                observation.images[delta_key]
            )
            qf_tokens = self.qformer(current_siglip, prefix_siglip)
        else:
            qf_tokens = None

        observation = _model.preprocess_observation(
            preprocess_rng, observation, train=train
        )

        if qf_tokens is None:
            primary_key = next(iter(observation.images))
            prefix_siglip = self.compute_siglip_features(
                observation.images[primary_key]
            )
            qf_tokens = self.qformer(prefix_siglip, prefix_siglip)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = (
            self.embed_suffix_with_qformer(observation, x_t, time, qf_tokens)
        )
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = _pi0.make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens],
            mask=attn_mask,
            positions=positions,
            adarms_cond=[None, adarms_cond],
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon:])

        return jnp.mean(jnp.square(v_t - u_t), axis=-1)

    def _prefix_kv_cache(self, observation: _model.Observation):
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = _pi0.make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm(
            [prefix_tokens, None], mask=prefix_attn_mask, positions=positions
        )
        return kv_cache, prefix_mask

    def _denoise(
        self, observation, noise, qf_tokens, kv_cache, prefix_mask, num_steps
    ):
        """Euler integration of the flow from t=1 (noise) to t=0 (actions)."""
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = (
                self.embed_suffix_with_qformer(
                    observation, x_t, jnp.broadcast_to(time, batch_size),
                    qf_tokens,
                )
            )
            suffix_attn_mask = _pi0.make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask_for_suffix = einops.repeat(
                prefix_mask, 'b p -> b s p', s=suffix_tokens.shape[1]
            )
            full_attn_mask = jnp.concatenate(
                [prefix_attn_mask_for_suffix, suffix_attn_mask], axis=-1
            )
            positions = (
                jnp.sum(prefix_mask, axis=-1)[:, None]
                + jnp.cumsum(suffix_mask, axis=-1)
                - 1
            )
            (_, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon:])
            return x_t + dt * v_t, time + dt

        def cond(carry):
            _, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ''] = 10,
        noise: at.Float[at.Array, 'b ah ad'] | None = None,
    ) -> _model.Actions:
        """Single-call inference; the Q-Former sees the prefix image twice."""
        observation = _model.preprocess_observation(
            None, observation, train=False
        )
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(
                rng, (batch_size, self.action_horizon, self.action_dim)
            )
        primary_key = next(iter(observation.images))
        prefix_siglip = self.compute_siglip_features(
            observation.images[primary_key]
        )
        qf_tokens = self.qformer(prefix_siglip, prefix_siglip)
        kv_cache, prefix_mask = self._prefix_kv_cache(observation)
        return self._denoise(
            observation, noise, qf_tokens, kv_cache, prefix_mask, num_steps
        )

    def sample_actions_and_cache(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ''] = 10,
    ):
        """Generalist call: like sample_actions, plus the state the specialist reuses.

        Returns (actions, prefix_siglip, kv_cache, prefix_mask, observation_pp).
        """
        observation = _model.preprocess_observation(None, observation, train=False)
        batch_size = observation.state.shape[0]
        noise = jax.random.normal(
            rng, (batch_size, self.action_horizon, self.action_dim)
        )
        primary_key = next(iter(observation.images))
        prefix_siglip = self.compute_siglip_features(
            observation.images[primary_key]
        )
        qf_tokens = self.qformer(prefix_siglip, prefix_siglip)
        kv_cache, prefix_mask = self._prefix_kv_cache(observation)
        actions = self._denoise(
            observation, noise, qf_tokens, kv_cache, prefix_mask, num_steps
        )
        return actions, prefix_siglip, kv_cache, prefix_mask, observation

    def sample_actions_with_qformer(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        cached_prefix_siglip: at.Float[at.Array, 'b s d'],
        current_image: at.Float[at.Array, 'b h w 3'],
        kv_cache,
        prefix_mask: at.Bool[at.Array, 'b s'],
        *,
        num_steps: int = 10,
    ) -> _model.Actions:
        """Specialist call: reuse the cached prefix, encode only the current image."""
        observation = _model.preprocess_observation(None, observation, train=False)
        batch_size = observation.state.shape[0]
        noise = jax.random.normal(
            rng, (batch_size, self.action_horizon, self.action_dim)
        )
        current_siglip = self.compute_siglip_features(current_image)
        qf_tokens = self.qformer(current_siglip, cached_prefix_siglip)
        return self._denoise(
            observation, noise, qf_tokens, kv_cache, prefix_mask, num_steps
        )
