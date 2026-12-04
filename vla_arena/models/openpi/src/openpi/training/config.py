# Copyright 2025 The VLA-Arena Authors.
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

"""Training configs for TUD (pi0 + Q-Former). See _CONFIGS."""

import abc
import dataclasses
import difflib
import logging
import os
import pathlib
from collections.abc import Sequence
from typing import Any, Literal, Protocol, TypeAlias
from typing_extensions import override

import etils.epath as epath
import flax.nnx as nnx
import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.pi0_dual_qformer_config as pi0_dual_qformer_config
import openpi.models.tokenizer as _tokenizer
import openpi.policies.libero_policy as libero_policy
import openpi.shared.download as _download
import openpi.shared.normalize as _normalize
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.training.weight_loaders_dual as weight_loaders_dual
import openpi.transforms as _transforms
import tyro


ModelType: TypeAlias = _model.ModelType
Filter: TypeAlias = nnx.filterlib.Filter

PI0_BASE_PARAMS = os.environ.get(
    'TUD_PI0_BASE_PARAMS', 'gs://openpi-assets/checkpoints/pi0_base/params'
)


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Location of data assets (e.g. norm stats).

    assets_dir defaults to the config's assets_dirs; asset_id defaults to the repo id.
    """

    assets_dir: str | None = None
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    repo_id: str | None = None
    asset_id: str | None = None
    norm_stats: dict[str, _transforms.NormStats] | None = None

    repack_transforms: _transforms.Group = dataclasses.field(
        default_factory=_transforms.Group
    )
    data_transforms: _transforms.Group = dataclasses.field(
        default_factory=_transforms.Group
    )
    model_transforms: _transforms.Group = dataclasses.field(
        default_factory=_transforms.Group
    )
    use_quantile_norm: bool = False

    action_sequence_keys: Sequence[str] = ('actions',)

    prompt_from_task: bool = False

    # Observation keys that also provide the delta image for the Q-Former bridge.
    observation_delta_keys: Sequence[str] | None = None
    delta_chunk_size: int = 8


class GroupFactory(Protocol):
    def __call__(
        self, model_config: _model.BaseModelConfig
    ) -> _transforms.Group:
        """Create a group."""


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    default_prompt: str | None = None

    def __call__(
        self, model_config: _model.BaseModelConfig
    ) -> _transforms.Group:
        if model_config.model_type != _model.ModelType.PI0:
            raise ValueError(
                f'Unsupported model type: {model_config.model_type}'
            )
        return _transforms.Group(
            inputs=[
                _transforms.InjectDefaultPrompt(self.default_prompt),
                _transforms.ResizeImages(224, 224),
                _transforms.TokenizePrompt(
                    _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                ),
                _transforms.PadStatesAndActions(model_config.action_dim),
            ],
        )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    repo_id: str = tyro.MISSING
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(
        self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig
    ) -> DataConfig:
        """Create a data config."""

    def create_base_config(
        self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig
    ) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(
                epath.Path(self.assets.assets_dir or assets_dirs), asset_id
            ),
            use_quantile_norm=model_config.model_type != ModelType.PI0,
        )

    def _load_norm_stats(
        self, assets_dir: epath.Path, asset_id: str | None
    ) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(
                _download.maybe_download(data_assets_dir)
            )
            logging.info(f'Loaded norm stats from {data_assets_dir}')
            return norm_stats
        except FileNotFoundError:
            logging.info(
                f'Norm stats not found in {data_assets_dir}, skipping.'
            )
        return None


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = 'fake'

    @override
    def create(
        self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig
    ) -> DataConfig:
        return DataConfig(repo_id=self.repo_id)


@dataclasses.dataclass(frozen=True)
class LeRobotDualDataConfig(DataConfigFactory):
    """VLA-Arena LeRobot data with the delta image for the Q-Former bridge."""

    extra_delta_transform: bool = False
    delta_chunk_size: int = 8

    @override
    def create(
        self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig
    ) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[libero_policy.DualLiberoInputs()],
            outputs=[libero_policy.LiberoOutputs()],
        )

        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=_transforms.Group(),
            data_transforms=data_transforms,
            model_transforms=ModelTransformFactory()(model_config),
            observation_delta_keys=('image', 'wrist_image'),
            delta_chunk_size=self.delta_chunk_size,
        )


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    name: tyro.conf.Suppress[str]
    project_name: str = 'openpi'
    exp_name: str = tyro.MISSING

    model: _model.BaseModelConfig = dataclasses.field(
        default_factory=pi0_config.Pi0Config
    )

    weight_loader: weight_loaders.WeightLoader = dataclasses.field(
        default_factory=weight_loaders.NoOpWeightLoader
    )

    pytorch_weight_path: str | None = None
    pytorch_training_precision: Literal['bfloat16', 'float32'] = 'bfloat16'

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(
        default_factory=_optimizer.CosineDecaySchedule
    )
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(
        default_factory=_optimizer.AdamW
    )
    ema_decay: float | None = 0.99

    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(
        default_factory=nnx.Nothing
    )

    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)

    # Norm stats are read from <assets_base_dir>/<name>/<repo_id>/norm_stats.json.
    assets_base_dir: str = './assets'
    checkpoint_base_dir: str = './checkpoints'

    seed: int = 42
    batch_size: int = 32
    num_workers: int = 2
    num_train_steps: int = 30_000

    log_interval: int = 100
    save_interval: int = 1000
    keep_period: int | None = 5000

    overwrite: bool = False
    resume: bool = False

    wandb_enabled: bool = True

    policy_metadata: dict[str, Any] | None = None

    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        if not self.exp_name:
            raise ValueError('--exp_name must be set')
        return (
            pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name
        ).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError('Cannot resume and overwrite at the same time.')


_CONFIGS = [
    # TUD: pi0 + Q-Former, initialized from pi0_base and trained on VLA-Arena L0.
    TrainConfig(
        name='pi0_dual_qformer_from_base_l0',
        model=pi0_dual_qformer_config.Pi0DualQFormerConfig(),
        data=LeRobotDualDataConfig(
            repo_id='VLA-Arena/VLA_Arena_L0_L_lerobot_openpi',
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
            delta_chunk_size=8,
        ),
        weight_loader=weight_loaders_dual.DualCheckpointWeightLoader(
            PI0_BASE_PARAMS
        ),
        num_train_steps=30_000,
    ),
]

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError('Config names must be unique.')
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli(
        {k: (k, v) for k, v in _CONFIGS_DICT.items()}
    )


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(
            config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0
        )
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ''
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]
