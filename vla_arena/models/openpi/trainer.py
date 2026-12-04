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

"""JAX training entrypoint for TUD.

Usage:
  python trainer.py --config configs/tud_l0.yaml

The YAML must contain `name` (a config in openpi/training/config.py); every
other key overrides the matching TrainConfig field.
"""

import dataclasses
import functools
import logging
import platform
import sys
import time
from pathlib import Path
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
import flax.traverse_util as traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm
import wandb
import yaml
from flax.training import common_utils


_openpi_src = Path(__file__).parent / 'src'
if str(_openpi_src) not in sys.path:
    sys.path.insert(0, str(_openpi_src))

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders


def init_logging():
    level_mapping = {
        'DEBUG': 'D',
        'INFO': 'I',
        'WARNING': 'W',
        'ERROR': 'E',
        'CRITICAL': 'C',
    }

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(
                record.levelname, record.levelname
            )
            return super().format(record)

    formatter = CustomFormatter(
        fmt='%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)',
        datefmt='%H:%M:%S',
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    else:
        logger.handlers[0].setFormatter(formatter)


def init_wandb(
    config: _config.TrainConfig, *, resuming: bool, enabled: bool = True
):
    if not enabled:
        wandb.init(mode='disabled')
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(
            f'Checkpoint directory {ckpt_dir} does not exist.'
        )

    if resuming:
        run_id = (ckpt_dir / 'wandb_id.txt').read_text().strip()
        wandb.init(id=run_id, resume='must', project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / 'wandb_id.txt').write_text(wandb.run.id)


def _load_weights_and_validate(
    loader: _weight_loaders.WeightLoader, params_shape: at.Params
) -> at.Params:
    """Loads weights, checks them against the model shapes, drops unloaded leaves."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(
        expected=params_shape,
        got=loaded_params,
        check_shapes=True,
        check_dtypes=True,
    )
    return traverse_util.unflatten_dict(
        {
            k: v
            for k, v in traverse_util.flatten_dict(loaded_params).items()
            if not isinstance(v, jax.ShapeDtypeStruct)
        }
    )


@at.typecheck
def init_train_state(
    config: _config.TrainConfig,
    init_rng: at.KeyArrayLike,
    mesh: jax.sharding.Mesh,
    *,
    resume: bool,
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(
        config.optimizer, config.lr_schedule, weight_decay_mask=None
    )

    def init(
        rng: at.KeyArrayLike, partial_params: at.Params | None = None
    ) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        model = config.model.create(model_rng)

        if partial_params is not None:
            graphdef, state = nnx.split(model)
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        params = nnx_utils.state_map(
            params,
            config.freeze_filter,
            lambda p: p.replace(p.value.astype(jnp.bfloat16)),
        )

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    partial_params = _load_weights_and_validate(
        config.weight_loader, train_state_shape.params.to_pure_dict()
    )
    replicated_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec()
    )

    train_state = jax.jit(
        init,
        donate_argnums=(1,),
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
    ):
        chunked_loss = model.compute_loss(
            rng, observation, actions, train=True
        )
        return jnp.mean(chunked_loss)

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch

    diff_state = nnx.DiffState(0, config.trainable_filter)
    loss, grads = nnx.value_and_grad(loss_fn, argnums=diff_state)(
        model, train_rng, observation, actions
    )

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(
        state, step=state.step + 1, params=new_params, opt_state=new_opt_state
    )
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old
                + (1 - state.ema_decay) * new,
                state.ema_params,
                new_params,
            ),
        )

    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(
                nnx_utils.PathRegex(
                    '.*/(bias|scale|pos_embedding|input_embedding)'
                )
            ),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info = {
        'loss': loss,
        'grad_norm': optax.global_norm(grads),
        'param_norm': optax.global_norm(kernel_params),
    }
    return new_state, info


def train_loop(config: _config.TrainConfig):
    init_logging()
    is_main = jax.process_index() == 0

    if is_main:
        logging.info(
            f'Running on: {platform.node()} | world_size={jax.process_count()}'
        )
        logging.info(
            f'Training config: batch_size={config.batch_size}, num_train_steps={config.num_train_steps}'
        )
        logging.info(f'LR schedule: {type(config.lr_schedule).__name__}')
        logging.info(f'Optimizer: {type(config.optimizer).__name__}')
        logging.info(f'EMA decay: {config.ema_decay}')

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f'Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}.'
        )

    jax.config.update(
        'jax_compilation_cache_dir',
        str(epath.Path('~/.cache/jax').expanduser()),
    )

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS)
    )
    replicated_sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec()
    )

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )

    if is_main:
        init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    data_loader = _data_loader.create_data_loader(
        config,
        sharding=data_sharding,
        shuffle=True,
    )
    data_iter = iter(data_loader)
    batch = next(data_iter)

    if is_main:
        logging.info(
            f'Initialized data loader:\n{training_utils.array_tree_to_info(batch)}'
        )

    if is_main and config.wandb_enabled and not resuming:
        all_views = [np.array(img) for img in batch[0].images.values()]
        images_to_log = [
            wandb.Image(np.concatenate([v[i] for v in all_views], axis=1))
            for i in range(min(5, len(all_views[0])))
        ]
        wandb.log({'camera_views': images_to_log}, step=0)

    train_state, train_state_sharding = init_train_state(
        config, init_rng, mesh, resume=resuming
    )
    jax.block_until_ready(train_state)

    if is_main:
        logging.info(
            f'Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}'
        )

    if resuming:
        train_state = _checkpoints.restore_state(
            checkpoint_manager, train_state, data_loader
        )

    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(
            replicated_sharding,
            train_state_sharding,
            data_sharding,
        ),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    start_step = int(train_state.step)
    pbar = (
        tqdm.tqdm(
            range(start_step, config.num_train_steps),
            initial=start_step,
            total=config.num_train_steps,
            dynamic_ncols=True,
        )
        if is_main
        else None
    )

    infos = []
    start_time = None
    for step in range(start_step, config.num_train_steps):
        if step == start_step and is_main:
            start_time = time.time()

        with sharding.set_mesh(mesh):
            train_state, info = ptrain_step(train_rng, train_state, batch)
        infos.append(info)

        if is_main and (step % config.log_interval == 0):
            elapsed = time.time() - start_time if start_time else 0

            stacked_infos = common_utils.stack_forest(infos)
            reduced_info = jax.device_get(
                jax.tree.map(jnp.mean, stacked_infos)
            )
            info_str = ', '.join(
                f'{k}={v:.4f}' for k, v in reduced_info.items()
            )
            logging.info(f'step={step} {info_str} time={elapsed:.1f}s')

            if config.wandb_enabled:
                log_payload = dict(reduced_info)
                log_payload['step'] = step
                log_payload['time_per_step'] = (
                    elapsed / config.log_interval
                    if config.log_interval > 0
                    else 0
                )
                wandb.log(log_payload, step=step)

            if start_time:
                start_time = time.time()
            infos = []

        batch = next(data_iter)

        if (
            step % config.save_interval == 0 and step > start_step
        ) or step == config.num_train_steps - 1:
            if is_main:
                _checkpoints.save_state(
                    checkpoint_manager, train_state, data_loader, step
                )
                logging.info(f'Saved checkpoint at step {step}')

        if pbar is not None:
            pbar.update(1)
            if infos:
                latest_info = infos[-1]
                pbar.set_postfix(
                    {
                        'loss': f"{latest_info['loss']:.4f}",
                        'grad_norm': f"{latest_info.get('grad_norm', 0):.2f}",
                        'step': step,
                    }
                )

    if pbar is not None:
        pbar.close()

    if is_main and config.wandb_enabled:
        wandb.finish()

    if is_main:
        logging.info('Waiting for checkpoint manager to finish')
    checkpoint_manager.wait_until_finished()


def _yaml_to_tyro_args(prefix: str, d: dict) -> list[str]:
    """Flattens a YAML dict into tyro CLI flags (None values are skipped)."""
    args = []
    for key, value in d.items():
        if key == 'name':
            continue
        full_key = f'{prefix}.{key}' if prefix else key
        if isinstance(value, dict):
            args.extend(_yaml_to_tyro_args(full_key, value))
        elif isinstance(value, (list, tuple)):
            args.append(f"--{full_key}={','.join(str(v) for v in value)}")
        elif isinstance(value, bool):
            args.append(f'--{full_key}' if value else f'--no-{full_key}')
        elif value is None:
            continue
        else:
            args.append(f'--{full_key}={value}')
    return args


def load_config(config_path: str | Path, **overrides) -> _config.TrainConfig:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f'Config file not found at: {config_path}')

    with open(config_path) as f:
        yaml_data = yaml.safe_load(f)
    yaml_data.update(overrides)
    if not isinstance(yaml_data, dict) or 'name' not in yaml_data:
        raise ValueError(f'{config_path} must define `name`.')

    original_argv = sys.argv.copy()
    try:
        sys.argv = ['trainer.py', yaml_data['name']] + _yaml_to_tyro_args(
            '', yaml_data
        )
        return _config.cli()
    finally:
        sys.argv = original_argv


def main(
    config: _config.TrainConfig | str | Path | None = None, **override_kwargs
):
    init_logging()
    if isinstance(config, (str, Path)):
        cfg = load_config(config, **override_kwargs)
    elif isinstance(config, _config.TrainConfig):
        cfg = config
    elif config is None:
        cfg = _config.cli()
    else:
        raise ValueError(f'Unsupported config type: {type(config)}.')

    logging.info(
        f'Config: {cfg.name} | dataset={cfg.data.repo_id} | steps={cfg.num_train_steps}'
    )
    train_loop(cfg)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--overwrite', action='store_true')
    args, _ = parser.parse_known_args()

    overrides = {'overwrite': True} if args.overwrite else {}
    main(config=args.config, **overrides)
