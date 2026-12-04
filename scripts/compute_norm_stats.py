"""Compute state/action normalization stats for a training config.

Writes <assets_base_dir>/<config name>/<repo_id>/norm_stats.json.

  python scripts/compute_norm_stats.py --config-name pi0_dual_qformer_from_base_l0 \
      --assets-base-dir assets
"""

import dataclasses
import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / 'vla_arena' / 'models' / 'openpi' / 'src'))

import numpy as np
import openpi.shared.normalize as normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as transforms
import tqdm
import tyro


class RemoveStrings(transforms.DataTransformFn):
    def __call__(self, x: dict) -> dict:
        return {
            k: v
            for k, v in x.items()
            if not np.issubdtype(np.asarray(v).dtype, np.str_)
        }


def main(
    config_name: str,
    assets_base_dir: str = 'assets',
    max_frames: int | None = None,
):
    config = dataclasses.replace(
        _config.get_config(config_name), assets_base_dir=assets_base_dir
    )
    data_config = config.data.create(config.assets_dirs, config.model)

    dataset = _data_loader.create_torch_dataset(
        data_config, config.model.action_horizon, config.model
    )
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            RemoveStrings(),
        ],
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // config.batch_size
        shuffle = True
    else:
        num_batches = len(dataset) // config.batch_size
        shuffle = False
    data_loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=shuffle,
        num_batches=num_batches,
    )

    keys = ['state', 'actions']
    stats = {key: normalize.RunningStats() for key in keys}
    for batch in tqdm.tqdm(data_loader, total=num_batches, desc='Computing stats'):
        for key in keys:
            stats[key].update(np.asarray(batch[key]))

    norm_stats = {key: s.get_statistics() for key, s in stats.items()}
    output_path = config.assets_dirs / data_config.repo_id
    print(f'Writing stats to: {output_path}')
    normalize.save(output_path, norm_stats)


if __name__ == '__main__':
    tyro.cli(main)
