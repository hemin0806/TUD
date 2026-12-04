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

import dataclasses

import einops
import numpy as np
from openpi import transforms


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, 'c h w -> h w c')
    return image


@dataclasses.dataclass(frozen=True)
class DualLiberoInputs(transforms.DataTransformFn):
    """Maps VLA-Arena observations to model inputs for TUD.

    Training samples also carry a second frame (the delta image, `*_delta`
    keys) for the Q-Former bridge. At inference no `*_delta` keys are produced.
    """

    def __call__(self, data: dict) -> dict:
        img_key = 'image' if 'image' in data else 'observation/image'
        wrist_key = (
            'wrist_image' if 'wrist_image' in data else 'observation/wrist_image'
        )
        state_key = 'state' if 'state' in data else 'observation/state'

        raw_image = np.asarray(data[img_key])
        raw_wrist = np.asarray(data[wrist_key])

        if raw_image.ndim == 4:
            k = np.random.randint(0, raw_image.shape[0])
            prefix_image = _parse_image(raw_image[0])
            delta_image = _parse_image(raw_image[k])
            prefix_wrist = _parse_image(raw_wrist[0])
            delta_wrist = _parse_image(raw_wrist[k])
        else:
            prefix_image = _parse_image(raw_image)
            delta_image = None
            prefix_wrist = _parse_image(raw_wrist)
            delta_wrist = None

        inputs = {
            'state': np.asarray(data[state_key]),
            'image': {
                'base_0_rgb': prefix_image,
                'left_wrist_0_rgb': prefix_wrist,
                'right_wrist_0_rgb': np.zeros_like(prefix_image),
            },
            'image_mask': {
                'base_0_rgb': np.True_,
                'left_wrist_0_rgb': np.True_,
                'right_wrist_0_rgb': np.False_,
            },
        }

        if delta_image is not None:
            inputs['image']['base_0_rgb_delta'] = delta_image
            inputs['image_mask']['base_0_rgb_delta'] = np.True_
            inputs['image']['left_wrist_0_rgb_delta'] = delta_wrist
            inputs['image_mask']['left_wrist_0_rgb_delta'] = np.True_

        if 'actions' in data:
            inputs['actions'] = data['actions']
        if 'prompt' in data:
            inputs['prompt'] = data['prompt']

        return inputs


@dataclasses.dataclass(frozen=True)
class LiberoOutputs(transforms.DataTransformFn):
    """Keeps the 7 VLA-Arena action dims (the rest is model padding)."""

    def __call__(self, data: dict) -> dict:
        return {'actions': np.asarray(data['actions'][:, :7])}
