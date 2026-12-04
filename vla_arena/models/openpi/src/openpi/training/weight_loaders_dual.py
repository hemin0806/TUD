import dataclasses

import flax.traverse_util
import numpy as np
import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.download as download
from openpi.training.weight_loaders import WeightLoader


@dataclasses.dataclass(frozen=True)
class DualCheckpointWeightLoader(WeightLoader):
    """Loads a pi0 checkpoint into the TUD model.

    Parameters that exist only in TUD (the Q-Former) keep their random init.
    """

    params_path: str

    def load(self, params: at.Params) -> at.Params:
        loaded_params = _model.restore_params(
            download.maybe_download(self.params_path), restore_type=np.ndarray
        )
        flat_ref = flax.traverse_util.flatten_dict(params, sep='/')
        flat_loaded = flax.traverse_util.flatten_dict(loaded_params, sep='/')

        result = {}
        for k, v in flat_loaded.items():
            if k in flat_ref:
                result[k] = (
                    v.astype(flat_ref[k].dtype)
                    if v.dtype != flat_ref[k].dtype
                    else v
                )
        for k in flat_ref:
            if k not in result:
                result[k] = flat_ref[k]

        return flax.traverse_util.unflatten_dict(result, sep='/')
