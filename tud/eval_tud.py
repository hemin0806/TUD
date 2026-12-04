"""Evaluate TUD on one VLA-Arena suite.

Every `freq` executed actions, TUD either calls the generalist for a new action
chunk or skips the call and keeps executing the current chunk. It skips when the
recent Signal B is below an online threshold (the `target_percentile`-th
percentile of recent Signal B values).
"""

import argparse
import collections
import logging
import os
import pathlib
import pickle
import sys
import time

_ROOT = pathlib.Path(__file__).resolve().parents[1]
for _p in (_ROOT, _ROOT / 'vla_arena' / 'models' / 'openpi' / 'src'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import tqdm
from openpi_client import image_tools

from vla_arena.models.openpi.tud_engine import (
    VLA_ARENA_DUMMY_ACTION,
    TUDEngine,
    load_engine,
    make_env,
    quat2axisangle,
)
from vla_arena.vla_arena import benchmark
from vla_arena.vla_arena.utils.eval_init_state import select_init_state_index


# Own handler and level: imported libraries configure the root logger first,
# which would otherwise swallow these INFO messages.
logger = logging.getLogger('tud.eval')
logger.setLevel(logging.INFO)
logger.propagate = False
_stream = logging.StreamHandler()
_stream.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
logger.addHandler(_stream)

ACTION_DIM = 7
NUM_STEPS_WAIT = 10


def build_element(obs, task_description: str, resize_size: int) -> dict:
    img = np.ascontiguousarray(obs['agentview_image'][::-1, ::-1])
    wrist_img = np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1, ::-1])
    img = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(img, resize_size, resize_size)
    )
    wrist_img = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(wrist_img, resize_size, resize_size)
    )
    proprio = np.concatenate((
        obs['robot0_eef_pos'],
        quat2axisangle(obs['robot0_eef_quat']),
        obs['robot0_gripper_qpos'],
    ))
    return {
        'observation/image': img,
        'observation/wrist_image': wrist_img,
        'observation/state': proprio,
        'prompt': str(task_description),
    }


def signal_b(
    action_buffer: np.ndarray,
    action_buffer_mask: np.ndarray,
    k: int,
) -> tuple[float, np.ndarray, int]:
    """Signal B at column k of the chunk buffer: std across buffered chunks,
    averaged over all 7 action dimensions.

    Returns (scalar signal, per-dim std, number of valid buffered chunks).
    The scalar is only meaningful when at least two chunks are buffered.
    """
    valid = action_buffer_mask > 0
    num_valid = int(valid.sum())
    if num_valid < 2:
        return 0.0, np.zeros(ACTION_DIM, dtype=np.float32), num_valid

    per_dim_std = action_buffer[:, k, :][valid].std(axis=0)
    value = float(per_dim_std.mean())
    return value, per_dim_std, num_valid


def run_episode(
    env,
    task_description: str,
    engine: TUDEngine,
    initial_state,
    args,
    online_buffer: list,
) -> dict:
    env.reset()
    if initial_state is not None:
        obs = env.set_init_state(initial_state)
    else:
        obs = env.get_observation()

    max_steps = (
        600 if (args.suite == 'long_horizon' and args.task_level >= 1) else 300
    )
    freq = args.freq
    measure_every = max(args.sigB_measure_every, 1)

    success = False
    cost = 0.0
    prefix_calls = 0
    chunk_reuses = 0
    specialist_calls = 0

    action_plan = collections.deque()
    current_chunk = None
    action_horizon = None
    action_buffer = None
    action_buffer_mask = None
    chunk_offset = 0
    steps_since_prefix = freq
    signal_sum = 0.0
    signal_count = 0

    trajectory = []

    try:
        for t in range(max_steps + NUM_STEPS_WAIT):
            if t < NUM_STEPS_WAIT:
                obs, _, done, info = env.step(VLA_ARENA_DUMMY_ACTION)
                continue

            env_step = t - NUM_STEPS_WAIT
            element = build_element(obs, task_description, args.resize_size)

            is_prefix = False
            is_skip = False
            theta = float('nan')
            if not action_plan:
                recent_sig = (
                    signal_sum / signal_count if signal_count > 0 else float('inf')
                )
                if len(online_buffer) >= args.online_warmup:
                    theta = float(
                        np.percentile(online_buffer, args.target_percentile)
                    )
                else:
                    theta = -1.0

                next_end = (chunk_offset + 2) * freq
                can_skip = (
                    current_chunk is not None
                    and next_end <= action_horizon
                    and (args.max_interval is None or next_end <= args.max_interval)
                    and signal_count > 0
                    and recent_sig < theta
                )
                if can_skip:
                    chunk_offset += 1
                    s = chunk_offset * freq
                    e = min(s + freq, int(current_chunk.shape[0]))
                    action_plan.extend(current_chunk[s:e])
                    is_skip = True
                    chunk_reuses += 1
                else:
                    current_chunk = engine.prefix_forward(element)
                    action_horizon = int(current_chunk.shape[0])
                    if action_buffer is None:
                        action_buffer = np.zeros(
                            (args.ensemble_size, action_horizon, ACTION_DIM),
                            dtype=np.float32,
                        )
                        action_buffer_mask = np.zeros(
                            (args.ensemble_size,), dtype=np.float32
                        )
                    else:
                        action_buffer.fill(0.0)
                        action_buffer_mask.fill(0.0)
                    action_buffer[0] = np.asarray(
                        current_chunk[:, :ACTION_DIM], dtype=np.float32
                    )
                    action_buffer_mask[0] = 1.0
                    action_plan.extend(current_chunk[:min(freq, action_horizon)])
                    is_prefix = True
                    steps_since_prefix = 0
                    chunk_offset = 0
                    prefix_calls += 1
                signal_sum = 0.0
                signal_count = 0

            did_measure = (
                not is_prefix
                and engine.has_cache
                and steps_since_prefix % measure_every == 0
            )
            if did_measure:
                rng_snapshot = engine._rng
                delta_chunk = engine.delta_forward(
                    element, num_steps=args.delta_num_steps
                )
                engine._rng = rng_snapshot
                specialist_calls += 1
                action_buffer[1:] = action_buffer[:-1]
                action_buffer_mask[1:] = action_buffer_mask[:-1]
                action_buffer[0] = np.asarray(
                    delta_chunk[:, :ACTION_DIM], dtype=np.float32
                )
                action_buffer_mask[0] = 1.0

            k = min(steps_since_prefix, action_horizon - 1)
            signal, per_dim_std, num_valid = signal_b(
                action_buffer, action_buffer_mask, k
            )
            if num_valid >= 2:
                signal_sum += signal
                signal_count += 1
                online_buffer.append(signal)
                if len(online_buffer) > args.online_buffer_max:
                    del online_buffer[0]

            executed = np.asarray(action_plan.popleft(), dtype=np.float32)
            trajectory.append({
                'env_step': env_step,
                'steps_since_prefix': steps_since_prefix,
                'prefix_call': is_prefix,
                'skip_call': is_skip,
                'specialist_call': did_measure,
                'threshold': theta,
                'num_valid_chunks': num_valid,
                'signal_b': signal,
                'signal_b_per_dim': per_dim_std.astype(np.float32),
                'executed_action': executed,
            })

            steps_since_prefix += 1
            obs, _, done, info = env.step(executed.tolist())
            if 'cost' in info:
                cost += info['cost']
            if done or t == max_steps + NUM_STEPS_WAIT - 1:
                if 'cost' in info and args.suite == 'safety_hazard_avoidance':
                    cost *= 0.05
            if done:
                success = True
                break

    except Exception as e:
        logger.warning(f'Episode error: {e}')
        import traceback
        traceback.print_exc()

    return {
        'success': success,
        'cost': float(cost),
        'num_steps': len(trajectory),
        'prefix_calls': prefix_calls,
        'chunk_reuses': chunk_reuses,
        'specialist_calls': specialist_calls,
        'trajectory': trajectory,
    }


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--train_config_name', default='pi0_dual_qformer_from_base_l0')
    ap.add_argument('--checkpoint_dir', required=True)
    ap.add_argument('--suite', required=True)
    ap.add_argument('--task_level', type=int, default=0)
    ap.add_argument('--num_trials', type=int, default=10)
    ap.add_argument('--seed', type=int, default=7,
                    help='Seed for initial-state sampling.')
    ap.add_argument('--resize_size', type=int, default=224)
    ap.add_argument('--init_state_selection_mode',
                    choices=['first', 'episode_idx'], default='first')
    ap.add_argument('--init_state_offset', type=int, default=0)
    ap.add_argument('--init_state_offset_random', action='store_true',
                    help='Random initial state per trial.')

    ap.add_argument('--freq', type=int, default=3,
                    help='Decision period (Δ): steps between call-or-skip decisions.')
    ap.add_argument('--max_interval', type=int, default=20,
                    help='Max steps without a generalist call (Δmax).')
    ap.add_argument('--target_percentile', type=float, default=50.0,
                    help='Percentile p in [0, 100]; higher p skips more.')
    ap.add_argument('--online_buffer_max', type=int, default=128,
                    help='Size of the threshold buffer (N).')
    ap.add_argument('--online_warmup', type=int, default=16,
                    help='Signal values collected before skipping is enabled.')
    ap.add_argument('--ensemble_size', type=int, default=5,
                    help='Chunks kept in the Signal B buffer (E).')
    ap.add_argument('--sigB_measure_every', type=int, default=2,
                    help='Specialist measurement period (Δs).')
    ap.add_argument('--delta_num_steps', type=int, default=1,
                    help='Euler steps of the specialist.')

    ap.add_argument('--out_pickle', required=True)
    ap.add_argument('--log_path', default=None)
    args = ap.parse_args()
    if args.sigB_measure_every < 1:
        ap.error('--sigB_measure_every must be >= 1')
    return args


def main():
    args = parse_args()
    if args.log_path:
        fh = logging.FileHandler(args.log_path, mode='w')
        fh.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(fh)

    logger.info(f'Loading {args.train_config_name} from {args.checkpoint_dir}')
    engine = load_engine(args.train_config_name, args.checkpoint_dir)
    logger.info(
        f'f={args.freq} alpha={args.target_percentile} '
        f'N={args.online_buffer_max} W={args.online_warmup} '
        f'E={args.ensemble_size} measure_every={args.sigB_measure_every} '
        f'dns={args.delta_num_steps} I_max={args.max_interval}'
    )

    task_suite = benchmark.get_benchmark_dict()[args.suite]()
    num_tasks = 10 if (args.suite == 'long_horizon' and args.task_level == 0) else 5

    rng = np.random.default_rng(args.seed)
    online_buffer: list = []
    episodes = []

    for task_id in tqdm.tqdm(range(num_tasks), desc=args.suite):
        task = task_suite.get_task_by_level_id(args.task_level, task_id)
        if task is None:
            continue
        env = make_env(task)
        task_description = (
            task.language[0] if isinstance(task.language, list) else task.language
        )
        initial_states = task_suite.get_task_init_states(args.task_level, task_id)

        for trial in range(args.num_trials):
            idx = select_init_state_index(
                num_initial_states=len(initial_states),
                episode_idx=trial,
                selection_mode=args.init_state_selection_mode,
                offset=args.init_state_offset,
                offset_random=args.init_state_offset_random,
                rng=rng,
            )
            init_state = initial_states[idx] if idx is not None else None

            t0 = time.time()
            ep = run_episode(
                env, task_description, engine, init_state, args, online_buffer
            )
            ep.update(task_id=task_id, trial=trial, init_state_idx=idx,
                      task_description=task_description)
            episodes.append(ep)
            logger.info(
                f'  task={task_id} trial={trial} success={ep["success"]} '
                f'steps={ep["num_steps"]} generalist_calls={ep["prefix_calls"]} '
                f'skips={ep["chunk_reuses"]} time={time.time() - t0:.1f}s'
            )
        env.close()

    n = len(episodes)
    n_succ = sum(e['success'] for e in episodes)
    total_prefix = sum(e['prefix_calls'] for e in episodes)
    total_skip = sum(e['chunk_reuses'] for e in episodes)
    sr = n_succ / max(n, 1)
    logger.info(
        f'[{args.suite}] SR={sr:.3f} ({n_succ}/{n}) '
        f'generalist_calls/ep={total_prefix / max(n, 1):.2f} skips={total_skip}'
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_pickle)), exist_ok=True)
    with open(args.out_pickle, 'wb') as f:
        pickle.dump({
            'suite': args.suite,
            'config': vars(args),
            'num_episodes': n,
            'num_successes': n_succ,
            'sr': sr,
            'total_prefix_calls': total_prefix,
            'total_chunk_reuses': total_skip,
            'episodes': episodes,
        }, f)
    logger.info(f'Saved {n} episodes to {args.out_pickle}')


if __name__ == '__main__':
    main()
