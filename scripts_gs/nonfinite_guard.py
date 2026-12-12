"""Optional NaN/inf guard for the Habitat-Lab training / evaluation scripts.

Enabled with ``--nonfinite-guard`` in ``scripts_gs/{train,eval}_{pointnav,imagenav,objectnav}.sh``,
which selects the env below via ``habitat.env_task=GymHabitatEnvNonFiniteGuard``.

A geodesic distance can become ``inf`` mid-episode (e.g. when Detour cannot find a path on a
finely tessellated navmesh); ``DistanceToGoalReward`` then yields ``±inf``/``NaN`` and a single
such reward is enough to put NaN into the policy weights during DD-PPO training. When the guard
sees a non-finite **reward** it:

* sets that step's reward to 0 and ends the episode (``done=True``), so nothing non-finite
  reaches the rollout buffer;
* replaces metrics that were finite earlier in the episode and are now non-finite (e.g.
  ``distance_to_goal`` turning ``inf``) with their last finite value, so aggregated statistics
  stay finite (success / SPL are still decided by Habitat itself). Metrics that are NaN by
  design (sentinels such as ``tracknav_avatar_stats.nearest_wrong_distance`` with a single
  avatar) are left untouched and never trigger the guard;
* adds ``info["nonfinite_guard"]`` (1.0 if the episode was ended by the guard, else 0.0) on every
  step, which shows up in TensorBoard / evaluation metrics as the fraction of guarded episodes;
* appends a JSON line per event to ``$HABITAT_GS_NONFINITE_LOG_DIR/nonfinite_<host>_<pid>.jsonl``.

Without the option nothing changes: the default ``GymHabitatEnv`` is used.
"""
import json
import math
import os
import socket
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

import habitat
from habitat.core.environments import GymHabitatEnv
from habitat.core.logging import logger

ENV_NAME = "GymHabitatEnvNonFiniteGuard"
INFO_KEY = "nonfinite_guard"
LOG_DIR_ENV = "HABITAT_GS_NONFINITE_LOG_DIR"


def _scalar(v: Any) -> Optional[float]:
    """float value of a numeric scalar (bools and non-numbers -> None)."""
    if isinstance(v, (bool, np.bool_)):
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    if isinstance(v, np.ndarray) and v.ndim == 0 and np.issubdtype(v.dtype, np.number):
        return float(v)
    return None


def _sanitize(info: Dict[str, Any], last: Dict[str, float], fix: bool, prefix: str = "") -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Track the last finite value of every numeric metric. With ``fix``, return a copy of
    ``info`` where metrics that *were* finite earlier in the episode but are non-finite now are
    replaced by that last finite value (reported in the second return value). Metrics that have
    never been finite in this episode (NaN-by-design sentinels) are left as they are."""
    out, fixed = {}, {}
    for k, v in info.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out[k], b = _sanitize(v, last, fix, key + ".")
            fixed.update(b)
            continue
        f = _scalar(v)
        if f is not None and math.isfinite(f):
            last[key] = f
            out[k] = v
        elif f is not None and fix and key in last:
            fixed[key] = repr(f)
            out[k] = last[key]
        else:
            out[k] = v
    return out, fixed


@habitat.registry.register_env(name=ENV_NAME)
class GymHabitatEnvNonFiniteGuard(GymHabitatEnv):
    def __init__(self, config, dataset=None):
        super().__init__(config=config, dataset=dataset)
        self._last: Dict[str, float] = {}
        self._steps = 0
        self._events = 0
        self._log_dir = os.environ.get(LOG_DIR_ENV)

    def reset(self, *args, **kwargs):
        res = super().reset(*args, **kwargs)
        self._last, self._steps = {}, 0
        try:  # seed "last finite" values with the metrics at reset (e.g. the start distance)
            _sanitize(self.env.env.get_info(None), self._last, fix=False)
        except Exception:
            pass
        return res

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        self._steps += 1
        r = _scalar(reward)
        triggered = r is None or not math.isfinite(r)
        info, fixed = _sanitize(info, self._last, fix=triggered)
        if triggered:
            self._record({"reward": repr(reward), **fixed}, action)
            reward, done = 0.0, True
        info[INFO_KEY] = 1.0 if triggered else 0.0
        return obs, reward, done, info

    def _record(self, bad: Dict[str, str], action) -> None:
        self._events += 1
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(),
               "rank": os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")),
               "step": self._steps, "nonfinite": bad}
        try:
            ep = self.env.current_episode()
            rec.update(scene_id=ep.scene_id, episode_id=ep.episode_id)
            rec["agent_position"] = [float(x) for x in self.env._sim.get_agent_state().position]
        except Exception as e:  # never let logging break the rollout
            rec["context_error"] = repr(e)
        try:
            rec["action"] = action.tolist() if hasattr(action, "tolist") else action
        except Exception:
            rec["action"] = repr(action)
        if self._events <= 20 or self._events % 100 == 0:
            logger.warning(f"[nonfinite_guard] episode ended safely ({self._events} so far in pid {os.getpid()}): {rec}")
        if self._log_dir:
            os.makedirs(self._log_dir, exist_ok=True)
            path = os.path.join(self._log_dir, f"nonfinite_{socket.gethostname()}_{os.getpid()}.jsonl")
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
