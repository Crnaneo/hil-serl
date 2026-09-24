"""Replay images with an explicit next observation, even across skipped frames.

The adjacent-image shortcut is invalid for (obs_t, action_t, obs_(t+2)) and
for a sparse intervention-only buffer. Frames are compressed on insertion and
deduplicated by content, so consecutive online rows still share their images.
"""

from __future__ import annotations

import copy
import hashlib
import zlib

import gymnasium as gym
import numpy as np
from flax.core import frozen_dict

from serl_launcher.data.replay_buffer import ReplayBuffer


class ExplicitNextImageReplayBuffer(ReplayBuffer):
    def __init__(self, observation_space, action_space, capacity, image_keys,
                 include_grasp_penalty=False):
        self.image_keys = tuple(image_keys)
        self._image_shapes = {}
        self._obs_frame_ids = {key: [None] * capacity for key in self.image_keys}
        self._next_frame_ids = {key: [None] * capacity for key in self.image_keys}
        self._frames = {}  # digest -> [zlib payload, reference count]
        compact_space = copy.deepcopy(observation_space)
        for key in self.image_keys:
            image_space = compact_space.spaces.pop(key)
            if not isinstance(image_space, gym.spaces.Box) or image_space.dtype != np.uint8:
                raise ValueError(f"{key}: expected a uint8 image Box")
            self._image_shapes[key] = image_space.shape
        ReplayBuffer.__init__(self, compact_space, action_space, capacity,
                              include_grasp_penalty=include_grasp_penalty)

    def _intern(self, value, image_key):
        array = np.asarray(value)
        if array.shape != self._image_shapes[image_key] or array.dtype != np.uint8:
            raise ValueError(f"{image_key}: expected uint8 {self._image_shapes[image_key]}, got {array.shape} {array.dtype}")
        raw = np.ascontiguousarray(array).tobytes()
        digest = hashlib.blake2b(raw, digest_size=20).digest()
        entry = self._frames.get(digest)
        if entry is None:
            self._frames[digest] = [zlib.compress(raw, level=1), 1]
        else:
            entry[1] += 1
        return digest

    def _release(self, digest):
        if digest is None:
            return
        entry = self._frames[digest]
        entry[1] -= 1
        if entry[1] == 0:
            del self._frames[digest]

    def insert(self, data_dict):
        index = self._insert_index
        row = data_dict.copy()
        row["observations"] = row["observations"].copy()
        row["next_observations"] = row["next_observations"].copy()
        new_ids = []
        try:
            for key in self.image_keys:
                obs_id = self._intern(row["observations"].pop(key), key)
                new_ids.append(obs_id)
                next_id = self._intern(row["next_observations"].pop(key), key)
                new_ids.append(next_id)
            super().insert(row)
        except Exception:
            for digest in new_ids:
                self._release(digest)
            raise
        for key, obs_id, next_id in zip(self.image_keys, new_ids[::2], new_ids[1::2]):
            self._release(self._obs_frame_ids[key][index])
            self._release(self._next_frame_ids[key][index])
            self._obs_frame_ids[key][index] = obs_id
            self._next_frame_ids[key][index] = next_id

    def _decode(self, digest, image_key):
        payload = self._frames[digest][0]
        return np.frombuffer(zlib.decompress(payload), dtype=np.uint8).reshape(
            self._image_shapes[image_key]
        )

    def sample(self, batch_size, keys=None, indx=None, pack_obs_and_next_obs=False):
        if pack_obs_and_next_obs:
            raise ValueError("Two-frame replay images cannot use adjacent-frame packing")
        if indx is None:
            random_indices = getattr(self.np_random, "integers", None)
            indx = (
                random_indices(len(self), size=batch_size)
                if random_indices is not None
                else self.np_random.randint(len(self), size=batch_size)
            )
        indx = np.asarray(indx, dtype=np.int64)
        if indx.shape != (batch_size,) or np.any(indx < 0) or np.any(indx >= len(self)):
            raise ValueError("Invalid replay sample indices")
        batch = super().sample(batch_size, keys=keys, indx=indx).unfreeze()
        if "observations" in batch:
            for key in self.image_keys:
                batch["observations"][key] = np.stack([
                    self._decode(self._obs_frame_ids[key][i], key) for i in indx
                ])
        if "next_observations" in batch:
            for key in self.image_keys:
                batch["next_observations"][key] = np.stack([
                    self._decode(self._next_frame_ids[key][i], key) for i in indx
                ])
        return frozen_dict.freeze(batch)
