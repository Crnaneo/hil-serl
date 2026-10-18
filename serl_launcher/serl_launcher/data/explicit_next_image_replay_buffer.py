"""Replay images with an explicit next observation, even across skipped frames.

The adjacent-image shortcut is invalid for (obs_t, action_t, obs_(t+2)) and
for a sparse intervention-only buffer. Frames are deduplicated by content, so
consecutive online rows still share their images. They are kept uncompressed
in chunked per-camera tables: camera frames barely compress with zlib, and
decoding every sampled frame made replay sampling the learner's bottleneck.
"""

from __future__ import annotations

import copy
import hashlib

import gymnasium as gym
import numpy as np
from flax.core import frozen_dict

from serl_launcher.data.replay_buffer import ReplayBuffer

# Frame tables grow in chunks of about this size, so memory follows the frames
# actually stored instead of the row capacity, and growth never copies old frames.
FRAME_CHUNK_BYTES = 128 << 20


class _FrameTable:
    """Content-deduplicated, reference-counted frames for one image key."""

    def __init__(self, shape, chunk_bytes=FRAME_CHUNK_BYTES):
        self.shape = tuple(shape)
        self.chunk_size = max(1, int(chunk_bytes) // max(1, int(np.prod(self.shape))))
        self._chunks = []
        self._slot_of = {}  # digest -> slot
        self._digests = []  # slot -> digest, None while the slot is free
        self._refs = []     # slot -> reference count
        self._free = []

    def __len__(self):
        return len(self._slot_of)

    @property
    def allocated_slots(self):
        return len(self._refs)

    def intern(self, frame):
        frame = np.ascontiguousarray(frame)
        digest = hashlib.blake2b(frame.reshape(-1), digest_size=20).digest()
        slot = self._slot_of.get(digest)
        if slot is None:
            slot = self._free.pop() if self._free else self._new_slot()
            self._chunks[slot // self.chunk_size][slot % self.chunk_size] = frame
            self._slot_of[digest] = slot
            self._digests[slot] = digest
        self._refs[slot] += 1
        return slot

    def _new_slot(self):
        slot = len(self._refs)
        if slot == len(self._chunks) * self.chunk_size:
            self._chunks.append(np.empty((self.chunk_size,) + self.shape, np.uint8))
        self._refs.append(0)
        self._digests.append(None)
        return slot

    def release(self, slot):
        if slot < 0:
            return
        self._refs[slot] -= 1
        if self._refs[slot] == 0:
            del self._slot_of[self._digests[slot]]
            self._digests[slot] = None
            self._free.append(slot)

    def gather(self, slots):
        """Copy the frames at `slots`; the result never aliases table memory."""
        chunk, offset = np.divmod(slots, self.chunk_size)
        if len(self._chunks) == 1:
            return self._chunks[0][offset]
        out = np.empty((len(slots),) + self.shape, np.uint8)
        for index in np.unique(chunk):
            rows = chunk == index
            out[rows] = self._chunks[index][offset[rows]]
        return out


class ExplicitNextImageReplayBuffer(ReplayBuffer):
    def __init__(self, observation_space, action_space, capacity, image_keys,
                 include_grasp_penalty=False, frame_chunk_bytes=FRAME_CHUNK_BYTES):
        self.image_keys = tuple(image_keys)
        self._image_shapes = {}
        self._tables = {}
        self._obs_slots = {key: np.full(capacity, -1, np.int64) for key in self.image_keys}
        self._next_slots = {key: np.full(capacity, -1, np.int64) for key in self.image_keys}
        compact_space = copy.deepcopy(observation_space)
        for key in self.image_keys:
            image_space = compact_space.spaces.pop(key)
            if not isinstance(image_space, gym.spaces.Box) or image_space.dtype != np.uint8:
                raise ValueError(f"{key}: expected a uint8 image Box")
            self._image_shapes[key] = image_space.shape
            self._tables[key] = _FrameTable(image_space.shape, frame_chunk_bytes)
        ReplayBuffer.__init__(self, compact_space, action_space, capacity,
                              include_grasp_penalty=include_grasp_penalty)

    def _intern(self, value, image_key):
        array = np.asarray(value)
        if array.shape != self._image_shapes[image_key] or array.dtype != np.uint8:
            raise ValueError(f"{image_key}: expected uint8 {self._image_shapes[image_key]}, got {array.shape} {array.dtype}")
        return self._tables[image_key].intern(array)

    def insert(self, data_dict):
        index = self._insert_index
        row = data_dict.copy()
        row["observations"] = row["observations"].copy()
        row["next_observations"] = row["next_observations"].copy()
        new_slots = []
        try:
            for key in self.image_keys:
                new_slots.append((key, self._intern(row["observations"].pop(key), key)))
                new_slots.append((key, self._intern(row["next_observations"].pop(key), key)))
            super().insert(row)
        except Exception:
            for key, slot in new_slots:
                self._tables[key].release(slot)
            raise
        for key, (_, obs_slot), (_, next_slot) in zip(self.image_keys, new_slots[::2], new_slots[1::2]):
            self._tables[key].release(self._obs_slots[key][index])
            self._tables[key].release(self._next_slots[key][index])
            self._obs_slots[key][index] = obs_slot
            self._next_slots[key][index] = next_slot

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
                batch["observations"][key] = self._tables[key].gather(self._obs_slots[key][indx])
        if "next_observations" in batch:
            for key in self.image_keys:
                batch["next_observations"][key] = self._tables[key].gather(self._next_slots[key][indx])
        return frozen_dict.freeze(batch)
