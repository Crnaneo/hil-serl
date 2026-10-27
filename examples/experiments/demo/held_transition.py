"""Commit replay rows one step late so an episode end on an empty step is not lost.

In RTC mode the actor steps faster than DROID feedback arrives, so many env
steps carry no executed transition and are not stored. Space/f usually land on
such a step, and feedback arriving after the key press is excluded as
"episode paused". Ending the episode there stored no terminal row: failures
never bootstrapped to 0 (Q rose past 1 on 2026-10-20) and manual success
rewards were lost. Holding the last valid row back by one step lets the episode
end on it instead.
"""


from experiments.demo.episode_metadata import END_INFO_KEYS


class HeldTransitionWriter:
    def __init__(self, commit):
        self._commit = commit  # commit(obs, action, next_obs, reward, done, info, to_intvn=...)
        self._row = None

    def valid(self, obs, action, next_obs, reward, episode_end, info, to_intvn):
        """A stored (valid) transition; flushes the held one first."""
        if self._row is not None:
            self._flush(self._row)
        self._row = (obs, action, next_obs, reward, bool(episode_end), info, to_intvn)
        if episode_end:
            self._flush(self._row)
            self._row = None

    def empty_end(self, reward, terminated, info):
        """The episode ended on an empty step: end it on the held row. Returns whether one was stored."""
        if self._row is None:
            return False
        obs, action, next_obs, held_reward, _, held_info, to_intvn = self._row
        held_info = dict(held_info)
        for key in END_INFO_KEYS:
            if key in info:
                held_info[key] = info[key]
        held_info["terminal_moved_from_empty_step"] = True
        # Only true termination stops bootstrapping; a discretionary stop keeps it.
        held_info["bootstrap_mask"] = 0.0 if terminated else 1.0
        self._row = None
        self._commit(obs, action, next_obs, held_reward + reward, True, held_info, to_intvn=to_intvn)
        return True

    def flush_pending(self):
        """Save an interrupted segment's final valid row without inventing failure."""
        if self._row is None:
            return False
        obs, action, next_obs, reward, done, info, to_intvn = self._row
        info = dict(info)
        info["collection_segment_end"] = True
        info["collection_segment_reason"] = "actor_exit"
        self._flush((obs, action, next_obs, reward, done, info, to_intvn))
        self._row = None
        return True

    def _flush(self, row):
        obs, action, next_obs, reward, done, info, to_intvn = row
        self._commit(obs, action, next_obs, reward, done, info, to_intvn=to_intvn)
