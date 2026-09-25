"""The pretraining corpus: memory-mapped windows, their teachers, and the
batch sampler.

A corpus directory (release/corpus) holds

  windows.npy               (n_windows, regions, T) float32, the student's input
  teachers.npy              (n_recordings, regions*(regions-1)/2) float32,
                            `fcpower.objective.teacher_vector` of each recording
  window_to_recording.npy   (n_windows,) int32, row of teachers.npy per window
  recordings.json           the recording id of each teachers.npy row

Both arrays are memory-mapped, so a 26 GB corpus trains from disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

WINDOWS = "windows.npy"
TEACHERS = "teachers.npy"
WINDOW_TO_RECORDING = "window_to_recording.npy"
RECORDINGS = "recordings.json"


@dataclass
class Corpus:
    windows: np.memmap              # (n_windows, regions, T)
    teachers: np.memmap             # (n_recordings, dim)
    window_to_recording: np.ndarray  # (n_windows,)

    @property
    def n_windows(self) -> int:
        return int(self.windows.shape[0])

    @property
    def n_regions(self) -> int:
        return int(self.windows.shape[1])

    def batch(self, idx: np.ndarray):
        """(windows, teachers) tensors for the window indices `idx`."""
        idx = np.sort(idx)                      # monotone reads on the memmap
        x = torch.from_numpy(np.ascontiguousarray(self.windows[idx]))
        z = torch.from_numpy(np.ascontiguousarray(self.teachers[self.window_to_recording[idx]]))
        return x, z


def load_corpus(directory) -> Corpus:
    d = Path(directory)
    return Corpus(windows=np.load(d / WINDOWS, mmap_mode="r"),
                  teachers=np.load(d / TEACHERS, mmap_mode="r"),
                  window_to_recording=np.load(d / WINDOW_TO_RECORDING))


def distinct_recording_batches(window_to_recording, batch_size: int, steps: int, seed: int):
    """Yield `steps` index batches, each with at most one window per recording.

    Two windows of one recording share a teacher row and would duplicate a row
    of the teacher kernel. Windows are drawn from a shuffled pass over the
    corpus, reshuffled when exhausted; a window whose recording is already in
    the batch is skipped.
    """
    n = len(window_to_recording)
    rng = np.random.RandomState(seed)
    order = rng.permutation(n)
    cursor = 0
    for _ in range(steps):
        chosen, recordings_in_batch = [], set()
        tries = 0
        while len(chosen) < batch_size and tries < 20 * batch_size:
            if cursor >= n:
                order, cursor = rng.permutation(n), 0
            i = order[cursor]
            cursor += 1
            tries += 1
            r = int(window_to_recording[i])
            if r not in recordings_in_batch:
                recordings_in_batch.add(r)
                chosen.append(i)
        yield np.asarray(chosen)
