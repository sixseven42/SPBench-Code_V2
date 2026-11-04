"""Safe regular NPY/NPZ arrays without implicit dtype or axis conversion."""

import numpy as np


class ArraySource:
    def __init__(self, path, *, key=None):
        self.archive = None
        self.array = None
        try:
            if key is None:
                self.array = np.load(path, mmap_mode="r", allow_pickle=False)
            else:
                self.archive = np.load(path, allow_pickle=False)
                if key not in self.archive.files:
                    raise ValueError(
                        f"NPZ key {key!r} is missing; choose from {self.archive.files}"
                    )
                self.array = self.archive[key]
            if (
                not isinstance(self.array, np.ndarray)
                or self.array.dtype.kind not in "biufc"
                or self.array.ndim not in (2, 3)
                or min(self.array.shape) == 0
            ):
                raise ValueError(
                    "Array sources require nonempty numeric [trace,time] or [gather,trace,time] arrays"
                )
            self.shape = (1, *self.array.shape) if self.array.ndim == 2 else self.array.shape
        except BaseException:
            self.close()
            raise

    def read(self, gather):
        return self.array if self.array.ndim == 2 else self.array[gather]

    def close(self):
        if self.archive is not None:
            self.archive.close()
        if isinstance(self.array, np.memmap):
            self.array._mmap.close()
