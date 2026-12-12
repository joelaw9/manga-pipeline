from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

class GroupKFold:
    def __init__(self, n_splits: int) -> None: ...
    def split(
        self, x: NDArray[np.float32], y: NDArray[np.int8], groups: NDArray[np.object_], /
    ) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]: ...
