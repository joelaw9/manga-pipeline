# Local stub of scipy.optimize: only what convert/site_marks.py calls.

from collections.abc import Callable
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

class NelderMeadOptions(TypedDict):
    initial_simplex: NDArray[np.float64]
    xatol: float
    fatol: float
    maxiter: int

class OptimizeResult:
    x: NDArray[np.float64]

def minimize(
    fun: Callable[[NDArray[np.float64]], float],
    x0: NDArray[np.float64],
    *,
    method: Literal["Nelder-Mead"],
    options: NelderMeadOptions,
) -> OptimizeResult: ...
