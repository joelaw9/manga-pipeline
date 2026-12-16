import numpy as np
from numpy.typing import NDArray
from sklearn.feature_extraction.text import SparseMatrix

class LogisticRegression:
    coef_: NDArray[np.float32]
    intercept_: NDArray[np.float32]
    def __init__(self, *, alpha: float, max_iter: int) -> None: ...
    def fit(self, x: NDArray[np.float32] | SparseMatrix, y: NDArray[np.int8], /) -> LogisticRegression: ...
    def predict_proba(self, x: NDArray[np.float32] | SparseMatrix, /) -> NDArray[np.float32]: ...
