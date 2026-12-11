import numpy as np
from numpy.typing import NDArray

class LGBMClassifier:
    def __init__(
        self,
        *,
        objective: str,
        metric: str,
        learning_rate: float,
        num_leaves: int,
        min_child_samples: int,
        subsample: float,
        colsample_bytree: float,
        reg_alpha: float,
        reg_lambda: float,
        n_estimators: int,
        random_state: int,
        verbose: int,
        n_jobs: int,
    ) -> None: ...
    def fit(self, x: NDArray[np.float32], y: NDArray[np.int8], /) -> LGBMClassifier: ...
    def predict_proba(self, x: NDArray[np.float32], /) -> NDArray[np.float64]: ...
