import numpy as np
from numpy.typing import NDArray

class SparseMatrix:
    shape: tuple[int, int]

class TfidfVectorizer:
    vocabulary_: dict[str, int]
    idf_: NDArray[np.float64]
    def __init__(
        self, *, analyzer: str, ngram_range: tuple[int, int], min_df: int, sublinear_tf: bool, lowercase: bool
    ) -> None: ...
    def fit_transform(self, raw_documents: list[str], /) -> SparseMatrix: ...
    def transform(self, raw_documents: list[str], /) -> SparseMatrix: ...
