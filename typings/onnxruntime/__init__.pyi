import os
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

def preload_dlls(
    cuda: bool = True,
    cudnn: bool = True,
    msvc: bool = True,
    directory: str | os.PathLike[str] | None = None,
) -> None: ...

class NodeArg:
    name: str
    shape: Sequence[int | str | None]
    type: str

class SessionOptions:
    intra_op_num_threads: int
    inter_op_num_threads: int
    enable_cpu_mem_arena: bool

def get_available_providers() -> list[str]: ...
def set_default_logger_severity(level: int) -> None: ...

class InferenceSession:
    def __init__(
        self,
        path_or_bytes: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        sess_options: SessionOptions | None = None,
        providers: Sequence[str | tuple[str, dict[str, object]]] | None = None,
        provider_options: Sequence[dict[str, object]] | None = None,
        **kwargs: object,
    ) -> None: ...
    def get_providers(self) -> Sequence[str]: ...
    def get_inputs(self) -> list[NodeArg]: ...
    def get_outputs(self) -> list[NodeArg]: ...
    def run(
        self,
        output_names: Sequence[str] | None,
        input_feed: Mapping[str, NDArray[np.float32]],
    ) -> list[object]: ...
