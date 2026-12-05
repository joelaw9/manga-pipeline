import os
from collections.abc import Sequence

def preload_dlls(
    cuda: bool = True,
    cudnn: bool = True,
    msvc: bool = True,
    directory: str | os.PathLike[str] | None = None,
) -> None: ...

class SessionOptions:
    intra_op_num_threads: int
    inter_op_num_threads: int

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
