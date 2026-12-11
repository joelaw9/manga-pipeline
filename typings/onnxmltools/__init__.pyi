from lightgbm import LGBMClassifier
from onnx import ModelProto
from onnxmltools.convert.common.data_types import FloatTensorType

def convert_lightgbm(
    model: LGBMClassifier, *, initial_types: list[tuple[str, FloatTensorType]], zipmap: bool
) -> ModelProto: ...
