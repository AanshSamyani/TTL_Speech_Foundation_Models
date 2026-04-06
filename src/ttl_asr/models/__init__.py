from .base import ASRModelWrapper
from .whisper import WhisperWrapper
from .qwen3_asr import Qwen3ASRWrapper

MODEL_REGISTRY = {
    "whisper": WhisperWrapper,
    "qwen3_asr": Qwen3ASRWrapper,
}


def build_model(config) -> ASRModelWrapper:
    cls = MODEL_REGISTRY[config.model_type]
    wrapper = cls()
    wrapper.load_model(config.model_name, config.dtype, config.device)
    return wrapper
