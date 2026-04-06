from .tent import TentTTA
from .suta import SUTATTA
from .sgem import SGEMTTA
from .base import BaseTTA

TTA_REGISTRY = {
    "tent": TentTTA,
    "suta": SUTATTA,
    "sgem": SGEMTTA,
}


def build_tta(method: str, model_wrapper, config) -> BaseTTA:
    cls = TTA_REGISTRY[method]
    return cls(model_wrapper, config)
