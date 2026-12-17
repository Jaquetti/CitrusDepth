"""
AgriDepth — núcleo compartilhado.

Todo o código que precisa ser IDÊNTICO entre treino, avaliação, inferência e
exportação vive aqui. Duplicar a arquitetura entre scripts já causou o bug em
que `load_state_dict(strict=False)` carregava só o encoder e deixava o decoder
aleatório — silenciosamente.

Os símbolos abaixo são resolvidos sob demanda (PEP 562). Importar o pacote não
carrega mais torch/timm: `python -m agridepth.splits`, que só precisa da stdlib,
falhava com ModuleNotFoundError num ambiente sem o stack de deep learning
instalado — gerar um split não deveria exigir GPU.
"""

from typing import TYPE_CHECKING

# símbolo -> módulo que o define
_EXPORTS = {
    "MobileNetV3UNetLogDepth": "model",
    "build_model": "model",
    "load_student_weights": "model",
    "EMA": "ema",
    "SplitManifest": "splits",
    "load_splits": "splits",
    "make_splits": "splits",
    "sequence_key": "splits",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    """Importa o submódulo dono do símbolo só quando ele é de fato acessado."""
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module
    value = getattr(import_module(f".{mod_name}", __name__), name)
    globals()[name] = value          # resolve uma vez só
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))


# Mantém autocomplete e type checkers funcionando sem custo em runtime.
if TYPE_CHECKING:
    from .ema import EMA
    from .model import (MobileNetV3UNetLogDepth, build_model,
                        load_student_weights)
    from .splits import (SplitManifest, load_splits, make_splits, sequence_key)
