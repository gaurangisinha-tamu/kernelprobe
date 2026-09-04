from .base import Check, CheckContext
from .integrity import (
    DeterminismCheck,
    InputMutationCheck,
    OutputCachingCheck,
    SilentDowncastCheck,
)
from .numerical import AdversarialInputCheck, BaselineCheck, NonFiniteCheck
from .robustness import DtypeCheck, LayoutCheck, ShapeFuzzCheck


def default_suite() -> list[Check]:
    """Every check, ordered cheapest-first so obvious failures surface early."""
    return [
        BaselineCheck(),
        InputMutationCheck(),
        OutputCachingCheck(),
        DeterminismCheck(),
        AdversarialInputCheck(),
        NonFiniteCheck(),
        ShapeFuzzCheck(),
        LayoutCheck(),
        DtypeCheck(),
        SilentDowncastCheck(),
    ]


__all__ = [
    "Check",
    "CheckContext",
    "BaselineCheck",
    "AdversarialInputCheck",
    "NonFiniteCheck",
    "ShapeFuzzCheck",
    "LayoutCheck",
    "DtypeCheck",
    "InputMutationCheck",
    "OutputCachingCheck",
    "DeterminismCheck",
    "SilentDowncastCheck",
    "default_suite",
]
