"""Whether the code runs to reproduce a benchmark context package.

The GeoLink, GeoLink training and Danish context profiles apply
dataset-specific calculation rules within :func:`historical_benchmark`. The
COSTA profile (``costa_v2``) runs the regular calculations within
:func:`regular_package`, which keeps the calculations its package was
computed with. Outside both, the library uses its default calculation rules.

A calculation that differs from the one a delivered package was computed
with is gated on :func:`reproducing_context_package`, so that every context
profile still computes its package byte for byte.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

_HISTORICAL: ContextVar[bool] = ContextVar("petrophys_historical_benchmark", default=False)
_REGULAR_PACKAGE: ContextVar[bool] = ContextVar("petrophys_regular_package", default=False)


def reproducing_benchmark() -> bool:
    """True inside :func:`historical_benchmark`."""
    return _HISTORICAL.get()


def reproducing_context_package() -> bool:
    """True inside :func:`historical_benchmark` or :func:`regular_package`."""
    return _HISTORICAL.get() or _REGULAR_PACKAGE.get()


@contextmanager
def historical_benchmark() -> Iterator[None]:
    """Run the block with the calculations of the benchmark packages."""
    token = _HISTORICAL.set(True)
    try:
        yield
    finally:
        _HISTORICAL.reset(token)


@contextmanager
def regular_package() -> Iterator[None]:
    """Run the block with the regular calculations the COSTA (``costa_v2``) package was computed with."""
    token = _REGULAR_PACKAGE.set(True)
    try:
        yield
    finally:
        _REGULAR_PACKAGE.reset(token)
