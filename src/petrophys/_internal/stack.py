"""Where a library warning points: the first caller outside petrophys.

A fixed ``stacklevel`` names the right line only when the caller is that many
calls up, which is seldom true behind ``pp.read`` or ``pp.interpret``; the
warning then names a line inside the library. :func:`external_stacklevel`
counts the petrophys frames instead, so a warning names the line of the
user's own code that led to it (the approach of pandas' ``find_stack_level``).
"""

from __future__ import annotations

import functools
import os
import sys

_PACKAGE_DIR = os.path.normcase(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + os.sep


@functools.lru_cache(maxsize=None)
def _in_package(filename: str) -> bool:
    return os.path.normcase(os.path.abspath(filename)).startswith(_PACKAGE_DIR)


def external_stacklevel() -> int:
    """The ``stacklevel`` of ``warnings.warn`` that names the first frame outside petrophys.

    Call it in the ``warnings.warn`` call itself:
    ``warnings.warn(message, category, stacklevel=external_stacklevel())``.
    When every frame is inside petrophys, the outermost one is named.
    """
    frame = sys._getframe(1)  # the function that issues the warning: stacklevel 1
    level = 1
    while frame.f_back is not None and _in_package(frame.f_code.co_filename):
        frame = frame.f_back
        level += 1
    return level
