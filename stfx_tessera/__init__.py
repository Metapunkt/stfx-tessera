"""STFX Tessera: Spectre tessellation coupled to the STFX closure algebra.

STFX (Seed-to-Field Expansion) follows Moyo Okediji's *Artrithmetic*.
This package imports the canonical operators from ``stfx_core`` and does not
reimplement them.

The Spectre monotile and its nine-metatile substitution are due to
David Smith, Joseph Samuel Myers, Craig S. Kaplan and Chaim Goodman-Strauss
(2023), *A chiral aperiodic monotile*.
"""

from __future__ import annotations

__version__ = "0.1.0"

ATTRIBUTION_STFX = "Moyo Okediji, Artrithmetic."
ATTRIBUTION_SPECTRE = (
    "David Smith, Joseph Samuel Myers, Craig S. Kaplan and "
    "Chaim Goodman-Strauss (2023), A chiral aperiodic monotile."
)

__all__ = [
    "__version__",
    "ATTRIBUTION_STFX",
    "ATTRIBUTION_SPECTRE",
]
