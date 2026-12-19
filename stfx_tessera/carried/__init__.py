"""Pipeline modules carried forward from the archived AraTitun pack.

STFX Tessera succeeds AraTitun. These modules keep the Terrachroma,
crackle, narrative-window and control-schedule stages, with the known
range, connectivity and empty-field defects corrected.

STFX follows Moyo Okediji's *Artrithmetic*.
"""

from .control_schedule import compute_control_schedule
from .crackle import synthesise_crackle
from .narrative import apply_narrative_grade, synthesise_narrative_maps
from .terrachroma import render_terrachroma

__all__ = [
    "compute_control_schedule",
    "synthesise_crackle",
    "apply_narrative_grade",
    "synthesise_narrative_maps",
    "render_terrachroma",
]
