"""Clamped ControlNet schedule for the Tessera conditioning channels.

Four channels are scheduled:

* seams — Spectre tile boundaries;
* narrative — semantic edges;
* polarity — the STFX ±1 field (successor to the archived artrhythmetic channel);
* micro — crackle linework.

STFX follows Moyo Okediji's *Artrithmetic*.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


def _clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def _lerp(start: float, end: float, amount: float) -> float:
    return start + (end - start) * amount


@dataclass(frozen=True)
class _Preset:
    seam_strength: Tuple[float, float]
    seam_end: Tuple[float, float]
    micro_strength: Tuple[float, float]
    micro_end: Tuple[float, float]
    narrative_strength: Tuple[float, float]
    narrative_end: Tuple[float, float]
    polarity_strength: Tuple[float, float]
    polarity_end: Tuple[float, float]


def compute_control_schedule(
    *,
    seam_visibility: str = "architectural",
    preset: str = "neutral",
    prompt_priority: float = 0.6,
    seam_start: float = 0.0,
    micro_start: float = 0.0,
) -> dict[str, float]:
    """Return a clamped schedule for seam, micro, narrative and polarity channels."""
    amount = _clamp(float(prompt_priority), 0.0, 1.0)
    preset_name = str(preset)
    if preset_name != "neutral":
        preset_amount = {
            "portrait": 0.55,
            "landscape": 0.45,
            "abstract": 0.85,
        }.get(preset_name, 0.5)
        amount = _clamp(_lerp(float(preset_amount), amount, 0.65), 0.0, 1.0)

    if str(seam_visibility) == "architectural":
        chosen = _Preset(
            seam_strength=(0.22, 0.45),
            seam_end=(0.45, 0.75),
            micro_strength=(0.05, 0.12),
            micro_end=(0.30, 0.50),
            narrative_strength=(0.15, 0.35),
            narrative_end=(0.50, 0.80),
            polarity_strength=(0.05, 0.10),
            polarity_end=(0.35, 0.60),
        )
    else:
        chosen = _Preset(
            seam_strength=(0.15, 0.35),
            seam_end=(0.40, 0.70),
            micro_strength=(0.05, 0.15),
            micro_end=(0.35, 0.55),
            narrative_strength=(0.12, 0.30),
            narrative_end=(0.50, 0.80),
            polarity_strength=(0.05, 0.12),
            polarity_end=(0.35, 0.60),
        )

    seam_strength = _clamp(_lerp(chosen.seam_strength[0], chosen.seam_strength[1], amount), 0.05, 0.70)
    micro_strength = _clamp(_lerp(chosen.micro_strength[0], chosen.micro_strength[1], amount), 0.03, 0.18)
    narrative_strength = _clamp(
        _lerp(chosen.narrative_strength[0], chosen.narrative_strength[1], amount), 0.05, 0.45
    )
    polarity_strength = _clamp(
        _lerp(chosen.polarity_strength[0], chosen.polarity_strength[1], amount), 0.03, 0.15
    )

    seam_end = _lerp(chosen.seam_end[0], chosen.seam_end[1], amount)
    micro_end = _lerp(chosen.micro_end[0], chosen.micro_end[1], amount)
    narrative_end = _lerp(chosen.narrative_end[0], chosen.narrative_end[1], amount)
    polarity_end = _lerp(chosen.polarity_end[0], chosen.polarity_end[1], amount)

    seam_start_c = _clamp(float(seam_start), 0.0, 1.0)
    micro_start_c = _clamp(float(micro_start), 0.0, 1.0)
    narrative_start = seam_start_c
    polarity_start = seam_start_c

    return {
        "seam_strength": round(float(seam_strength), 4),
        "seam_start": round(float(seam_start_c), 4),
        "seam_end": round(float(_clamp(seam_end, seam_start_c, 1.0)), 4),
        "micro_strength": round(float(micro_strength), 4),
        "micro_start": round(float(micro_start_c), 4),
        "micro_end": round(float(_clamp(micro_end, micro_start_c, 1.0)), 4),
        "narrative_strength": round(float(narrative_strength), 4),
        "narrative_start": round(float(narrative_start), 4),
        "narrative_end": round(float(_clamp(narrative_end, narrative_start, 1.0)), 4),
        "polarity_strength": round(float(polarity_strength), 4),
        "polarity_start": round(float(polarity_start), 4),
        "polarity_end": round(float(_clamp(polarity_end, polarity_start, 1.0)), 4),
    }
