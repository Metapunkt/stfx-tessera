"""Named Odù groups used to build 4×4 STFX seeds.

The signatures themselves live in ``stfx_core.IFA_ODU``. These tables only
name the four rows of each group. STFX follows Moyo Okediji's *Artrithmetic*.
"""

from __future__ import annotations

ODU_GROUPS: dict[str, tuple[str, ...]] = {
    "primary": ("Ogbe", "Oyeku", "Iwori", "Odi"),
    "transitional": ("Irosun", "Owonrin", "Obara", "Okanran"),
    "rhythmic": ("Ogunda", "Osa", "Ika", "Oturupon"),
    "alternating": ("Otura", "Irete", "Ose", "Ofun"),
}

ODU_GROUP_LABELS: dict[str, str] = {
    "primary": "Primary (Ogbe / Oyeku / Iwori / Odi)",
    "transitional": "Transitional (Irosun / Owonrin / Obara / Okanran)",
    "rhythmic": "Rhythmic (Ogunda / Osa / Ika / Oturupon)",
    "alternating": "Alternating (Otura / Irete / Ose / Ofun)",
    "from_text": "from_text",
    "custom": "custom",
}
