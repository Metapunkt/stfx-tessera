"""ComfyUI node wrappers for STFX Tessera.

The same classes run headlessly: ``INPUT_TYPES`` describes the widgets, and
each ``FUNCTION`` returns NumPy batches when torch is unavailable, or
ComfyUI tensors when torch is present.

STFX follows Moyo Okediji's *Artrithmetic*. Spectre geometry follows
David Smith, Joseph Samuel Myers, Craig S. Kaplan and Chaim Goodman-Strauss
(2023), *A chiral aperiodic monotile*.
"""

from __future__ import annotations

from typing import Any

from .carried._image import to_comfy_image, to_comfy_mask
from .carried.control_schedule import compute_control_schedule
from .carried.crackle import synthesise_crackle
from .carried.narrative import apply_narrative_grade, synthesise_narrative_maps
from .carried.terrachroma import PALETTE_NAMES, render_terrachroma
from .geometry.spectre import METATILE_LABELS
from .odu_groups import ODU_GROUP_LABELS

CATEGORY = "STFX/Tessera"


class TesseraSpectreMaps:
    """Synthesise Spectre region, polarity, seam and mask maps."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "width": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 8}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 8}),
                "depth": ("INT", {"default": 3, "min": 0, "max": 6, "step": 1}),
                "root_label": (list(METATILE_LABELS),),
                "boundary": (["Tile(1,1)", "Spectre curved"],),
                "tile_gap": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.5, "step": 0.01}),
                "odu_group": (list(ODU_GROUP_LABELS.values()),),
                "text": ("STRING", {"default": "", "multiline": True}),
                "seed": ("INT", {"default": 1337, "min": 0, "max": 0x7FFFFFFF}),
                "coupling_mode": (["hierarchy", "spatial"],),
                "polarity_scale": (["fine", "coarse", "multiscale"],),
                "group_depth": ("INT", {"default": 0, "min": 0, "max": 6, "step": 1}),
            },
            "optional": {
                "fit_mode": (["cover", "contain"],),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = (
        "region_id",
        "polarity",
        "polarity_complement",
        "seam_hard",
        "seam_soft",
        "mask",
        "metadata",
    )
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    def generate(
        self,
        width: int,
        height: int,
        depth: int,
        root_label: str,
        boundary: str,
        tile_gap: float,
        odu_group: str,
        text: str,
        seed: int,
        coupling_mode: str,
        polarity_scale: str,
        group_depth: int,
        fit_mode: str = "cover",
    ):
        # Imported here so node discovery does not require a synthesis run.
        # ``synthesise_maps`` itself imports ``stfx_core``.
        from .maps import synthesise_maps

        maps = synthesise_maps(
            width=int(width),
            height=int(height),
            depth=int(depth),
            root_label=str(root_label),
            curved=str(boundary) == "Spectre curved",
            tile_gap=float(tile_gap),
            odu_group=str(odu_group),
            text=str(text),
            text_seed=int(seed),
            coupling_mode=str(coupling_mode),
            polarity_scale=str(polarity_scale),
            group_depth=int(group_depth),
            fit_mode=str(fit_mode),
        )
        return (
            to_comfy_image(maps.region_id),
            to_comfy_image(maps.polarity),
            to_comfy_image(maps.polarity_complement),
            to_comfy_image(maps.seam_hard),
            to_comfy_image(maps.seam_soft),
            to_comfy_mask(maps.mask),
            maps.metadata_json(),
        )


class TesseraTerrachroma:
    """Colour a Spectre region_id map, optionally modulated by polarity."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "region_id_map": ("IMAGE",),
                "height_map": ("IMAGE",),
                "seed": ("INT", {"default": 1337, "min": 0, "max": 0x7FFFFFFF}),
                "palette_variant": (list(PALETTE_NAMES),),
                "palette_strength": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01}),
                "shade_strength": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 2.0, "step": 0.01}),
                "accent_probability": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.5, "step": 0.01}),
            },
            "optional": {
                "polarity": ("IMAGE",),
                "polarity_strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("surface_image",)
    FUNCTION = "render"
    CATEGORY = CATEGORY

    def render(
        self,
        region_id_map,
        height_map,
        seed: int,
        palette_variant: str,
        palette_strength: float,
        shade_strength: float,
        accent_probability: float,
        polarity=None,
        polarity_strength: float = 0.6,
    ):
        surface = render_terrachroma(
            region_id_map,
            height_map,
            seed=int(seed),
            palette_variant=str(palette_variant),
            palette_strength=float(palette_strength),
            shade_strength=float(shade_strength),
            accent_probability=float(accent_probability),
            polarity=polarity,
            polarity_strength=float(polarity_strength),
        )
        return (to_comfy_image(surface),)


class TesseraCrackle:
    """Synthesise crackle linework and a height map from a seam image."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "seam_edge_map": ("IMAGE",),
                "seed": ("INT", {"default": 1337, "min": 0, "max": 0x7FFFFFFF}),
                "density": ("FLOAT", {"default": 0.7, "min": 0.05, "max": 6.0, "step": 0.01}),
                "blur_radius": ("INT", {"default": 3, "min": 0, "max": 96, "step": 1}),
                "edge_threshold": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 0.99, "step": 0.01}),
                "line_thickness": ("INT", {"default": 2, "min": 0, "max": 12, "step": 1}),
                "seam_mode": (["avoid", "reinforce"],),
                "avoid_seams_px": ("INT", {"default": 2, "min": 0, "max": 64, "step": 1}),
                "height_contrast": ("FLOAT", {"default": 1.2, "min": 0.25, "max": 4.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("micro_line_map", "height_map")
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    def generate(
        self,
        seam_edge_map,
        seed: int,
        density: float,
        blur_radius: int,
        edge_threshold: float,
        line_thickness: int,
        seam_mode: str,
        avoid_seams_px: int,
        height_contrast: float,
    ):
        micro, height = synthesise_crackle(
            seam_edge_map,
            seed=int(seed),
            density=float(density),
            blur_radius=int(blur_radius),
            edge_threshold=float(edge_threshold),
            line_thickness=int(line_thickness),
            seam_mode=str(seam_mode),
            avoid_seams_px=int(avoid_seams_px),
            height_contrast=float(height_contrast),
        )
        return (to_comfy_image(micro), to_comfy_image(height))


class TesseraNarrativeMaps:
    """Build narrative-window byte, semantic and edge maps."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "text": ("STRING", {"default": "", "multiline": True}),
                "seed": ("INT", {"default": 1337, "min": 0, "max": 0x7FFFFFFF}),
                "width": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8}),
                "height": ("INT", {"default": 768, "min": 64, "max": 4096, "step": 8}),
                "byte_map_mode": (["scanline", "byte_grid_16x16"],),
                "semantic_layout": (["narrative_flow", "hash_scatter"],),
                "semantic_blur_radius": ("INT", {"default": 128, "min": 0, "max": 256, "step": 1}),
                "semantic_strength": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 4.0, "step": 0.05}),
                "edge_threshold": ("FLOAT", {"default": 0.22, "min": 0.01, "max": 0.99, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("byte_luma_map", "semantic_field_map", "semantic_edge_map", "metadata")
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    def generate(
        self,
        text,
        seed,
        width,
        height,
        byte_map_mode,
        semantic_layout,
        semantic_blur_radius,
        semantic_strength,
        edge_threshold,
    ):
        byte_map, semantic, edges, metadata = synthesise_narrative_maps(
            str(text),
            seed=int(seed),
            width=int(width),
            height=int(height),
            byte_map_mode=str(byte_map_mode),
            semantic_layout=str(semantic_layout),
            semantic_blur_radius=int(semantic_blur_radius),
            semantic_strength=float(semantic_strength),
            edge_threshold=float(edge_threshold),
        )
        return (
            to_comfy_image(byte_map),
            to_comfy_image(semantic),
            to_comfy_image(edges),
            metadata,
        )


class TesseraNarrativeGrade:
    """Apply a bounded narrative grade to a surface image."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "byte_luma_map": ("IMAGE",),
                "semantic_field_map": ("IMAGE",),
                "grade_mode": (["chroma_only", "luma_curve_only", "chroma+luma_bounded", "off"],),
                "strength": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01}),
                "hue_strength": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 1.0, "step": 0.01}),
                "sat_strength": ("FLOAT", {"default": 0.18, "min": 0.0, "max": 1.0, "step": 0.01}),
                "luma_strength": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01}),
                "luma_bound": ("FLOAT", {"default": 0.07, "min": 0.0, "max": 0.25, "step": 0.005}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("graded_image",)
    FUNCTION = "apply"
    CATEGORY = CATEGORY

    def apply(
        self,
        image,
        byte_luma_map,
        semantic_field_map,
        grade_mode,
        strength,
        hue_strength,
        sat_strength,
        luma_strength,
        luma_bound,
    ):
        graded = apply_narrative_grade(
            image,
            byte_luma_map,
            semantic_field_map,
            grade_mode=str(grade_mode),
            strength=float(strength),
            hue_strength=float(hue_strength),
            sat_strength=float(sat_strength),
            luma_strength=float(luma_strength),
            luma_bound=float(luma_bound),
        )
        return (to_comfy_image(graded),)


class TesseraControlSchedule:
    """Emit a clamped ControlNet schedule for the Tessera channels."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "seam_visibility": (["architectural", "structural"],),
                "preset": (["neutral", "portrait", "landscape", "abstract"],),
                "prompt_priority": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01}),
                "seam_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "micro_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = (
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "FLOAT",
        "FLOAT",
    )
    RETURN_NAMES = (
        "seam_strength",
        "seam_start",
        "seam_end",
        "micro_strength",
        "micro_start",
        "micro_end",
        "narrative_strength",
        "narrative_start",
        "narrative_end",
        "polarity_strength",
        "polarity_start",
        "polarity_end",
    )
    FUNCTION = "compute"
    CATEGORY = CATEGORY

    def compute(self, seam_visibility, preset, prompt_priority, seam_start, micro_start):
        schedule = compute_control_schedule(
            seam_visibility=str(seam_visibility),
            preset=str(preset),
            prompt_priority=float(prompt_priority),
            seam_start=float(seam_start),
            micro_start=float(micro_start),
        )
        return (
            schedule["seam_strength"],
            schedule["seam_start"],
            schedule["seam_end"],
            schedule["micro_strength"],
            schedule["micro_start"],
            schedule["micro_end"],
            schedule["narrative_strength"],
            schedule["narrative_start"],
            schedule["narrative_end"],
            schedule["polarity_strength"],
            schedule["polarity_start"],
            schedule["polarity_end"],
        )


NODE_CLASS_MAPPINGS = {
    "TesseraSpectreMaps": TesseraSpectreMaps,
    "TesseraTerrachroma": TesseraTerrachroma,
    "TesseraCrackle": TesseraCrackle,
    "TesseraNarrativeMaps": TesseraNarrativeMaps,
    "TesseraNarrativeGrade": TesseraNarrativeGrade,
    "TesseraControlSchedule": TesseraControlSchedule,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TesseraSpectreMaps": "STFX Tessera / Spectre Maps",
    "TesseraTerrachroma": "STFX Tessera / Terrachroma",
    "TesseraCrackle": "STFX Tessera / Crackle",
    "TesseraNarrativeMaps": "STFX Tessera / Narrative Maps",
    "TesseraNarrativeGrade": "STFX Tessera / Narrative Grade",
    "TesseraControlSchedule": "STFX Tessera / Control Schedule",
}
