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
from .monochrome_node import TesseraMonochrome
from .studio_node import STUDIO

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



class TesseraHierarchyMasks:
    """Synthesise multi-level STFX hierarchy and Spectre supertile masks."""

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
                "group_depth": ("INT", {"default": 1, "min": 0, "max": 6, "step": 1}),
                "fit_mode": (["cover", "contain"],),
                "seam_feather_px": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 32.0, "step": 0.5}),
            }
        }

    RETURN_TYPES = (
        "MASK",
        "MASK",
        "MASK",
        "MASK",
        "MASK",
        "MASK",
        "IMAGE",
        "IMAGE",
        "STRING",
        "MASK",
        "MASK",
    )
    RETURN_NAMES = (
        "polarity_pos_mask",
        "polarity_neg_mask",
        "tension_mask",
        "harmony_mask",
        "supertile_seam_mask",
        "heteropolar_seam_mask",
        "coarse_polarity",
        "control_hint",
        "metadata",
        "coarse_pos_mask",
        "coarse_neg_mask",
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
        group_depth: int,
        fit_mode: str = "cover",
        seam_feather_px: float = 0.0,
    ):
        from .hierarchy import synthesise_hierarchy_maps

        hmaps = synthesise_hierarchy_maps(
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
            group_depth=int(group_depth),
            fit_mode=str(fit_mode),
            seam_feather_px=float(seam_feather_px),
        )
        return (
            to_comfy_mask(hmaps.polarity_pos_mask),
            to_comfy_mask(hmaps.polarity_neg_mask),
            to_comfy_mask(hmaps.tension_mask),
            to_comfy_mask(hmaps.harmony_mask),
            to_comfy_mask(hmaps.supertile_seam_mask),
            to_comfy_mask(hmaps.heteropolar_seam_mask),
            to_comfy_image(hmaps.coarse_polarity),
            to_comfy_image(hmaps.control_hint),
            hmaps.metadata_json(),
            to_comfy_mask(hmaps.coarse_pos_mask),
            to_comfy_mask(hmaps.coarse_neg_mask),
        )


class TesseraIbejiConditioning:
    """Bind bipolar Ìbejì prompts to STFX polarity and seam masks."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        from .ibeji_conditioning import COND_AREA_MODES

        return {
            "required": {
                "positive_pole": ("CONDITIONING",),
                "negative_pole": ("CONDITIONING",),
                "polarity_pos_mask": ("MASK",),
                "polarity_neg_mask": ("MASK",),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01}),
                "feather_px": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 64.0, "step": 0.5}),
                "set_cond_area": (list(COND_AREA_MODES),),
            },
            "optional": {
                "seam_conditioning": ("CONDITIONING",),
                "seam_mask": ("MASK",),
                "seam_strength": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 2.0, "step": 0.01}),
                "tension_mask": ("MASK",),
                "tension_boost": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "apply"
    CATEGORY = CATEGORY

    def apply(
        self,
        positive_pole,
        negative_pole,
        polarity_pos_mask,
        polarity_neg_mask,
        strength: float,
        feather_px: float,
        set_cond_area: str,
        seam_conditioning=None,
        seam_mask=None,
        seam_strength: float = 0.75,
        tension_mask=None,
        tension_boost: float = 0.0,
    ):
        from .ibeji_conditioning import apply_ibeji_conditioning

        cond = apply_ibeji_conditioning(
            positive_pole=positive_pole,
            negative_pole=negative_pole,
            polarity_pos_mask=polarity_pos_mask,
            polarity_neg_mask=polarity_neg_mask,
            strength=float(strength),
            feather_px=float(feather_px),
            set_cond_area=str(set_cond_area),
            seam_conditioning=seam_conditioning,
            seam_mask=seam_mask,
            seam_strength=float(seam_strength),
            tension_mask=tension_mask,
            tension_boost=float(tension_boost),
        )
        return (cond,)


class TesseraLatentGuide:
    """Spatially guide or blend Ìbejì latents of any channel count."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        from .ibeji_conditioning import LATENT_GUIDE_MODES

        return {
            "required": {
                "latent_pos": ("LATENT",),
                "polarity_pos_mask": ("MASK",),
                "mode": (list(LATENT_GUIDE_MODES),),
                "strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "feather_px": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 32.0, "step": 0.5}),
            },
            "optional": {
                "latent_neg": ("LATENT",),
                "tension_mask": ("MASK",),
                "seam_mask": ("MASK",),
                "set_noise_mask": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "guide"
    CATEGORY = CATEGORY

    def guide(
        self,
        latent_pos,
        polarity_pos_mask,
        mode: str,
        strength: float,
        feather_px: float,
        latent_neg=None,
        tension_mask=None,
        seam_mask=None,
        set_noise_mask: bool = False,
    ):
        from .ibeji_conditioning import guide_latent

        out = guide_latent(
            latent_pos=latent_pos,
            polarity_pos_mask=polarity_pos_mask,
            mode=str(mode),
            strength=float(strength),
            feather_px=float(feather_px),
            latent_neg=latent_neg,
            tension_mask=tension_mask,
            seam_mask=seam_mask,
            set_noise_mask=bool(set_noise_mask),
        )
        return (out,)


class TesseraCompose:
    """Optional style-neutral 2D Lab finishing node driven by STFX maps."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        from .compose import FILL_PROFILES, SEAM_PROFILES

        return {
            "required": {
                "image": ("IMAGE",),
                "polarity": ("IMAGE",),
                "seam_soft": ("IMAGE",),
                "seam_profile": (list(SEAM_PROFILES),),
                "fill_profile": (list(FILL_PROFILES),),
                "seam_strength": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.01}),
                "fill_strength": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 1.0, "step": 0.01}),
                "detail_preserve": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "tension_mask": ("MASK",),
                "heteropolar_seam_mask": ("MASK",),
                "region_id": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "compose"
    CATEGORY = CATEGORY

    def compose(
        self,
        image,
        polarity,
        seam_soft,
        seam_profile: str,
        fill_profile: str,
        seam_strength: float,
        fill_strength: float,
        detail_preserve: float,
        tension_mask=None,
        heteropolar_seam_mask=None,
        region_id=None,
    ):
        from .compose import compose_tessera

        out = compose_tessera(
            image=image,
            polarity=polarity,
            seam_soft=seam_soft,
            seam_profile=str(seam_profile),
            fill_profile=str(fill_profile),
            seam_strength=float(seam_strength),
            fill_strength=float(fill_strength),
            detail_preserve=float(detail_preserve),
            tension_mask=tension_mask,
            heteropolar_seam_mask=heteropolar_seam_mask,
            region_id=region_id,
        )
        return (to_comfy_image(out),)


class TesseraBind:
    """Bind STFX polarity to depth surfaces for a full-frame redraw."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "depth": ("IMAGE",),
                "coarse_pos_mask": ("MASK",),
                "polarity_pos_mask": ("MASK",),
                "tension_mask": ("MASK",),
                "harmony_mask": ("MASK",),
            },
            "optional": {
                "image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("MASK", "MASK", "MASK", "MASK", "STRING")
    RETURN_NAMES = (
        "surface_pos_mask",
        "surface_neg_mask",
        "redraw_mask",
        "quiet_mask",
        "metadata",
    )
    FUNCTION = "bind"
    CATEGORY = CATEGORY

    def bind(
        self,
        depth,
        coarse_pos_mask,
        polarity_pos_mask,
        tension_mask,
        harmony_mask,
        image=None,
    ):
        import json

        from .bind import bind_stfx_to_surfaces

        bound = bind_stfx_to_surfaces(
            depth,
            coarse_pos_mask,
            polarity_pos_mask,
            tension_mask=tension_mask,
            harmony_mask=harmony_mask,
            image=image,
        )
        return (
            to_comfy_mask(bound.surface_pos_mask),
            to_comfy_mask(bound.surface_neg_mask),
            to_comfy_mask(bound.redraw_mask),
            to_comfy_mask(bound.quiet_mask),
            json.dumps(bound.metadata, ensure_ascii=False, sort_keys=True),
        )


class TesseraSampleGuide:
    """Patch a model so STFX tension and surface polarity steer the redraw."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "surface_pos_mask": ("MASK",),
                "tension_mask": ("MASK",),
                "strength": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.01}),
                "pole_mix": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "harmony_mask": ("MASK",),
                "quiet_mask": ("MASK",),
                "positive_pole": ("CONDITIONING",),
                "negative_pole": ("CONDITIONING",),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "guide"
    CATEGORY = CATEGORY

    def guide(
        self,
        model,
        surface_pos_mask,
        tension_mask,
        strength: float,
        pole_mix: float,
        harmony_mask=None,
        quiet_mask=None,
        positive_pole=None,
        negative_pole=None,
    ):
        from .sample_guide import apply_sample_guide

        patched = apply_sample_guide(
            model,
            surface_pos_mask=surface_pos_mask,
            tension_mask=tension_mask,
            harmony_mask=harmony_mask,
            quiet_mask=quiet_mask,
            positive_pole=positive_pole,
            negative_pole=negative_pole,
            strength=float(strength),
            pole_mix=float(pole_mix),
        )
        return (patched,)


class TesseraRedraw:
    """Organise or restore an image so STFX drives the redraw, not an overlay."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        from .redraw import REDRAW_MODES

        return {
            "required": {
                "image": ("IMAGE",),
                "mode": (list(REDRAW_MODES),),
                "strength": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "reference": ("IMAGE",),
                "coarse_pos_mask": ("MASK",),
                "polarity_pos_mask": ("MASK",),
                "tension_mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "redraw"
    CATEGORY = CATEGORY

    def redraw(
        self,
        image,
        mode: str,
        strength: float,
        reference=None,
        coarse_pos_mask=None,
        polarity_pos_mask=None,
        tension_mask=None,
    ):
        from .redraw import apply_redraw

        out = apply_redraw(
            image,
            mode=str(mode),
            coarse_pos_mask=coarse_pos_mask,
            polarity_pos_mask=polarity_pos_mask,
            tension_mask=tension_mask,
            reference=reference,
            strength=float(strength),
        )
        return (to_comfy_image(out),)


class TesseraPatternField:
    """Build a deterministic STFX field without a checkpoint or source image."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "width": ("INT", {"default": 1280, "min": 64, "max": 2048, "step": 8}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 2048, "step": 8}),
                "depth": ("INT", {"default": 3, "min": 2, "max": 4}),
                "root_label": (list(METATILE_LABELS), {"default": "Delta"}),
                "odu_group": ([v for k, v in ODU_GROUP_LABELS.items() if k != "custom"],),
                "text": ("STRING", {"default": "", "multiline": True}),
                "text_seed": ("INT", {"default": 0, "min": 0, "max": 0x7FFFFFFF}),
                "bands": ("FLOAT", {"default": 4.0, "min": 2.0, "max": 12.0, "step": 0.1}),
                "bend": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.5, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("TESSERA_PATTERN", "MASK", "MASK", "MASK")
    RETURN_NAMES = ("field", "coarse", "fine", "lineage_tension")
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    def generate(self, width, height, depth, root_label, odu_group, text, text_seed, bands, bend):
        from .pattern import synthesise_pattern_field

        field = synthesise_pattern_field(
            width=width, height=height, depth=depth, root_label=root_label,
            odu_group=odu_group, text=text, text_seed=text_seed, bands=bands, bend=bend,
        )
        return (
            field, to_comfy_mask(0.5 + 0.5 * field.coarse),
            to_comfy_mask(0.5 + 0.5 * field.fine), to_comfy_mask(field.tension),
        )


class TesseraFieldView:
    """Render the same field with independently variable marks and boundaries."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "field": ("TESSERA_PATTERN",),
                "detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "seams": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("monochrome",)
    FUNCTION = "render"
    CATEGORY = CATEGORY

    def render(self, field, detail: float, seams: float):
        from .pattern import render_pattern

        plate = render_pattern(field, detail=detail, seams=seams)
        return (to_comfy_image(plate[..., None].repeat(3, axis=2)),)


class TesseraFormPrint:
    """Interpret one image through the field and expose two unshaded proofs."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "field": ("TESSERA_PATTERN",),
                "image": ("IMAGE",),
                "follow": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "seams": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("monochrome", "divisions_only", "linework")
    FUNCTION = "render"
    CATEGORY = CATEGORY

    def render(self, field, image, follow: float, detail: float, seams: float):
        from .form import render_form

        result = render_form(field, image, follow=follow, detail=detail, seams=seams)
        return tuple(
            to_comfy_image(plane[..., None].repeat(3, axis=2))
            for plane in (result.plate, result.grid, result.linework)
        )


NODE_CLASS_MAPPINGS = {
	**STUDIO,
	"TesseraMonochrome": TesseraMonochrome,
    "TesseraSpectreMaps": TesseraSpectreMaps,
    "TesseraPatternField": TesseraPatternField,
    "TesseraFieldView": TesseraFieldView,
    "TesseraFormPrint": TesseraFormPrint,
    "TesseraHierarchyMasks": TesseraHierarchyMasks,
    "TesseraIbejiConditioning": TesseraIbejiConditioning,
    "TesseraLatentGuide": TesseraLatentGuide,
    "TesseraBind": TesseraBind,
    "TesseraSampleGuide": TesseraSampleGuide,
    "TesseraRedraw": TesseraRedraw,
    "TesseraCompose": TesseraCompose,
    "TesseraTerrachroma": TesseraTerrachroma,
    "TesseraCrackle": TesseraCrackle,
    "TesseraNarrativeMaps": TesseraNarrativeMaps,
    "TesseraNarrativeGrade": TesseraNarrativeGrade,
    "TesseraControlSchedule": TesseraControlSchedule,
}

NODE_DISPLAY_NAME_MAPPINGS = {
	**{k: "STFX Tessera / " + k[7:] for k in STUDIO},
	"TesseraMonochrome": "STFX Tessera / Monochrome (experimental)",
    "TesseraSpectreMaps": "STFX Tessera / Spectre Maps",
	"TesseraPatternField": "STFX Tessera / PatternField",
    "TesseraFieldView": "STFX Tessera / FieldView",
	"TesseraFormPrint": "STFX Tessera / FormPrint",
    "TesseraHierarchyMasks": "STFX Tessera / Hierarchy Masks",
    "TesseraIbejiConditioning": "STFX Tessera / Ìbejì Conditioning",
    "TesseraLatentGuide": "STFX Tessera / Latent Guide",
    "TesseraBind": "STFX Tessera / Bind",
    "TesseraSampleGuide": "STFX Tessera / Sample Guide",
    "TesseraRedraw": "STFX Tessera / Redraw",
    "TesseraCompose": "STFX Tessera / Compose",
    "TesseraTerrachroma": "STFX Tessera / Terrachroma",
    "TesseraCrackle": "STFX Tessera / Crackle",
    "TesseraNarrativeMaps": "STFX Tessera / Narrative Maps",
    "TesseraNarrativeGrade": "STFX Tessera / Narrative Grade",
    "TesseraControlSchedule": "STFX Tessera / Control Schedule",
}
