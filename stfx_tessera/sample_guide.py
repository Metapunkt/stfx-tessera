"""Steer a ComfyUI sampler so STFX organises a full-frame redraw.

The UNet still paints one image. After each CFG step, optional Ìbejì pole
predictions are mixed by the surface-bound masks, so material duality
follows walls and planes. Quiet regions receive a light latent smooth.

STFX follows Moyo Okediji's *Artrithmetic*. Spectre geometry follows
David Smith, Joseph Samuel Myers, Craig S. Kaplan and Chaim Goodman-Strauss
(2023), *A chiral aperiodic monotile*.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .carried._image import as_mask01

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional ComfyUI runtime dependency.
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


def _mask_tensor(mask: Any, like: "torch.Tensor") -> "torch.Tensor":
    arr = as_mask01(mask)
    tensor = torch.from_numpy(np.ascontiguousarray(arr))[None, None, :, :]
    tensor = tensor.to(device=like.device, dtype=like.dtype)
    if tensor.shape[-2:] != like.shape[-2:]:
        tensor = F.interpolate(tensor, size=like.shape[-2:], mode="bilinear", align_corners=False)
    return tensor


def _blur_latent(samples: "torch.Tensor") -> "torch.Tensor":
    return F.avg_pool2d(samples, kernel_size=3, stride=1, padding=1)


def _control_from_cond(cond: Any) -> Any:
    if not cond:
        return None
    for item in cond:
        if isinstance(item, dict) and item.get("control") is not None:
            return item["control"]
    return None


def _prepare_runtime_cond(model: Any, raw_cond: Any, noise: "torch.Tensor", control: Any = None) -> Any:
    """Convert CLIP CONDITIONING into the processed sampler cond format."""
    import comfy.sampler_helpers
    import comfy.samplers

    converted = comfy.sampler_helpers.convert_cond(raw_cond)
    bag = {"pole": converted}
    processed = comfy.samplers.process_conds(model, noise, bag, noise.device)
    pole = processed["pole"]
    if control is None:
        return pole
    attached = []
    for item in pole:
        cloned = item.copy()
        cloned["control"] = control
        attached.append(cloned)
    return attached


def apply_sample_guide(
    model: Any,
    *,
    surface_pos_mask: Any,
    tension_mask: Any,
    harmony_mask: Optional[Any] = None,
    quiet_mask: Optional[Any] = None,
    positive_pole: Optional[Any] = None,
    negative_pole: Optional[Any] = None,
    strength: float = 0.55,
    pole_mix: float = 0.35,
) -> Any:
    """Clone ``model`` and attach an STFX post-CFG redraw guide."""
    if torch is None:
        raise RuntimeError("TesseraSampleGuide requires torch and a running ComfyUI model")

    amount = float(np.clip(float(strength), 0.0, 1.0))
    mix = float(np.clip(float(pole_mix), 0.0, 1.0))
    patched = model.clone()
    runtime_poles: dict[str, Any] = {}

    def post_cfg(args: dict[str, Any]) -> "torch.Tensor":
        denoised = args["denoised"]
        pos = _mask_tensor(surface_pos_mask, denoised)
        tension = _blur_latent(_mask_tensor(tension_mask, denoised).repeat(1, denoised.shape[1], 1, 1))[:, :1]
        quiet = (
            _mask_tensor(quiet_mask, denoised)
            if quiet_mask is not None
            else torch.zeros_like(pos)
        )

        guided = denoised
        if (
            positive_pole is not None
            and negative_pole is not None
            and mix > 0.0
            and amount > 0.0
            and "input" in args
            and "sigma" in args
        ):
            import comfy.samplers

            x = args["input"]
            sigma = args["sigma"]
            cond_scale = float(args.get("cond_scale", 1.0))
            model_options = dict(args.get("model_options", {}))
            # Pole predictions must not recurse into this same post-CFG hook.
            model_options.pop("sampler_post_cfg_function", None)
            if "pos" not in runtime_poles:
                control = _control_from_cond(args.get("cond"))
                runtime_poles["pos"] = _prepare_runtime_cond(
                    args["model"], positive_pole, x, control=control
                )
                runtime_poles["neg"] = _prepare_runtime_cond(
                    args["model"], negative_pole, x, control=control
                )
            pole_pos = comfy.samplers.calc_cond_batch(
                args["model"], [runtime_poles["pos"]], x, sigma, model_options
            )[0]
            pole_neg = comfy.samplers.calc_cond_batch(
                args["model"], [runtime_poles["neg"]], x, sigma, model_options
            )[0]
            uncond = args.get("uncond_denoised")
            if uncond is not None and cond_scale != 1.0:
                pole_pos = uncond + (pole_pos - uncond) * cond_scale
                pole_neg = uncond + (pole_neg - uncond) * cond_scale
            poles = pos * pole_pos + (1.0 - pos) * pole_neg
            architecture = torch.clamp((1.0 - quiet) * (0.55 + 0.45 * tension), 0.0, 1.0)
            guided = guided + (mix * amount) * architecture * (poles - guided)

        # Keep the scene intact. A light latent smoothing on quiet regions is
        # enough; aggressive high-frequency scaling collapsed the decode.
        if amount > 0.0:
            low = _blur_latent(guided)
            quiet_smooth = torch.clamp(0.18 * amount * quiet, 0.0, 0.25)
            guided = guided * (1.0 - quiet_smooth) + low * quiet_smooth
        return guided

    patched.set_model_sampler_post_cfg_function(post_cfg)
    return patched
