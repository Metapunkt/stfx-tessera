"""Monochrome, image-guided subdivision of an existing Tessera pattern field."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .carried._image import as_rgb01
from .pattern import PatternField, _cells, _marks, _pool


@dataclass(frozen=True)
class FormPrint:
    plate: np.ndarray
    grid: np.ndarray
    linework: np.ndarray


def _blur(a: np.ndarray, step: float) -> np.ndarray:
    """Low-pass a signed plane, retaining the input resolution and units."""
    h, w = a.shape
    if step <= 1:
        return a
    reduced = Image.fromarray(a).resize(
        (max(2, round(w / step)), max(2, round(h / step))), Image.Resampling.BILINEAR
    )
    return np.asarray(reduced.resize((w, h), Image.Resampling.BICUBIC))


def _light(image: Any, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    if getattr(image, "ndim", None) == 4 and image.shape[0] != 1:
        raise ValueError("Form Print expects a single image")
    rgb = as_rgb01(image)
    gray = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    if not np.isfinite(gray).all():
        raise ValueError("Expected finite image samples")
    if gray.shape != shape:
        gray = np.asarray(ImageOps.fit(Image.fromarray(gray), (w, h), Image.Resampling.BICUBIC))
    return np.sqrt(gray.clip(0, 1))


def _mean(plane: np.ndarray, r: int) -> np.ndarray:
    """Box mean with reflected borders and no image-size dependent gain."""
    integral = np.pad(plane, r, mode="reflect").cumsum(0, dtype=np.float64).cumsum(1)
    integral = np.pad(integral, ((1, 0), (1, 0)))
    k = 2 * r + 1
    return ((integral[k:, k:] - integral[:-k, k:] - integral[k:, :-k]
             + integral[:-k, :-k]) / (k * k)).astype(np.float32)


def _fit(guide: np.ndarray, r: int, *planes: np.ndarray) -> list[np.ndarray]:
    """Local linear regression, returning only the guide-correlated component."""
    mean = _mean(guide, r)
    variance = (_mean(guide**2, r) - mean**2).clip(0)
    offsets = []
    for plane in planes:
        slope = (_mean(plane * guide, r) - _mean(plane, r) * mean) / (variance + 0.0012)
        offsets.append(_mean(slope, r) * guide - _mean(slope * mean, r))
    return offsets


def _transport(field: PatternField, light: np.ndarray, follow: float) -> PatternField:
    """Fit local phase gradients to the guide while retaining the broad STFX bends."""
    if not follow:
        return field
    h, w = light.shape
    r = max(2, round(0.041 * min(h, w)))
    guide = _blur(light, 0.37 * r)
    y, x = np.indices((h, w), dtype=np.float32)
    # Retain a regular component to prevent excessively stretched cells from
    # swallowing all of a small feature.
    pitch = (np.diff(field.u, axis=1).mean() + np.diff(field.v, axis=0).mean()) / 2
    u = field.u + 0.46 * follow * ((x - w / 2) * pitch - field.u)
    v = field.v + 0.46 * follow * ((y - h / 2) * pitch - field.v)
    du, dv, dc = _fit(guide, r, u, v, field.contour)
    return replace(field, u=u + follow * du, v=v + follow * dv,
                   contour=field.contour + follow * dc)


def _line(axis: np.ndarray, width: float, divisions: float | np.ndarray = 1) -> np.ndarray:
    """Measure line width before the division count jumps at a parent seam."""
    speed = np.maximum(1e-6, np.hypot(*np.gradient(axis)) * divisions)
    phase = axis * divisions
    distance = np.abs(phase - np.rint(phase)) / speed
    return (0.5 * (width + 1) - distance).clip(0, min(1, width))


def _activity(light: np.ndarray, smooth: np.ndarray, unit: int) -> np.ndarray:
    """Estimate sustained local texture, limiting the influence of isolated edges."""
    radius = max(2, round(unit * 0.023))
    energy = np.abs(smooth - _blur(light, max(2, unit * 0.010))).clip(0, 0.013)
    offset, = _fit(smooth, radius, energy)
    energy = _mean(_mean(energy, radius), radius) + offset
    return ((energy - 0.003) / 0.0038).clip(0, 1)


def _structure(
    light: np.ndarray, smooth: np.ndarray, unit: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return figure occupancy, internal activity, flow coherence and tangent angle.

    Occupancy still separates quiet ground from the subject. Activity stays
    graded inside the subject so smoother planes and busier passages can
    adopt different densities. Coherence and angle come from a structure
    tensor whose doubled orientation is smoothed before the tangent is read.
    """
    figure = _activity(light, smooth, unit)
    radius = max(2, round(unit * 0.014))
    texture = np.abs(smooth - _blur(light, max(2, unit * 0.016))).clip(0, 0.028)
    texture = _mean(_mean(texture, radius), radius)
    span = float(np.percentile(texture, 88)) + 1e-6
    activity = (texture / span).clip(0, 1) * (0.25 + 0.75 * figure)

    scale = max(2, round(unit * 0.028))
    gy, gx = np.gradient(_blur(smooth, max(1.0, 0.4 * scale)))
    jxx, jyy, jxy = _mean(gx * gx, scale), _mean(gy * gy, scale), _mean(gx * gy, scale)
    energy = jxx + jyy
    coherence = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2) / (
        energy + float(np.percentile(energy, 42)) + 1e-8
    )
    coherence = coherence.clip(0, 1)
    angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    # Smooth the line field, not the raw angle, so opposite tangents agree.
    weight = coherence * (0.35 + 0.65 * figure)
    cosine = _blur(weight * np.cos(2.0 * angle), scale * 0.55)
    sine = _blur(weight * np.sin(2.0 * angle), scale * 0.55)
    tangent = 0.5 * np.arctan2(sine, cosine) + 0.5 * np.pi
    coherence = np.hypot(cosine, sine).clip(0, 1)
    return figure, activity.astype(np.float32), coherence.astype(np.float32), tangent.astype(np.float32)


def _median(values: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """One decision per lane, taken from its median sample rather than its mean."""
    keys = ids.ravel()
    vals = values.ravel()
    order = np.lexsort((vals, keys))
    keys, vals = keys[order], vals[order]
    cuts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1], True])
    chosen = np.zeros(int(ids.max()) + 1, dtype=np.float32)
    for start, stop in zip(cuts[:-1], cuts[1:]):
        chosen[keys[start]] = vals[start + (stop - start) // 2]
    return chosen[ids]


def _axis_align(axis: np.ndarray, tangent: np.ndarray) -> np.ndarray:
    """Absolute alignment of one grid axis with the tangent, in [0, 1]."""
    ay, ax = np.gradient(axis)
    speed = np.hypot(ax, ay).clip(1e-5)
    return np.abs((ax * np.cos(tangent) + ay * np.sin(tangent)) / speed).clip(0, 1)


def _align(u: np.ndarray, v: np.ndarray, tangent: np.ndarray) -> np.ndarray:
    """Absolute alignment of the local u-axis with the tangent, in [0, 1]."""
    return _axis_align(u, tangent)


def _broad_turn(
    smooth: np.ndarray, figure: np.ndarray, unit: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Coherence and tangent of passages wider than a single facial mark."""
    scale = max(8, round(unit * 0.078))
    gy, gx = np.gradient(_blur(smooth, max(1.0, 0.35 * scale)))
    jxx, jyy, jxy = _mean(gx * gx, scale), _mean(gy * gy, scale), _mean(gx * gy, scale)
    energy = jxx + jyy
    coherence = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2) / (
        energy + float(np.percentile(energy, 42)) + 1e-8
    )
    angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    weight = coherence.clip(0, 1) * (0.35 + 0.65 * figure)
    cosine = _blur(weight * np.cos(2.0 * angle), scale * 0.45)
    sine = _blur(weight * np.sin(2.0 * angle), scale * 0.45)
    tangent = 0.5 * np.arctan2(sine, cosine) + 0.5 * np.pi
    return np.hypot(cosine, sine).clip(0, 1).astype(np.float32), tangent.astype(np.float32)


def render_form(
    field: PatternField, image: Any, *, follow: float = 1.0,
    detail: float = 1.0, seams: float = 0.8,
) -> FormPrint:
    """Generate a print, its pure divisions and its contour ink at field resolution.

    `follow=0` fixes the geometry across subjects but still uses image tone.
    Neither `detail` nor `seams` changes the two diagnostic drawings.
    """
    if not all(0 <= x <= 1 for x in (follow, detail, seams)):
        raise ValueError("follow, detail and seams must be in [0, 1]")
    unit = min(field.u.shape)
    light = _light(image, field.u.shape)
    smooth = _blur(light, unit * 0.003)
    relief = smooth - _blur(light, unit * 0.036)
    contrast = smooth - _blur(light, unit * 0.016)
    figure, grain, coherence, tangent = _structure(light, smooth, unit)
    # Directional passages keep a flow cue for both the mesh and the marks.
    flow = follow * figure * ((coherence - 0.42) / 0.30).clip(0, 1) * (0.40 + 0.60 * grain)
    flow *= (1.0 - follow * np.abs(contrast) * 7.0).clip(0.2, 1.0)
    flow = _blur(flow, max(1.0, unit * 0.008)).clip(0, 1)
    # A shadow crease splits a panel even if its two sides fall in the same
    # coordinate interval. Its two banks must not share an average with it.
    crease = follow * (_blur(light, unit * 0.023) - _blur(light, unit * 0.005))
    shadow = crease > 0.055
    busy = follow * figure > 0.47
    warped = _transport(field, light, follow)
    u, v = warped.u, warped.v
    parents = 2 * _cells(u, v) + busy
    turn = _pool(field.coarse, parents)
    tension = _pool(field.tension, parents)
    density = follow * _pool(0.35 * figure + 0.65 * grain, parents) * 5
    nx = np.rint(1.0 + (turn > 0).astype(np.float32) + (tension > 0.52) + density)
    ny = np.rint(1.0 + (turn < 0).astype(np.float32) + (tension > 0.66) + density)
    align = _align(u, v, tangent)
    s, t = u * nx, v * ny
    children = _cells(s + (8 - nx) * np.floor(u), t + (8 - ny) * np.floor(v))
    children = 4 * children + 2 * busy.astype(np.int32) + shadow
    local = _pool(field.fine, children)
    activity = _pool(field.tension, children)
    nib = max(0.85, unit / 670)
    major = np.maximum(_line(u, 2.35 * nib), _line(v, 2.35 * nib)) * (1 - 0.78 * figure * follow)
    # Hair-scale passages take a band rhythm. The decision is constant along
    # a strip of child cells, so a kept cut is not clipped into a dash.
    broad, broad_tangent = _broad_turn(smooth, figure, unit)
    band_flow = follow * figure * ((broad - 0.34) / 0.22).clip(0, 1) * (0.30 + 0.70 * grain)
    band_flow *= ((coherence - 0.38) / 0.28).clip(0, 1)
    band_flow = _blur(band_flow, max(2.0, unit * 0.018)).clip(0, 1)
    axis_u = _axis_align(u, broad_tangent)
    axis_v = _axis_align(v, broad_tangent)
    lane_u = np.floor((u - np.floor(u)) * nx).astype(np.int32).clip(0, 15)
    lane_v = np.floor((v - np.floor(v)) * ny).astype(np.int32).clip(0, 15)
    row_id = parents * 16 + lane_v
    col_id = parents * 16 + lane_u
    row_flow, col_flow = _median(band_flow, row_id), _median(band_flow, col_id)
    row_u, row_v = _median(axis_u, row_id), _median(axis_v, row_id)
    col_u, col_v = _median(axis_u, col_id), _median(axis_v, col_id)
    row_band = (row_flow > 0.36) & (row_u >= row_v + 0.12)
    col_band = (col_flow > 0.36) & (col_v >= col_u + 0.12)
    use_row = row_band & (~col_band | (row_flow >= col_flow))
    use_col = col_band & ~use_row
    banded = (use_row | use_col).astype(np.float32)
    along_u = use_row.astype(np.float32)
    sparse_x = np.maximum(1, np.rint(nx / 3))
    sparse_y = np.maximum(1, np.rint(ny / 3))
    u_cuts = _line(u, nib, nx) * (1 - banded * along_u) + _line(u, nib, sparse_x) * banded * along_u
    v_cuts = _line(v, nib, ny) * (1 - banded * (1 - along_u)) + _line(v, nib, sparse_y) * banded * (1 - along_u)
    minor = np.maximum(u_cuts, v_cuts)
    cuts = np.maximum(major, minor * (0.75 + 0.25 * activity))
    cuts = np.maximum(cuts, banded * np.maximum(_line(u, nib), _line(v, nib)))
    # Quieter directional cells keep a mid-cut. A banded strip does not, or
    # the extra split would square the band again.
    child_flow = _median(flow, children)
    child_align = _median(align, children)
    active = ((child_flow > 0.28) & (banded < 0.5)).astype(np.float32)
    extra_u = _line(u + 0.5 / np.maximum(nx, 1), 0.9 * nib, nx) * active * (child_align < 0.5)
    extra_v = _line(v + 0.5 / np.maximum(ny, 1), 0.9 * nib, ny) * active * (child_align >= 0.5)
    cuts = np.maximum(cuts, np.maximum(extra_u, extra_v))
    # Fade through pronounced edges rather than ruling through them.
    protection = (1 - follow * np.abs(contrast) * 16).clip(0, 1)
    ridge = ((crease - 0.035) / 0.084).clip(0, 1)
    linework = np.maximum(cuts * protection, ridge)

    # Cell averages and STFX signs carry more of the value. A reduced
    # photographic residual keeps the form readable without owning the tone.
    value = _pool(smooth, children)
    tone = 0.58 * value + 0.16 * smooth + 0.30 * relief
    tone += 0.20 * local + 0.08 * turn
    tone += (1 - figure) * 0.37 * np.sin(np.pi * value)
    tone = tone.clip(0.05, 0.97)
    if detail:
        marks = replace(warped, u=3 * u, v=3 * v, contour=3 * warped.contour)
        ink = _marks(marks, local, activity)
        # Hatch along the grid axis nearer the local flow.
        along = align * _line(v, 1.15 * nib, 8) + (1.0 - align) * _line(u, 1.15 * nib, 8)
        ink = ink * (1.0 - 0.55 * flow) + along * flow * (0.42 + 0.40 * grain)
        # Darker cells take denser ink; lit planes keep quieter marks.
        pressure = (0.30 + 0.34 * grain) * protection**2
        tone += detail * pressure * ink * ((value < 0.38) - tone)
    tone *= 1 - seams * linework
    return FormPrint(tone.clip(0, 1), 1 - cuts, 1 - linework)
