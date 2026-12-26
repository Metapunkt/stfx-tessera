# STFX Tessera

**Artist Studio | Experimental preview for ComfyUI**

Build an image out of patterns. **Grow** organises a field of cells. **Print** decides what to draw inside them. Keep the field and try another cut, or let a drawing, a photograph or a handful of colour samples influence the result.

<img src="docs/gallery/midwinter.jpg" width="420" alt="Midwinter: three gold-seamed ornaments in emerald, ruby and sapphire on a midnight sky">

**Midwinter, 2026.** Three Tessera populations supplied the divisions, marks and pigment information. Spherical projection, colour treatment, ornament details and typography were composed separately. No diffusion. This illustration is not the output of a single supplied workflow.

## Make a first print

1. With ComfyUI stopped, clone this repository into `ComfyUI/custom_nodes/stfx-tessera`. Keep only one active copy of the node pack.
2. In that folder, with ComfyUI’s Python environment active, run `python -m pip install .` using Python 3.11–3.13 and Git. Start ComfyUI.
3. Drag [G5.02 First print](workflows/studio/g5/G5.02/G5.02-First-print.json) from your checkout onto the canvas and queue it. No source image, model or checkpoint is needed.
4. Look at the divisions before the ink. Change **family** from organic to coursed and run again. To keep the same geometry but change the drawing, change only **cut** on Print. Connect Save Image if you want to keep the result.

| Divisions only | Parallel cut | Colour from sampled dabs |
| --- | --- | --- |
| ![Unshaded cells](docs/gallery/divisions.png) | ![Parallel lines inside those cells](docs/gallery/print.png) | ![A river and hills built from coloured strokes](docs/gallery/dabs.png) |
| G5.02: inspect the boundaries | G5.02: same field, with ink | G5.13: separate landscape study |

## Where to go next

For workflows with images, copy the files in [input](workflows/studio/g5/input) into `ComfyUI/input`. These are editor workflows, not API prompts.

| I want to… | Open | Change first |
| --- | --- | --- |
| Compare structures | [G5.03 Families](workflows/studio/g5/G5.03/G5.03-Families.json) | Family |
| Simplify a crowded field | [G5.04 Generations](workflows/studio/g5/G5.04/G5.04-Generations.json) | Lower generations |
| Introduce hand-drawn shapes | [G5.05 Cell sheet](workflows/studio/g5/G5.05/G5.05-Cell-sheet.json) | Drawn share; outlines influence growth but are not guaranteed |
| Conceal or reveal a subject | [G5.07 Withdrawal](workflows/studio/g5/G5.07/G5.07-Withdrawal.json) | Enable pareidolia before adjusting withdrawal |
| Supply colours | [G5.13 Pigments](workflows/studio/g5/G5.13/G5.13-Pigments.json) | Replace the swatch sheet |
| Compare marks on one field | [G5.15 Cuts](workflows/studio/g5/G5.15/G5.15-Cuts.json) | Cut, then spacing |
| Explore Odù | [G5.01](workflows/studio/g5/G5.01/G5.01-ui.json) and the [illustrated guide](docs/odu/G5-Odu-Control-Guide.md) | Compare marks with the control switched off |

**Preview limitations.** Growth can be slow. Some controls only act with a connected input, and changing a value does not guarantee a visible difference. Try one change at a time. Hover over a node or socket for help, or search the [node guide](docs/Tessera-Node-Guide.md). Simpler controls and faster comparative proofs are priorities, not features promised by this preview.

**Optional diffusion.** The first print is complete without a sampler. The separate Ìbejì API example below needs Juggernaut XL v9, depth preprocessing and the specified depth ControlNet. Weights are not bundled. See [design decisions](docs/artist-preview.md) for what to compare.

## Python library and original map workflows

The standalone library also supports the earlier Spectre map pipeline. Spectre tiles supply the tessellation and STFX supplies the polarity field they carry. The map outputs below describe that pipeline, not every Studio print.

## Attribution

STFX (Seed-to-Field Expansion) follows Moyo Okediji's *Artrithmetic*. Every expansion, complement, Odù signature and address lookup is imported from `stfx_core`. This package does not reimplement that kernel.

The Spectre monotile and its nine-metatile substitution are due to David Smith, Joseph Samuel Myers, Craig S. Kaplan and Chaim Goodman-Strauss (2023), *A chiral aperiodic monotile*.

## Two studies in Tessera-guided diffusion

Both studies started from a Tessera drawing and used Juggernaut XL v9. These are the direct diffusion outputs, before any second Tessera impression.

| Portrait in wash · G3.09 C | Arcade · G3.09 F |
| --- | --- |
| [![Portrait with closed eyes in indigo, rose and gold](docs/gallery/portrait.jpeg)](docs/gallery/portrait.jpeg) | [![An arched bridge among coral trees and pale green hills](docs/gallery/landscape.jpeg)](docs/gallery/landscape.jpeg) |
| Fine strokes follow the closed eyelid and sweep past the temple. Along the neck, the same curves open into broad ribbons of indigo and rose. | The arches of an aqueduct become a winding road through a valley. Closely spaced lines trace the foreground slopes, then spread apart across the distant hills. |

## What it produces

A synthesis run builds a strictly chiral Spectre patch and writes deterministic maps, 1024×1024 by default:

- `region_id` — 24-bit packed RGB (`R << 16 | G << 8 | B`). Each Spectre tile, or each cluster, is its own region, so Terrachroma can colour the tessellation directly.
- `polarity` — a clean ±1 field, with a separate Ìbejì complement rendering.
- `seam_hard` — a 1 px boundary map.
- `seam_soft` — the same boundaries, dilated and blurred.
- `mask` — a float32 mask in `0.0–1.0`.
- a JSON sidecar recording the seed, `seed_complement_closed`, depth, tile and Mystic counts, and a lineage and polarity summary.

Tiles may be coupled to STFX in either of two ways:

- **Hierarchy coupling** maps each tile's substitution lineage to `stfx_core.cell_at_address(..., pm1=True)` in time linear in the lineage length. Coarse, fine and multi-scale polarity are available.
- **Spatial coupling** maps each tile centroid onto the expanded STFX field.

Seeds are 4×4 matrices built from `stfx_core.IFA_ODU`: a named Odù group, a custom selection of four Odù, a deterministic `from_text` hash, or a raw binary or ±1 matrix.

## Geometry

The substitution uses the nine metatiles `Gamma`, `Delta`, `Theta`, `Lambda`, `Xi`, `Pi`, `Sigma`, `Phi` and `Psi`. `Gamma` is the Mystic pair. Each level rebuilds its own placement transforms from that level's quad, seats children with the translation `T · quad[from] − tquad[to]`, and reflects the level so every tile at one depth shares a handedness. A root orientation correction then leaves every tile transform with determinant `+1`.

Boundaries may be straight `Tile(1, 1)` or the curved Spectre edges. Optional `tile_gap` shrinks each tile towards its true polygon centroid. Each tile records its substitution-tree lineage, rotation and handedness.

## Install

Python 3.11–3.13.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The editable install pulls `stfx-core` from `git+https://github.com/Metapunkt/stfx@v0.1.0`, together with NumPy and Pillow.

`torch` is optional. Core logic and the test suite run without ComfyUI. Install the ComfyUI extra when tensors are required:

```bash
pip install -e ".[comfy]"
```

### ComfyUI

1. Clone or copy this repository into `ComfyUI/custom_nodes`. The folder may be named `stfx_tessera`; the entry point loads the library package even when that folder name matches the import name.
2. Install the same dependencies into the ComfyUI Python environment, including `stfx-core`.
3. Restart ComfyUI. The nodes appear under the category `STFX/Tessera`.

The root `__init__.py` exports `NODE_CLASS_MAPPINGS` and `NODE_DISPLAY_NAME_MAPPINGS`. The same node classes can be imported from `stfx_tessera.nodes` in headless Python.

## Example workflow

`workflows/stfx_tessera_example.json` is a compact ComfyUI API workflow:

1. `TesseraSpectreMaps` builds region, polarity, seam and mask maps.
2. `TesseraCrackle` turns the soft seam map into linework and a height map.
3. `TesseraTerrachroma` colours the region map, using the polarity map so Spectre tiles govern colour as well as structure.
4. `TesseraNarrativeMaps` and `TesseraNarrativeGrade` apply an optional narrative grade.
5. `TesseraControlSchedule` emits clamped strengths for the seam, micro, narrative and polarity channels.

Load the JSON from ComfyUI's API format, or queue it with the ComfyUI prompt API.


## STFX Hierarchy, Ìbejì Conditioning & Latent Guidance

Four nodes expose STFX's recursive multi-level lineage and Spectre supertile clustering directly to ComfyUI's generative sampler:

- **`TesseraHierarchyMasks`** (`stfx_tessera/hierarchy.py`) — synthesises exact Ìbejì bipolar masks (`polarity_pos_mask` and `polarity_neg_mask`), parent-child lineage `tension_mask` (where fine polarity inverts its coarse ancestor) and `harmony_mask` (where fine and coarse agree), Spectre `supertile_seam_mask` (`group_depth` boundaries), `heteropolar_seam_mask` (strictly `+1` meeting `-1`), `coarse_polarity` visualisation, a ControlNet-ready `control_hint`, and a JSON metadata sidecar.
- **`TesseraIbejiConditioning`** (`stfx_tessera/ibeji_conditioning.py`) — native ComfyUI `CONDITIONING` regional masking for dual-prompt Ìbejì generation (`positive_pole`, `negative_pole`, optional `seam_conditioning`, and optional `tension_mask` modulation) without mutating upstream conditioning entries.
- **`TesseraLatentGuide`** (`stfx_tessera/ibeji_conditioning.py`) — native `LATENT` spatial blending and modulation (`ibeji_dual_blend`, `polarity_bias`, `tension_detail_boost`, `seam_attenuate`) supporting any channel count (4-channel SD1.5/SDXL and 16-channel Flux/SD3), with optional `noise_mask` attachment.
- **`TesseraCompose`** (`stfx_tessera/compose.py`) — optional, strictly style-neutral 2D CIE Lab frequency-separated finishing node with orthogonal `seam_profile × fill_profile` controls (`recessed_groove`, `bevel_step`, `raised_ridge`, `luminous_filament`, `capillary_rim` × `tonal_drift`, `polarity_glaze`, `directional_grain`, `planar_relief`, `soft_coalescence`).

See `workflows/stfx_tessera_ibeji_conditioning.json` for a complete native ComfyUI API workflow wiring `TesseraHierarchyMasks` → `TesseraIbejiConditioning` + `TesseraLatentGuide` → `KSampler` → optional `TesseraCompose`.
## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest
```

The suite checks polygon overlap with Shapely, curved-edge interlocking, `stfx_core` address parity, map ranges, the carried pipeline modules, and node `INPUT_TYPES` plus execution.

## Licence

MIT. See `LICENSE`.

Copyright (c) 2026/2027 Ayodele Arigbabu
