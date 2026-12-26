"""Exercise the public instrument without research scripts or proof files."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
import pytest
from stfx_tessera.monochrome import MonochromeSettings, render_monochrome
from stfx_tessera.nodes import NODE_CLASS_MAPPINGS

SMALL = MonochromeSettings(width=288, height=240)


def source():
	y, x = np.indices((240, 288))
	return np.rint(126 + 102 * np.sin(0.23 * y + 0.3 * np.sin(x / 35))).astype(np.uint8)


@pytest.mark.parametrize(
	"change",
	[
		{"mix": -1},
		{"threshold": "wrong"},
		{"width": 247},
		{"left": "unset"},
		{"mark_spacing": float("nan")},
		{"width": 1536, "height": 240},
	],
)
def test_settings(change):
	with pytest.raises(ValueError):
		replace(SMALL, **change)


@pytest.mark.parametrize(
	"image", [np.full((8, 8), np.nan), np.ones((2, 8, 8, 3)), np.ones((4, 8, 2))]
)
def test_invalid_source(image):
	with pytest.raises(ValueError):
		render_monochrome(image, SMALL)


def test_reference_and_blend_endpoints():
	a = source()

	def run(**opts):
		return render_monochrome(a, replace(SMALL, **opts)).monochrome.tobytes()

	assert run(orchestration_strength=0) == run(
		left="primary", right="rhythmic", orchestration_strength=0
	)
	assert run(mix=1) == run(left="alternating", mix=0)
	assert run(mix=0.25) == run(left="alternating", right="transitional", mix=0.75)


def test_follow_and_ink():
	a = source()
	cfg = replace(SMALL, follow=0)
	r = render_monochrome(a, cfg)
	other = render_monochrome(255 - a, cfg)
	assert r.divisions.tobytes() == other.divisions.tobytes()
	assert r.monochrome.tobytes() != other.monochrome.tobytes()
	for img in (r.occupation, r.interiors, r.monochrome):
		assert (~np.asarray(img)).sum() == r.metadata["black_pixels"]


def test_controls_and_joint_inclusion():
	r = render_monochrome(source(), SMALL)
	assert r.metadata["courses"] > 0
	plain = render_monochrome(source(), replace(SMALL, joints=False))
	assert plain.divisions.tobytes() == plain.parents.tobytes() == r.parents.tobytes()
	assert not np.any((~np.asarray(r.parents)) & np.asarray(r.divisions))
	m = render_monochrome(
		source(),
		replace(SMALL, marks="contours", rhythm="restart", parent_emphasis=0.11),
	)
	assert r.divisions.tobytes() == m.divisions.tobytes()
	assert r.monochrome.tobytes() != m.monochrome.tobytes()


def test_structure_choices_and_autonomous():
	results = [
		render_monochrome(None, replace(SMALL, structure=s))
		for s in ("organic", "faceted", "coursed", "charted")
	]
	assert len({p.parents.tobytes() for p in results}) == 4
	for result in results:
		assert result.metadata["autonomous"]
		assert abs(np.asarray(result.monochrome).mean() - 0.5) < 0.002
	bands = render_monochrome(None, replace(SMALL, cellularity=0))
	cells = render_monochrome(None, replace(SMALL, structure="charted", cellularity=1))
	assert bands.metadata["regions"] < cells.metadata["regions"]


def test_workflow():
	path = Path(__file__).parents[1] / "workflows/stfx_tessera_monochrome.json"
	graph = json.loads(path.read_text())
	node = NODE_CLASS_MAPPINGS[graph["2"]["class_type"]]()
	spec = node.INPUT_TYPES()
	args = graph["2"]["inputs"].copy()
	assert args.pop("image") == ["1", 0]
	assert args == {k: v[1]["default"] for k, v in spec["required"].items()}
	im = np.repeat(source()[None, ..., None], 3, axis=3).astype("f") / 255
	result = node.render(image=im, **dict(args, width=288, height=240))
	for i, p in enumerate(result[:-1]):
		arr = np.asarray(p)
		assert arr.shape == (1, 240, 288, 3)
		assert arr.dtype == np.float32 and set(np.unique(arr)) == {0.0, 1.0}
		assert graph[str(i + 3)]["inputs"]["images"] == ["2", i]
	assert not json.loads(result[-1])["autonomous"]


def test_visual_workflow_matches_api():
	root = Path(__file__).parents[1] / "workflows"
	graph = json.loads((root / "stfx_tessera_monochrome_ui.json").read_text())
	api = json.loads((root / "stfx_tessera_monochrome.json").read_text())
	nodes = {node["id"]: node for node in graph["nodes"]}
	spec = NODE_CLASS_MAPPINGS["TesseraMonochrome"].INPUT_TYPES()["required"]
	assert nodes[2]["widgets_values"] == [api["2"]["inputs"][k] for k in spec]
	for link, src, port, dest, socket, kind in graph["links"]:
		assert nodes[src]["outputs"][port]["type"] == kind
		assert link in nodes[src]["outputs"][port]["links"]
		inlet = nodes[dest]["inputs"][socket]
		assert inlet["link"] == link and inlet["type"] == kind
		assert api[str(dest)]["inputs"][inlet["name"]] == [str(src), port]


def test_cli(tmp_path):
	out = tmp_path / "autonomous"
	cmd = [
		sys.executable,
		"-m",
		"stfx_tessera.print_cli",
		"--width",
		"240",
		"--height",
		"240",
		"--out",
		str(out),
	]
	subprocess.run(cmd, check=True)
	assert json.loads((out / "settings.json").read_text())["autonomous"]
	assert len(list(out.glob("*.png"))) == 5
	assert Image.open(out / "monochrome.png").mode == "1"
	assert subprocess.run(cmd, capture_output=True).returncode != 0
