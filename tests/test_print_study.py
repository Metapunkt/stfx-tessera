"""D5 print constraints. No model, torch, scanner or external inputs."""

import numpy as np
import pytest
from stfx_tessera._print_study import develop


def trial(tone=0.5, integrity=0.7, branch="off", paper="residual", transition=0.5):
	y, x = np.indices((144, 216))
	k = y // 72 * 3 + x // 72
	demand = np.full(k.shape, tone, float)
	result = develop(
		k,
		k // 3,
		k % 2 == 0,
		np.sin(0.03 * x),
		demand,
		9.0,
		integrity,
		branch,
		paper,
		transition,
		"taper",
	)
	ink = ~np.asarray(result[0])
	assert result[-1]["quota_error"] == 0
	assert np.array_equal(
		np.bincount(k.ravel(), ink.ravel()),
		np.rint(np.bincount(k.ravel(), demand.ravel())),
	)
	return result


@pytest.mark.parametrize("tone", [0.12, 0.5, 0.88])
def test_integrity(tone):
	a, b = trial(tone, 0), trial(tone, 1)
	assert a[0].tobytes() != b[0].tobytes()
	assert a[-1]["black"] == b[-1]["black"]


@pytest.mark.parametrize(
	"mode",
	["fork", "join", "alternating", "trace", "gather", "split path", "unite path"],
)
def test_paths(mode):
	a = trial(branch=mode)
	b = trial(branch=mode)
	assert a[-1]["junctions"] and any(a[-1]["protected"])
	assert a[0].tobytes() == b[0].tobytes()
	assert a[1].tobytes() == b[1].tobytes()


def test_contrasting_paper():
	modes = [
		"residual",
		"echo",
		"counter",
		"interlace",
		"duet",
		"channel",
		"course",
		"tempered",
	]
	assert len({trial(paper=m)[0].tobytes() for m in modes}) == len(modes)
	assert len({trial(transition=t)[0].tobytes() for t in (0, 0.5, 1)}) == 3
