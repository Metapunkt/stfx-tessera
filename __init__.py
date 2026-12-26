"""ComfyUI entry point for the STFX Tessera custom node pack.

Place this repository in ``ComfyUI/custom_nodes`` and install its Python
dependencies, including ``stfx-core``. The node category is ``STFX/Tessera``.

If the custom-node folder is itself named ``stfx_tessera``, this file is
imported under that module name. The loader below still binds the real
``stfx_tessera`` package from the subdirectory, so the node mappings and
later imports resolve to the library.

STFX follows Moyo Okediji's *Artrithmetic*. Spectre geometry follows
David Smith, Joseph Samuel Myers, Craig S. Kaplan and Chaim Goodman-Strauss
(2023), *A chiral aperiodic monotile*.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_PACKAGE_DIR = _ROOT / "stfx_tessera"
_PACKAGE_INIT = _PACKAGE_DIR / "__init__.py"


def _load_library_package() -> None:
    """Ensure ``stfx_tessera`` refers to the library package, not this entry file."""
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

    loaded = sys.modules.get("stfx_tessera")
    loaded_file = getattr(loaded, "__file__", None) if loaded is not None else None
    if loaded_file and Path(loaded_file).resolve() == _PACKAGE_INIT.resolve():
        return

    # ComfyUI may already have registered this entry module as ``stfx_tessera``.
    # Keep that module object for the mappings, and load the library beside it.
    if loaded is not None and loaded_file and Path(loaded_file).resolve() == Path(__file__).resolve():
        sys.modules.pop("stfx_tessera", None)

    spec = importlib.util.spec_from_file_location(
        "stfx_tessera",
        _PACKAGE_INIT,
        submodule_search_locations=[str(_PACKAGE_DIR)],
    )
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the stfx_tessera library package")
    module = importlib.util.module_from_spec(spec)
    sys.modules["stfx_tessera"] = module
    spec.loader.exec_module(module)


_load_library_package()

from stfx_tessera.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from stfx_tessera._artist_help import install as _install_artist_help

_install_artist_help(NODE_CLASS_MAPPINGS)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
