"""Suite-wide settings."""
import importlib.util
import os
from collections.abc import Iterator

import pytest

# Issue #164: every exception the plugin catches must fail the suite
# instead of degrading to an unchecked result. NUMTY_DEBUG=1 makes
# `_swallowed` re-raise, which mypy reports as an INTERNAL ERROR. Set at
# import time so the in-process mypy batch and every subprocess (which
# inherit this environment) run with it. A test that needs the
# production behaviour removes the variable for its own subprocess.
os.environ["NUMTY_DEBUG"] = "1"

from tests._mypy_cache import (  # noqa: E402
    INFER_CONFIG,
    cleanup_session_dir,
    get_seed_cache,
    set_static_batch_enabled,
)

_NEEDS_INFER_SEED = False


def pytest_collection_modifyitems(session: pytest.Session, config: pytest.Config, items: list[pytest.Item]) -> None:
    global _NEEDS_INFER_SEED
    static_count = 0
    needs_infer = False
    for item in items:
        path = str(item.path)
        if path.endswith("test_static.py"):
            static_count += 1
        if "test_infer" in path or path.endswith("test_array_api.py"):
            needs_infer = True
    set_static_batch_enabled(static_count >= 30)
    _NEEDS_INFER_SEED = needs_infer


@pytest.fixture(scope="session", autouse=True)
def _infer_seed_env() -> Iterator[None]:
    if not _NEEDS_INFER_SEED:
        yield
        return
    imports = ["import numpy as np", "from numty import F64"]
    for mod, line in (
        ("jax", "import jax\nimport jax.numpy as jnp\nfrom numty.jax import F32 as _JF32"),
        ("torch", "import torch\nfrom torch import nn\nfrom numty.torch import F32 as _TF32"),
        ("mlx", "import mlx.core as mx\nimport mlx.nn as nn\nfrom numty.mlx import F32 as _MF32"),
        ("array_api_strict", "import array_api_strict"),
    ):
        if importlib.util.find_spec(mod) is not None:
            imports.append(line)
    seed = get_seed_cache("infer", imports=imports, config_text=INFER_CONFIG)
    prev = os.environ.get("NUMTY_INFER_SEED_CACHE")
    os.environ["NUMTY_INFER_SEED_CACHE"] = str(seed)
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("NUMTY_INFER_SEED_CACHE", None)
        else:
            os.environ["NUMTY_INFER_SEED_CACHE"] = prev


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    # Only the controller (or non-xdist process) removes the shared session dir.
    if not hasattr(session.config, "workerinput"):
        cleanup_session_dir()
