"""Test support. Pure tests run on any Python >= 3.10; ``test_env*.py`` need Halo (Python 3.12 venv with the pinned clone on
PYTHONPATH) and are *skipped*, never stubbed, when it is absent."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "prototype"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


@pytest.fixture
def isolated_registry():
    """Same contract as Halo's tests/cpu/environments/conftest.py fixture: undo env types the test registers."""
    from halo.environments.registry import _environment_registry

    before = dict(_environment_registry)
    yield
    for name in set(_environment_registry) - set(before):
        del _environment_registry[name]
    _environment_registry.update({k: v for k, v in before.items() if _environment_registry.get(k) is not v})
