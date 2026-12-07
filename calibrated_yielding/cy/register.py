"""Registers ``calibrated_yielding`` with Halo's environment registry, then (as ``python -m cy.register <stock script args>``)
runs the stock eval script so ``--env_type calibrated_yielding`` resolves (spec §5.2 'Registration'). The factory forwards the
whole ``env_config`` so YAML ``environment_kwargs`` reach the constructor. ``cy`` must be importable on every Ray node
(PYTHONPATH), since cloudpickle ships the factory by module reference."""

from __future__ import annotations

import runpy
import sys

from halo.environments.registry import register_environment

from .env import CalibratedYieldingEnvironment

ENV_TYPE = "calibrated_yielding"


def register(override: bool = True) -> None:
    register_environment(ENV_TYPE, lambda c: CalibratedYieldingEnvironment(**c), override=override)


register()


def main(argv: list[str] | None = None) -> None:
    """``python -m cy.register scripts/environments/inference/eval_env.py --env_type calibrated_yielding ...``"""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit("usage: python -m cy.register <path/to/stock_script.py> [args...]")
    script, rest = argv[0], argv[1:]
    sys.argv = [script, *rest]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
