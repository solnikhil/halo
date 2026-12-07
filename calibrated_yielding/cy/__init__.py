"""Calibrated Yielding (CY): procedural items, strictly proper scoring, and a Halo environment.

Everything except ``cy.env`` / ``cy.register`` is pure standard-library Python, so the generator, grader,
metrics and checks run on any box. ``cy.env`` imports Halo (``halo.environments``), which needs Python 3.12 + torch.
"""

__version__ = "0.1.0"
