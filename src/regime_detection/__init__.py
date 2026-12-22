"""Regime detection and transition invariance — measurement instrument.

Stage one (Q0) validates the behavioral instrument. Stage two (Q1, Q2) tests
whether the resulting behavioral class has internal realizations and whether
distinct realizations are equivalent relative to the class.

The frozen specification lives in ``configs/frozen_v1.yaml`` and
``docs/FROZEN_SPEC.md``. Analysis functions in this package implement that
specification literally; thresholds are read from the config, never hard-coded
into outcomes.
"""

__version__ = "1.0.0"
