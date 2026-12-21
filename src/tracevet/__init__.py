"""tracevet — Pre-flight trace linter, scrubber, harness ingester, verifier qualification, and project gate CLI."""

from .project import require_gate, run_gate

__version__ = "0.3.0"
__all__ = ["__version__", "require_gate", "run_gate"]
