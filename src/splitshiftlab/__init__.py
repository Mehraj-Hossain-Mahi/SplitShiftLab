"""SplitShiftLab: auditable data partitioning and distribution-shift diagnostics.

Research prototype. Not a comprehensive leakage detector.
"""

from .core import (ProtocolSpec, SplitResult, audit_split, dataset_fingerprint,
                   generate_split, shift_stress_split, evaluate_classifier)

__version__ = "0.2.0"
from .protocol_compiler import preflight_group_protocol, split_from_certificate

__all__ = [
    "preflight_group_protocol", "split_from_certificate",
    "ProtocolSpec", "SplitResult", "audit_split", "dataset_fingerprint",
    "generate_split", "shift_stress_split", "evaluate_classifier",
]
