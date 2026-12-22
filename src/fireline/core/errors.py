"""Typed domain exceptions for THE FIRELINE.

All invalid inputs, schema mismatches, checksum failures, unsafe paths,
or infeasible assignments fail loudly using these explicit exceptions.
"""


class FirelineError(Exception):
    """Base exception for all FIRELINE domain errors."""


class GridBoundsError(FirelineError, ValueError):
    """Raised when a grid coordinate, index, or shape violates GridSpec."""


class SchemaValidationError(FirelineError, ValueError):
    """Raised when a dataset, array, or payload fails schema validation."""


class ConfigValidationError(FirelineError, ValueError):
    """Raised when a configuration file fails strict parsing or validation."""


class IntegrityError(FirelineError, ValueError):
    """Raised when a SHA-256 checksum or manifest integrity check fails."""


class PathSecurityError(FirelineError, PermissionError):
    """Raised when a path escapes its authorized base directory."""


class ModelLoadError(FirelineError, RuntimeError):
    """Raised when an external ML artifact is unsafe or fails validation."""


class ConstraintViolationError(FirelineError, ValueError):
    """Raised when a plan or action violates an explicit operational constraint."""


class InfeasibleAssignmentError(FirelineError, ValueError):
    """Raised when an assignment problem has no feasible solution."""
