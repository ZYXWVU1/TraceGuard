class CompilationError(ValueError):
    """The source traces cannot produce a usable compiled plan."""


class InsufficientTracesError(CompilationError):
    """There are too few successful traces for the requested task family."""


class TraceAlignmentError(CompilationError):
    """Source traces disagree on the core workflow."""
