# Why an export was refused (0.22): ExportError.reason is one of these.
REASONS = {
    "python_code": "it is Python code (a custom function, kernel, metric or class), which a file can't hold",
    "random": "it draws random numbers when it predicts, which no file can repeat",
    "training_only": "it has no prediction for new rows: its result exists only for the training data",
    "not_recorded": "the fitted object doesn't keep what the runtime needs",
    "unmatchable": "scikit-learn's own result depends on things the runtime can't repeat",
    "limit": "the file format or the runtime's bounds can't hold it",
    "invalid": "the model, sample or arguments aren't valid (scikit-learn itself refuses or can't run it)",
    "not_yet": "the runtime could run it, but doesn't yet",
}


class ExportError(ValueError):
    """The model can't be exported. `reason` says why, as one of REASONS's
    keys (0.22): "invalid" for a bad model, sample or argument, the others
    for what the runtime doesn't run and why."""

    reason: str

    def __init__(self, message: str, *, reason: str):
        if reason not in REASONS:
            raise ValueError(f"unknown ExportError reason {reason!r}")
        super().__init__(message)
        self.reason = reason


class UnsupportedStepError(ExportError):
    """A pipeline step has no exporter, so the app couldn't reproduce it."""

    index: int
    step_type: str

    def __init__(self, index: int, step: object):
        self.index = index
        self.step_type = type(step).__name__
        from ._steps import WONT_SUPPORT, supported_steps

        listed = WONT_SUPPORT.get(self.step_type)
        if listed is not None:
            reason, why = listed
            super().__init__(f"step {index} ({self.step_type}) is not supported by learnkit-export: {why}",
                             reason=reason)
            return
        # Not scikit-learn's (every scikit-learn class is registered or
        # listed, test_coverage.py): another library's code.
        supported = ", ".join(supported_steps()) or "none yet"
        super().__init__(
            f"step {index} ({self.step_type}) is not supported by learnkit-export; "
            f"supported steps: {supported}",
            reason="python_code",
        )
