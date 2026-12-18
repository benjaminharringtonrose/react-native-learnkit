class ExportError(ValueError):
    """The model can't be exported (not fitted, bad sample, ...)."""


class UnsupportedStepError(ExportError):
    """A pipeline step has no exporter, so the app couldn't reproduce it."""

    def __init__(self, index, step):
        self.index = index
        self.step_type = type(step).__name__
        from ._steps import LATER, WONT_SUPPORT, supported_steps

        reason = WONT_SUPPORT.get(self.step_type) or LATER.get(self.step_type)
        if reason is not None:
            super().__init__(f"step {index} ({self.step_type}) is not supported by learnkit-export: {reason}")
            return
        supported = ", ".join(supported_steps()) or "none yet"
        super().__init__(
            f"step {index} ({self.step_type}) is not supported by learnkit-export; "
            f"supported steps: {supported}"
        )
