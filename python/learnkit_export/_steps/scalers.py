"""Scalers (cpp/Steps.cpp)."""

from ._base import _floats, _optional_floats, register


# ---------------------------------------------------------------------------
# Scalers
# ---------------------------------------------------------------------------


@register("StandardScaler")
def _standard_scaler(step):
    # transform: x = (x - mean_) / scale_; mean_ is None when with_mean=False,
    # scale_ when with_std=False.
    return {
        "type": "StandardScaler",
        "mean": _optional_floats(step.mean_ if step.with_mean else None, "StandardScaler.mean_"),
        "scale": _optional_floats(step.scale_, "StandardScaler.scale_"),
    }


@register("MinMaxScaler")
def _min_max_scaler(step):
    clip = None
    if step.clip:
        clip = [float(step.feature_range[0]), float(step.feature_range[1])]
    return {
        "type": "MinMaxScaler",
        "scale": _floats(step.scale_, "MinMaxScaler.scale_"),
        "min": _floats(step.min_, "MinMaxScaler.min_"),
        "clip": clip,
    }


@register("MaxAbsScaler")
def _max_abs_scaler(step):
    return {
        "type": "MaxAbsScaler",
        "scale": _floats(step.scale_, "MaxAbsScaler.scale_"),
        # `clip` arrived in scikit-learn 1.9.
        "clip": bool(getattr(step, "clip", False)),
    }


@register("RobustScaler")
def _robust_scaler(step):
    return {
        "type": "RobustScaler",
        "center": _optional_floats(step.center_ if step.with_centering else None, "RobustScaler.center_"),
        "scale": _optional_floats(step.scale_ if step.with_scaling else None, "RobustScaler.scale_"),
    }
