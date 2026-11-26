from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.special import lambertw


PARALYZABLE_DOMAIN_LIMIT = 1.0 / np.e
SMALL_A_THRESHOLD = 1e-12


@dataclass
class DeadTimeCorrectionResult:
    dtcf: float
    rpo_observed_cps: float
    rpt_corrected_cps: float
    recovered_activity_mbq: float
    count_loss_fraction: float
    count_loss_percent: float
    corrected_image: Optional[np.ndarray]
    warnings: list[str]


@dataclass
class DeadTimeCalibrationFit:
    method: str
    calibration_factor_cps_per_mbq: float
    tau_us: float
    calibration_factor_standard_error: float
    tau_standard_error_us: float


def wide_spectrum_response(
    xw_mbq: np.ndarray | float,
    calibration_factor_cps_per_mbq: float,
    tau_us: float,
) -> np.ndarray:
    """Evaluate Frezza Eq. 3: RWo = CF*XW*exp(-CF*XW*tau)."""
    xw = np.asarray(xw_mbq, dtype=float)
    cf = _validate_finite_positive(
        "calibration_factor_cps_per_mbq", calibration_factor_cps_per_mbq
    )
    tau_seconds = _validate_finite_positive("tau_us", tau_us) * 1e-6
    if np.any(~np.isfinite(xw)) or np.any(xw < 0.0):
        raise ValueError("xw_mbq must contain finite non-negative values")
    true_equivalent_rate = cf * xw
    return true_equivalent_rate * np.exp(-true_equivalent_rate * tau_seconds)


def _calibration_arrays(
    activity_mbq: Any, rpo_cps: Any, rwo_cps: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    activity = np.asarray(activity_mbq, dtype=float)
    rpo = np.asarray(rpo_cps, dtype=float)
    rwo = np.asarray(rwo_cps, dtype=float)
    if activity.ndim != 1 or rpo.ndim != 1 or rwo.ndim != 1:
        raise ValueError("Calibration inputs must be one-dimensional")
    if not (activity.size == rpo.size == rwo.size) or activity.size < 3:
        raise ValueError("Calibration inputs must have the same length >= 3")
    if (
        np.any(~np.isfinite(activity))
        or np.any(~np.isfinite(rpo))
        or np.any(~np.isfinite(rwo))
        or np.any(activity <= 0.0)
        or np.any(rpo <= 0.0)
        or np.any(rwo <= 0.0)
    ):
        raise ValueError("Calibration values must be finite and strictly positive")
    xw = activity * rwo / rpo
    return activity, rpo, rwo, xw


def fit_dead_time_method_a(
    activity_mbq: Any,
    rpo_cps: Any,
    rwo_cps: Any,
    low_activity_mask: Any,
) -> DeadTimeCalibrationFit:
    """Fit Method A: low-rate CF through origin, then tau with CF fixed."""
    activity, rpo, rwo, xw = _calibration_arrays(
        activity_mbq, rpo_cps, rwo_cps
    )
    mask = np.asarray(low_activity_mask, dtype=bool)
    if mask.shape != activity.shape or int(mask.sum()) < 2:
        raise ValueError("low_activity_mask must select at least two observations")
    denominator = float(np.dot(activity[mask], activity[mask]))
    cf = float(np.dot(activity[mask], rpo[mask]) / denominator)
    residuals = rpo[mask] - cf * activity[mask]
    cf_se = (
        float(
            np.sqrt(
                np.sum(residuals**2)
                / max(int(mask.sum()) - 1, 1)
                / denominator
            )
        )
        if int(mask.sum()) > 1
        else math.nan
    )
    parameters, covariance = curve_fit(
        lambda x, tau: wide_spectrum_response(x, cf, tau),
        xw,
        rwo,
        p0=(0.6,),
        bounds=(1e-9, np.inf),
        maxfev=20000,
    )
    tau = float(parameters[0])
    tau_se = float(np.sqrt(covariance[0, 0]))
    return DeadTimeCalibrationFit("method_a", cf, tau, cf_se, tau_se)


def fit_dead_time_method_b(
    activity_mbq: Any,
    rpo_cps: Any,
    rwo_cps: Any,
) -> DeadTimeCalibrationFit:
    """Fit Method B: estimate CF and tau together over the full range."""
    _activity, _rpo, rwo, xw = _calibration_arrays(
        activity_mbq, rpo_cps, rwo_cps
    )
    parameters, covariance = curve_fit(
        wide_spectrum_response,
        xw,
        rwo,
        p0=(9.36, 0.6),
        bounds=((1e-9, 1e-9), (np.inf, np.inf)),
        maxfev=20000,
    )
    cf, tau = map(float, parameters)
    standard_errors = np.sqrt(np.diag(covariance))
    return DeadTimeCalibrationFit(
        "method_b",
        cf,
        tau,
        float(standard_errors[0]),
        float(standard_errors[1]),
    )


def _validate_finite_nonnegative(name: str, value: float) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0:
        raise ValueError(f"{name} must be >= 0")
    return value


def _validate_finite_positive(name: str, value: float) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value <= 0:
        raise ValueError(f"{name} must be > 0")
    return value


def dead_time_correction_factor(
    rwo_cps: float,
    tau_us: float,
    max_calibrated_rwo_cps: float | None = None,
) -> tuple[float, list[str]]:
    """Return Frezza paralyzable dead-time correction factor.

    DTCF solves 1 = DTCF * exp(-DTCF * RWo * tau), using the principal
    Lambert W branch. RWo and tau must come from the same wide-window
    calibration definition.
    """
    warnings: list[str] = []
    rwo_cps = _validate_finite_nonnegative("rwo_cps", rwo_cps)
    tau_us = _validate_finite_positive("tau_us", tau_us)

    if max_calibrated_rwo_cps is not None:
        max_calibrated_rwo_cps = _validate_finite_positive(
            "max_calibrated_rwo_cps",
            max_calibrated_rwo_cps,
        )
        if rwo_cps > max_calibrated_rwo_cps:
            raise ValueError(
                f"rwo_cps={rwo_cps:g} exceeds max_calibrated_rwo_cps={max_calibrated_rwo_cps:g}"
            )

    tau_seconds = tau_us * 1e-6
    a = rwo_cps * tau_seconds
    if a < SMALL_A_THRESHOLD:
        return 1.0, warnings
    if a >= PARALYZABLE_DOMAIN_LIMIT:
        raise ValueError(
            "Dead-time inversion is outside the usable paralyzable-model domain: "
            f"RWo*tau={a:.6g} >= 1/e={PARALYZABLE_DOMAIN_LIMIT:.6g}"
        )

    dtcf = float((-lambertw(-a, k=0).real) / a)
    if not np.isfinite(dtcf) or dtcf < 1.0:
        raise RuntimeError(f"Invalid DTCF computed from Lambert W: {dtcf}")

    if a > 0.2:
        warnings.append(
            f"High dead-time load: RWo*tau={a:.3g}. Verify this is inside the calibrated range."
        )

    return dtcf, warnings


def correct_dead_time(
    rpo_cps: float,
    rwo_cps: float,
    tau_us: float,
    calibration_factor_cps_per_mbq: float,
    image_primary: np.ndarray | None = None,
    max_calibrated_rwo_cps: float | None = None,
) -> DeadTimeCorrectionResult:
    """Correct primary Lu-177 planar count rate using Frezza et al. DTCF.

    The DTCF is estimated from the observed wide-spectrum rate RWo, then applied
    to the observed primary rate RPo and optionally to the primary image. It does
    not directly correct RWo.
    """
    rpo_cps = _validate_finite_nonnegative("rpo_cps", rpo_cps)
    calibration_factor_cps_per_mbq = _validate_finite_positive(
        "calibration_factor_cps_per_mbq",
        calibration_factor_cps_per_mbq,
    )
    dtcf, warnings = dead_time_correction_factor(
        rwo_cps,
        tau_us,
        max_calibrated_rwo_cps=max_calibrated_rwo_cps,
    )

    corrected_image = None
    if image_primary is not None:
        image = np.asarray(image_primary, dtype=np.float64)
        if not np.all(np.isfinite(image)):
            raise ValueError("image_primary must contain only finite values")
        if np.any(image < 0):
            raise ValueError("image_primary contains negative values")
        corrected_image = image * dtcf

    rpt_corrected_cps = dtcf * rpo_cps
    recovered_activity_mbq = rpt_corrected_cps / calibration_factor_cps_per_mbq
    count_loss_fraction = 1.0 - 1.0 / dtcf

    return DeadTimeCorrectionResult(
        dtcf=dtcf,
        rpo_observed_cps=rpo_cps,
        rpt_corrected_cps=rpt_corrected_cps,
        recovered_activity_mbq=recovered_activity_mbq,
        count_loss_fraction=count_loss_fraction,
        count_loss_percent=100.0 * count_loss_fraction,
        corrected_image=corrected_image,
        warnings=warnings,
    )


def correct_dead_time_dataframe(
    data: pd.DataFrame,
    max_calibrated_rwo_cps: float | None = None,
) -> pd.DataFrame:
    """Correct multiple time points from columns timepoint, rpo_cps, rwo_cps, tau_us, CF_cps_per_MBq."""
    required_columns = {"timepoint", "rpo_cps", "rwo_cps", "tau_us", "CF_cps_per_MBq"}
    missing = required_columns - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    rows: list[dict[str, Any]] = []
    for _idx, row in data.iterrows():
        result = correct_dead_time(
            rpo_cps=row["rpo_cps"],
            rwo_cps=row["rwo_cps"],
            tau_us=row["tau_us"],
            calibration_factor_cps_per_mbq=row["CF_cps_per_MBq"],
            max_calibrated_rwo_cps=max_calibrated_rwo_cps,
        )
        rows.append(
            {
                "timepoint": row["timepoint"],
                "rpo_observed_cps": result.rpo_observed_cps,
                "rwo_cps": float(row["rwo_cps"]),
                "tau_us": float(row["tau_us"]),
                "CF_cps_per_MBq": float(row["CF_cps_per_MBq"]),
                "dtcf": result.dtcf,
                "rpt_corrected_cps": result.rpt_corrected_cps,
                "recovered_activity_mbq": result.recovered_activity_mbq,
                "count_loss_fraction": result.count_loss_fraction,
                "count_loss_percent": result.count_loss_percent,
                "warnings": "; ".join(result.warnings),
            }
        )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    example = pd.DataFrame(
        {
            "timepoint": ["D0", "D1", "D3"],
            "rpo_cps": [3301.7, 819.3, 265.1],
            "rwo_cps": [95000.0, 24000.0, 8000.0],
            "tau_us": [0.632, 0.632, 0.632],
            "CF_cps_per_MBq": [9.36, 9.36, 9.36],
        }
    )
    corrected = correct_dead_time_dataframe(example)
    print(corrected.to_string(index=False))
