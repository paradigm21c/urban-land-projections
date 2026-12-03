"""Baseline calibration shared by ED 4 and Supplementary Tables 3 and 4."""
import numpy as np


def fit_isotonic(f: np.ndarray, o: np.ndarray):
    """Monotonic isotonic regression o ~ f, returning a callable f -> calibrated.

    Inside the fit support [f_min, f_max] the map is the isotonic fit. Outside
    it the map is continued with slope 1 (a shift), iso(f_max) + (f - f_max)
    above and iso(f_min) + (f - f_min) below, so values beyond the support
    keep their spacing; out_of_bounds="clip" would flatten them to
    iso(f_max) / iso(f_min). Inputs must be finite (sklearn rejects NaN).
    """
    from sklearn.isotonic import IsotonicRegression
    ir = IsotonicRegression(out_of_bounds="nan").fit(f, o)
    f_min, f_max = ir.X_min_, ir.X_max_
    iso_min, iso_max = ir.predict([f_min, f_max])

    def predict(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        inside = ir.predict(x)                       # NaN outside the support
        return np.where(x > f_max, iso_max + (x - f_max),
                        np.where(x < f_min, iso_min + (x - f_min), inside))

    return predict
