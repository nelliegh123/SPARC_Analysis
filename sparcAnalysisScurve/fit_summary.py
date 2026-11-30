"""
Prints how many pixels were fitted in every step of calibrator_scurve.py, and why the other pixels were not.
Every pixel is counted once per step: either as fitted, or under the first reason that fits. So the numbers of a step add up to all pixels.
"""
import numpy as np

from chips import CHIP_NAME, DATA_DIR, chip
from injection_scurve import NOISE_MARGIN
from iron55 import FIT_FAILURES, MIN_HITS
from s_curve import fit_all_pixels, load_scurves
from sparc_analyzer import SPARCAnalyser


def print_step(title, fitted, reasons, average=""):
    """fitted is True for the fitted pixels, reasons is {text: True for the pixels with this reason}, all indexed [col, row]"""
    print(f"{title}: fitted {np.count_nonzero(fitted)} of {fitted.size} pixels{average}")
    left = ~fitted
    for reason, pixels in reasons.items():
        print(f"    {np.count_nonzero(left & pixels):4d} {reason}")
        left &= ~pixels
    if left.any():
        print(f"    {np.count_nonzero(left):4d} other reason")


def print_summary(calibration, hits, mean1, mean2, C, outlier, valid):
    shape = (SPARCAnalyser.NCOLS, SPARCAnalyser.NROWS)
    masked = np.zeros(shape, dtype=bool)
    for col, row in SPARCAnalyser.masked_pixels:
        masked[col, row] = True
    print()
    print(f"==================== Summary {CHIP_NAME} ====================")

    # S-curve
    vhs, efficiency = load_scurves(DATA_DIR, chip.settings)
    thresholds, noises = fit_all_pixels(vhs, efficiency)
    thresholds[masked] = noises[masked] = np.nan
    fitted = np.isfinite(thresholds)
    n_points = np.count_nonzero(np.isfinite(efficiency), axis=0)
    highest, lowest = np.max(np.nan_to_num(efficiency, nan=-1), axis=0), np.min(np.nan_to_num(efficiency, nan=2), axis=0)
    print_step("S-curve", fitted, {"removed due to masking": masked,
                                   "missing data (fewer than 2 Vh points)": n_points < 2,
                                   "never reach 50 %": highest < 0.5,
                                   "always above 50 %": lowest > 0.5,
                                   "the S-curve fit did not converge": np.ones(shape, dtype=bool)},
               f", {np.count_nonzero(~fitted)} get the mean threshold ({np.nanmean(thresholds):.1f} mV) and the mean noise ({np.nanmean(noises):.1f} mV)")
    print()

    # ToT vs Vh
    chi2 = calibration["reduced_chi_squareds"]  # Of the ToT vs Vh fit in injection_scurve.py
    has_mean = np.isfinite(calibration["means"]) & (calibration["mean_errors"] > 0)  # [vh, col, row]
    above_cut = calibration["vhs"][:, None, None] >= calibration["vh_cuts"]
    n_points = np.count_nonzero(has_mean & above_cut, axis=0)
    fitted = np.isfinite(calibration["slopes"])
    print_step("ToT vs Vh", fitted, {"removed due to masking": masked,
                                     "no ToT points at all": ~has_mean.any(axis=0),
                                     "fewer than 5 ToT points above the cut": n_points < 5,
                                     "the ToT vs Vh fit failed": np.ones(shape, dtype=bool)},
               f", {np.count_nonzero(~fitted)} get the default fit of all pixels together")
    print(f"    Reduced chi2: mean {np.nanmean(chi2):.2f}, median {np.nanmedian(chi2):.2f}")
    print(f"    Points: {np.count_nonzero(has_mean & above_cut & fitted)} used of {has_mean.size}, {np.count_nonzero(has_mean & ~above_cut)} removed below threshold + {NOISE_MARGIN} * noise, "
          f"{np.count_nonzero(~has_mean)} without a Gaussian fit (no or too few hits, or the fit was rejected)")
    print()

    # Iron peak
    n_hits = np.zeros(shape, dtype=int)
    for (col, row), size in hits.groupby(["column", "row"]).size().items():
        n_hits[col, row] = size
    def failed(step):
        pixels = np.zeros(shape, dtype=bool)
        for (col, row), failed_step in FIT_FAILURES.items():
            pixels[col, row] = failed_step == step
        return pixels
    reasons = {"removed due to masking": masked,
               "no hits": n_hits == 0,
               f"too few hits (fewer than {MIN_HITS})": n_hits < MIN_HITS,
               "failed on the first Gaussian": failed("first Gaussian"),
               "failed on the second Gaussian": failed("second Gaussian")}
    print_step("Iron peak", np.isfinite(mean1), reasons)
    single = np.isfinite(mean1) & ~np.isfinite(mean2)  # The pixels that fall back to the single Gaussian
    print(f"    Of the fitted pixels {np.count_nonzero(np.isfinite(mean2))} use the double Gaussian and {np.count_nonzero(single)} fall back to the single Gaussian:")
    print(f"    {np.count_nonzero(single & failed('K-beta not above K-alpha')):4d} K-beta is not above K-alpha")
    print(f"    {np.count_nonzero(single & failed('ratio outside limits')):4d} K-beta / K-alpha is outside {chip.c_ratio_limits[0]} - {chip.c_ratio_limits[1]}")
    print(f"    {np.count_nonzero(single & failed('first double Gaussian')):4d} failed on the first double Gaussian")
    print(f"    {np.count_nonzero(single & failed('second double Gaussian')):4d} failed on the second double Gaussian")
    print()

    # Capacitance
    no_own_c = ~np.isfinite(C)
    reasons = {"removed due to masking": masked,
               "no ToT vs Vh fit": ~np.isfinite(calibration["slopes"]),
               "no iron peak fit": ~np.isfinite(mean1),
               "C more than 20 % from the median": outlier}
    print_step("Capacitance", ~no_own_c, reasons,
               f", {np.count_nonzero(valid & no_own_c)} get the mean C ({np.nanmean(C):.3f} e/mV) with their own ToT vs Vh fit")
    print(f"    Of the fitted pixels {np.count_nonzero(~no_own_c & ~single)} use K-alpha and K-beta (double Gaussian), and {np.count_nonzero(~no_own_c & single)} use K-alpha only (single Gaussian)")
    print(f"    C: median {np.nanmedian(C):.3f} e/mV, spread between pixels {np.nanstd(C):.3f} e/mV")
    print()

    # Final calibration
    print(f"Calibration: {np.count_nonzero(valid)} of {valid.size} pixels")
    print(f"    {np.count_nonzero(valid & ~no_own_c):4d} own ToT vs Vh fit and own C")
    print(f"    {np.count_nonzero(valid & no_own_c):4d} own ToT vs Vh fit and mean C")
    print(f"    {np.count_nonzero(~valid):4d} default fit of all pixels together, of which {np.count_nonzero(~valid & masked)} are masked")
    print("=" * (50 + len(CHIP_NAME)))
    print()
