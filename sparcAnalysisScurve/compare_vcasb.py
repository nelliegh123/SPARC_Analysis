"""
Threshold and noise histograms of sparc13 with vcasb 250 and vcasb 300 on top of each other, in electrons.
Every vcasb uses its own C, from its own injection scan and its own iron55 run. calibration_scurve.csv is not used or changed.
The first run takes a few minutes, after that everything is read from sparcCache.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

import injection_scurve
import iron55
from chips import CHIP, DATA_DIR, DATA_ROOT, SPARCAnalyser
from plot_style import set_style
from s_curve import fit_all_pixels, load_scurves, plot_histogram

SETTINGS = {250: "vcasb250_ireset7_vcasn300_ibias100_idb200", 300: "vcasb300_ireset7_vcasn300_ibias100_idb200"}
IRON_RUNS = {250: 0, 300: 1}
COLORS = {250: "#e0479e", 300: "#2a78d6"}
Q_FE, Q_FE_2 = 1610, 1780  # [e], the same as in calibrator_scurve.py


def load_thresholds(settings):
    """Returns the S-curve threshold and noise [mV] of every pixel as arrays indexed [col, row], NaN for the masked pixels"""
    thresholds, noises = fit_all_pixels(*load_scurves(DATA_DIR, settings))
    for col, row in SPARCAnalyser.masked_pixels:
        thresholds[col, row] = noises[col, row] = np.nan
    return thresholds, noises


def calculate_capacitances(settings, iron_run):
    """Returns the C [e/mV] of every pixel as an array indexed [col, row], calculated like Step 1 and 2 in calibrator_scurve.py. Pixels without a C get the mean C"""
    # injection_scurve.py and iron55.py use the settings in chips.py, so they are pointed to these settings instead
    injection_scurve.SCURVE_SETTINGS = settings
    injection_scurve.CALIBRATION_CACHE = injection_scurve.CALIBRATION_CACHE.with_name(f"injection_scurve_calibration_{settings}.npz")
    iron55.DATA_FILE = DATA_ROOT / "iron55" / f"data_{settings}_run_{iron_run}.raw"

    calibration = injection_scurve.load_calibration()
    mean1, _, mean2, _ = iron55.fit_all_pixels(iron55.load_hits())
    slopes = np.full(mean1.shape, np.nan)  # [mV/e]
    for col, row in np.ndindex(mean1.shape):
        vh1 = injection_scurve.tot_to_vh(mean1[col, row], col, row, calibration)
        vh2 = injection_scurve.tot_to_vh(mean2[col, row], col, row, calibration)
        if np.isnan(mean2[col, row]):  # Only K-alpha
            slopes[col, row] = vh1 / Q_FE
        elif np.isfinite([vh1, vh2]).all() and vh2 > vh1:
            (slopes[col, row],), _ = curve_fit(lambda x, slope: slope * x, (Q_FE, Q_FE_2), (vh1, vh2))
    capacitances = 1 / slopes
    capacitances[np.abs(capacitances / np.nanmedian(capacitances) - 1) > 0.2] = np.nan
    return np.where(np.isfinite(capacitances), capacitances, np.nanmean(capacitances))


if __name__ == "__main__":
    if CHIP != "sparc13":
        raise SystemExit("Only sparc13 has scans with two vcasb values, set CHIP = 'sparc13' in chips.py")
    set_style()
    thresholds, noises = {}, {}  # vcasb: [e], indexed [col, row]
    for vcasb, settings in SETTINGS.items():
        threshold, noise = load_thresholds(settings)
        capacitances = calculate_capacitances(settings, IRON_RUNS[vcasb])
        thresholds[vcasb], noises[vcasb] = threshold * capacitances, noise * capacitances
        print(f"vcasb {vcasb}: {np.count_nonzero(np.isfinite(threshold))} pixels, C {np.mean(capacitances):.3f} e/mV, "
              f"threshold {np.nanmean(threshold):.1f} mV = {np.nanmean(thresholds[vcasb]):.1f} e, noise {np.nanmean(noise):.2f} mV = {np.nanmean(noises[vcasb]):.2f} e")
        print()

    colors = tuple(COLORS[vcasb] for vcasb in SETTINGS)
    plot_histogram({f"vcasb {vcasb}": thresholds[vcasb] for vcasb in SETTINGS}, r"Threshold $\mu$ [e$^{-}$]", "Threshold histogram vcasb", 1.5, "e$^{-}$", colors)
    plot_histogram({f"vcasb {vcasb}": noises[vcasb] for vcasb in SETTINGS}, r"Noise $\sigma$ [e$^{-}$]", "Noise histogram vcasb", 0.15, "e$^{-}$", colors)
    plt.show()
