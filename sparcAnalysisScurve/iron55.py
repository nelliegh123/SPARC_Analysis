"""
Fits the Fe-55 peak in the ToT spectrum of every pixel in iron55 run and plots the spectra.

To use the results in another script (arrays are indexed [col, row], NaN where there is no fit):
    from iron55 import fit_all_pixels, load_hits
    mean_tot, sigma_tot = fit_all_pixels(load_hits())
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

sys.path.append(str(Path(__file__).resolve().parent.parent / "sparcAnalysis"))  # sparc_analyzer.py and injection_chargeup.py are shared with sparcAnalysis
from sparc_analyzer import SPARCAnalyser
from chips import CHIP_NAME, IRON_FILE as DATA_FILE, PLOT_DIR, chip
from plot_style import set_style, style_axes

# DATA_FILE = Path("/home/teleuser/Stephan/sparc-analysis/data/sparc6/iron55/data_vcasb300_ireset10_vcasn300_ibias100_idb200_run_0.raw")
# DATA_FILE = Path("/home/teleuser/Stephan/data/sparc13/iron55/data_vcasb250_ireset7_vcasn300_ibias100_idb200_run_0.raw")

# The chip is chosen in chips.py
XRANGE = chip.iron_xrange
TOT_BINS = chip.iron_tot_bins
LOWER_LIMIT = chip.iron_lower_limit
MIN_HITS = 1000
FIT_FAILURES = {}  # (col, row): the step of fit_peak that failed, only used for the printout in fit_summary.py

OVERLAY_PIXELS = {(3, 3): "#e0479e", (6, 6): "#ffc000"}  # =(col, row): color (26, 26): "#2a9df4",


def gaussian(x, amplitude, mean, sigma):
    return amplitude * np.exp(-0.5 * ((x - mean) / sigma) ** 2)

def double_gaussian(x, amplitude1, mean1, sigma1, amplitude2, mean2, sigma2):
    return gaussian(x, amplitude1, mean1, sigma1) + gaussian(x, amplitude2, mean2, sigma2)


#Loads the iron55 data
def load_hits():
    analyser = SPARCAnalyser(DATA_FILE, use_cache=True)
    analyser.do_output = False
    analyser.analyze()
    return analyser.hits


#Fits the Iron55 spectra of a pixel
def fit_peak(tots, col, row):
    """Returns the fitted amplitude, mean [µs] and sigma [µs] of the Fe peak in the ToTs [µs] of one pixel"""
    counts, edges = np.histogram(tots, bins=TOT_BINS)
    centers = (edges[:-1] + edges[1:]) / 2

    peak = np.argmax(np.where(centers > LOWER_LIMIT, counts, -1))
    before_peak = (centers > LOWER_LIMIT) & (centers < centers[peak])
    valley = np.argmin(np.where(before_peak, counts, np.inf))
    start = centers[valley] if before_peak.any() else LOWER_LIMIT
    fit_range = centers >= start

    # Step 1: fit single Gaussian in region to the right of the valley (emptiest bin)
    try:
        (amplitude, mean, sigma), _ = curve_fit(gaussian, centers[fit_range], counts[fit_range], p0=(counts[peak], centers[peak], 2))
    except RuntimeError:  # The fit did not converge
        # print(f"------------First (single) Gaussian fit did not converge: pixel ({col}, {row})---------")
        FIT_FAILURES[col, row] = "first Gaussian"
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    sigma = abs(sigma)

    # # Step 2: fit the single Gaussian again within a ±1 sigma range of the first mean
    single_range = np.abs(centers - mean) < 1 * sigma
    single_centers, single_counts = centers[single_range], counts[single_range]
    try:
        (amplitude, mean, sigma), _ = curve_fit(gaussian, single_centers, single_counts, p0=(amplitude, mean, sigma), bounds=([0, mean-sigma, 0], [np.inf, mean+sigma, 2*sigma]))
    except (RuntimeError, ValueError):
        # print(f"------------2 sigma (single) Gaussian fit did not converge: pixel ({col}, {row})---------")
        FIT_FAILURES[col, row] = "second Gaussian"
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan

    #--------------------------------------------------------------------------------
    # FALL BACK TO THE SINGLE GAUSSIAN
    # Returned if the double Gaussian fails in any of the steps below: K-alpha is then this second single Gaussian,
    # and K-beta is NaN, so calibrator_scurve.py calculates C of this pixel from K-alpha only.
    single_gaussian = (amplitude, mean, sigma, np.nan, np.nan, np.nan, amplitude, mean, sigma)
    #--------------------------------------------------------------------------------

    # Step 3: fit the double Gaussian
    double_range = centers > mean - 1 * sigma
    try:
        (amplitude1, mean1, sigma1, amplitude2, mean2, sigma2), _ = curve_fit(double_gaussian, centers[double_range], counts[double_range],
        p0=(amplitude, mean, sigma, amplitude/7, 1.1*mean, sigma), bounds=([0, mean-sigma, 0, 0, mean, 0], [np.inf, mean+sigma, 2*sigma, np.inf, 1.3*mean, 2*sigma]), maxfev=10000)
    except (RuntimeError, ValueError) as error:
        print(f"Double fit failed: pixel ({col}, {row}): {error}")
        FIT_FAILURES[col, row] = "first double Gaussian"
        return single_gaussian

    #Step 4: fit double Gaussian again, not sure if this makes a difference?
    try:
        (amplitude1, mean1, sigma1, amplitude2, mean2, sigma2), _ = curve_fit(double_gaussian, centers[double_range], counts[double_range],
        p0=(amplitude1, mean1, sigma1, amplitude2, mean2, sigma2), bounds=([0, mean1-sigma1, 0, 0, mean2-sigma2, 0], [np.inf, mean1+sigma1, 2*sigma1, np.inf, mean2+sigma2, 2*sigma2]), maxfev=10000)
    except (RuntimeError, ValueError) as error:
        print(f"Double fit failed: pixel ({col}, {row}): {error}")
        FIT_FAILURES[col, row] = "second double Gaussian"
        return single_gaussian

    # Faulty fit: K-beta has more charge, so it must have a larger ToT than K-alpha. 
    if mean2 <= mean1:
        FIT_FAILURES[col, row] = "K-beta not above K-alpha"
        return single_gaussian

    # Faulty fit: K-beta / K-alpha is too far from the expected ratio
    if not chip.c_ratio_limits[0] <= mean2 / mean1 <= chip.c_ratio_limits[1]:
        FIT_FAILURES[col, row] = "ratio outside limits"
        return single_gaussian

    return amplitude1, mean1, sigma1, amplitude2, mean2, sigma2, amplitude, mean, sigma


#Fits the Iron spectra of all pixels using "fit_peak"
def fit_all_pixels(hits):
    """Returns the mean Fe-ToT and its sigma [µs] of every pixel, as arrays indexed [col, row]"""
    mean_tot1, mean_tot2 = np.full((SPARCAnalyser.NCOLS, SPARCAnalyser.NROWS), np.nan), np.full((SPARCAnalyser.NCOLS, SPARCAnalyser.NROWS), np.nan)
    sigma_tot1, sigma_tot2 = np.full((SPARCAnalyser.NCOLS, SPARCAnalyser.NROWS), np.nan), np.full((SPARCAnalyser.NCOLS, SPARCAnalyser.NROWS), np.nan)
    for (col, row), pixel_hits in hits.groupby(["column", "row"])["tot"]:
        if pixel_hits.size >= MIN_HITS:  # Too few hits to show a peak
            _, mean_tot1[col, row], sigma_tot1[col, row], _, mean_tot2[col, row], sigma_tot2[col, row], _, _, _ = fit_peak(pixel_hits.to_numpy() * 1e-3, col, row)  # ns to µs
    return mean_tot1, sigma_tot1, mean_tot2, sigma_tot2


if __name__ == "__main__":
    hits = load_hits()
    mean_tot1, sigma_tot1, mean_tot2, sigma_tot2 = fit_all_pixels(hits)
    print()
    print(f"Fitted {np.count_nonzero(~np.isnan(mean_tot1))} pixels")
    print(f"Mean Fe-ToT: median {np.nanmedian(mean_tot1):.1f} µs, spread between pixels {np.nanstd(mean_tot1):.1f} µs")


    #Plots the Iron spectra for all pixels
    #Also plots the iron spectra of a few chosen pixels, with their gaussian and double gaussian fit
    set_style()
    plt.figure("ToT distribution", figsize=(8, 6))
    plt.hist(hits["tot"] * 1e-3, bins=TOT_BINS, color="#2a9df4") 
    style_axes(plt.gca(), r"ToT [\textmu s]", "Entries")
    plt.title(f"{CHIP_NAME} iron55, all pixels", fontsize=11)
    plt.tight_layout()
    # plt.savefig(PLOT_DIR / f"{CHIP_NAME}_iron55_all_pixels.png")

    plt.figure("Overlayed ToT distribution", figsize=(8, 6))
    x = np.linspace(*XRANGE, 1000)
    for (col, row), color in OVERLAY_PIXELS.items():
        tots = hits[(hits["column"] == col) & (hits["row"] == row)]["tot"].to_numpy() * 1e-3
        plt.hist(tots, bins=TOT_BINS, color=color, alpha=0.5, label=f"Pixel ({col}, {row})")
        # Only the fit that is used: the double Gaussian, or the second single Gaussian if fit_peak fell back to it (K-beta is NaN)
        if np.isnan(mean_tot1[col, row]):
            print(f"Pixel ({col}, {row}): no fit (masked, too few hits or a failed fit)")
            continue
        amplitude1, mean1, sigma1, amplitude2, mean2, sigma2, amplitude, mean, sigma = fit_peak(tots, col, row)
        if np.isfinite(mean_tot2[col, row]):
            plt.plot(x, double_gaussian(x, amplitude1, mean1, sigma1, amplitude2, mean2, sigma2), color=color, lw=2, label=f"Double Gaussian: {mean1:.1f} ± {sigma1:.1f} µs")
        else:
            plt.plot(x, gaussian(x, amplitude, mean, sigma), color=color, lw=2, linestyle='dashed', label=f"Single Gaussian: {mean:.1f} ± {sigma:.1f} µs")
    style_axes(plt.gca(), r"ToT [\textmu s]", "Entries")
    plt.title(f"{CHIP_NAME} iron55", fontsize=11)
    plt.legend()
    plt.tight_layout()
    # plt.xlim(0, 12.5)
    # plt.savefig(PLOT_DIR / f"{CHIP_NAME}_iron55_overlay.png")
    plt.show()

    #Energy resolution
    energy_res = 2.355*sigma_tot1 / mean_tot1
    print("Mean energy resolution:", np.nanmean(mean_tot1))
    print("Median energy resolution:", np.nanmedian(mean_tot1))
    print("Mean energy resolution:", np.nanmean(sigma_tot1))
    print("Median energy resolution:", np.nanmedian(sigma_tot1))


 