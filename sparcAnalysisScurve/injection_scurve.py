"""
Like sparcAnalysis/injection.py, but the threshold of the ToT vs Vh fit is fixed to the S-curve threshold of the pixel (from scurve.py).
Fits the ToT of every active pixel in an injection scan with a Gaussian, and plots the mean ToT vs Vh.
Then fits the mean ToT vs Vh of every pixel with curved_fit, where only a, b and c are free and the threshold is the S-curve threshold.

load_calibration() returns the same dict as injection.py, with "thresholds" the S-curve thresholds [mV] (NaN where the fit failed):
    from injection_scurve import load_calibration, tot_to_vh
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb, to_rgba
from matplotlib.container import ErrorbarContainer
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
import numpy as np
from scipy.optimize import curve_fit
from tqdm import tqdm

from chips import CHIP, CHIP_NAME, DATA_DIR, PLOT_DIR, chip
from injection_chargeup import otsu_threshold, second_try_threshold
from plot_style import set_style, style_axes
from s_curve import fit_summed_s_curve, load_scurves, scurve_thresholds
from sparc_analyzer import SPARCAnalyser

ROOT = Path(__file__).resolve().parent.parent

# The chip is chosen in chips.py
lower_limit, upper_limit = chip.lower_limit, chip.upper_limit
SCURVE_SETTINGS = chip.settings

NOISE_MARGIN = 2  # Points with Vh below threshold + NOISE_MARGIN * noise (both from the S-curve of the pixel) are left out of the ToT vs Vh fit

# ----For showing a few gausuian--------
HIGHLIGHTED_PIXELS = {(3, 18): "#e0479e", (13, 22): "#ffc000"} #, (13, 18):"#93C47D"}  # (col, row): color. Was (17, 20) and (1, 1). On sparc7 (3, 18) is at the bottom of the ToT band (8th percentile at 1200 mV, threshold 86.5 mV) and (13, 22) at the top (92nd percentile, threshold 69.8 mV)
EXAMPLE_PIXEL = (10, 22)  # (col, row) An average pixel on sparc7: threshold, noise, fit parameters and ToT widths are all close to the median of all pixels
EXAMPLE_VHS = [400, 500, 600, 700]  # [mV] The Vh points of the example fits
EXAMPLE_COLORS = ["#2a9df4", "#e0479e", "#ffc000", "#1a9e3f"]  # One per Vh in EXAMPLE_VHS
SINGLE_VH = 1000  # [mV] The Vh of the plot with one ToT distribution of EXAMPLE_PIXEL
BIN_MERGE = 2  # In that plot and the plot of EXAMPLE_VHS, every BIN_MERGE bins of the fitted histogram are drawn as one wider bin, the Gaussian is scaled with it
# ----For showing a few gausuian--------

# The ToT vs Vh plot, in the style of the ToT vs injected charge plot of calibrator_scurve.py
PIXEL_MARKERS = {(3, 18): "o", (13, 22): "D"}  # The marker of each pixel in HIGHLIGHTED_PIXELS, a circle if it is not in here
HIT_BINS = 10  # The ToT histogram of every Vh point of the highlighted pixels is drawn as one dot per (non-empty) bin


#Gaussian
def gaussian(x, amplitude, mean, sigma):
    return amplitude * np.exp(-0.5 * ((x - mean) / sigma) ** 2)


#Fit used for the ToT vs Vh injection scan
def curved_fit(Vh, a, b, c, threshold):
    return a * Vh + b - (c)/(Vh - threshold + ((c)/(a*threshold + b)))


#Fits the ToT spectra twice with a Gaussian to extract the mean 
def fit_pixel(file, ax=None, chargeup_cut=None):
    """Returns the Vh, column, row, and the fitted mean, sigma and fit error on the mean of the ToT [µs] of one raw file"""
    vh, col, row = map(int, re.search(r"_vh(\d+)_c(\d+)_r(\d+)_", file.name).groups())

    # Step 1: load the data
    analyser = SPARCAnalyser(file)
    analyser.do_output = False
    analyser.config.add("double_pulsing_limit", lower_limit)
    analyser.config.add("tot_upper_limit", upper_limit) 
    analyser.analyze()
    tots = analyser.hits["tot"].to_numpy() * 1e-3

    # Step 2: Remove the injection chargeup
    all_tots = tots
    tots = tots[tots > (otsu_threshold(tots) if chargeup_cut is None else chargeup_cut)]
    if tots.size < 20:
        # if tots.size != 0:
            # print(f"-------------Too few ToTs ({tots.size}): Vh={vh}, pixel ({col}, {row})---------------")
        return vh, col, row, np.nan, np.nan, np.nan

    min_tot, max_tot, mean_tot, sigma_tot = np.min(tots), np.max(tots), np.median(tots), tots.std()
    tot_counts, tot_edges = np.histogram(tots, bins='auto')
    tot_centers = (tot_edges[:-1] + tot_edges[1:]) / 2
    gap = (max(mean_tot - 3 * abs(sigma_tot), 0., min_tot), min(mean_tot + 3 * abs(sigma_tot), max_tot))

    if tot_counts.sum() < 50:
        # print(f"-------------Too few counts to fit first Gaussian: Vh={vh}, pixel={col}, {row}-----------------")
        return vh, col, row, np.nan, np.nan, np.nan
    try:
        (amplitude, mean, sigma), _ = curve_fit(gaussian, tot_centers, tot_counts, p0=(tot_counts.max(), mean_tot, sigma_tot), bounds=([0, gap[0], 0], [np.inf, gap[1], gap[1]-gap[0]]))
    except RuntimeError:
        # print(f"-------------Rejected by the first Gaussian: Vh={vh}, pixel ({col}, {row})---------------------")
        return vh, col, row, np.nan, np.nan, np.nan

    #--Second fit----
    gap = (max(mean - 3 * abs(sigma), 0., min_tot), min(mean + 3 * abs(sigma), max_tot))
    remaining_tot = tots[(tots > gap[0]) & (tots < gap[1])]
    counts, edges = np.histogram(remaining_tot, bins='auto', range=gap)
    centers = (edges[:-1] + edges[1:]) / 2
    err = np.sqrt(np.maximum(counts, 1))

    if counts.sum() < 50:
        # print(f"-------------Too few counts to fit second Gaussian: Vh={vh}, pixel ({col}, {row})---------------------")
        return vh, col, row, np.nan, np.nan, np.nan
    try:
        (amplitude, mean, sigma), covariance = curve_fit(gaussian, centers, counts, p0=(counts.max(), mean, abs(sigma)), bounds=([0, gap[0], 0], [np.inf, gap[1], gap[1]-gap[0]]), sigma=err, absolute_sigma=True)
        # (amplitude, mean, sigma), covariance = curve_fit(gaussian, centers, counts, p0=(counts.max(), mean, abs(sigma)), bounds=([0, gap[0], 0], [np.inf, gap[1], gap[1]-gap[0]]))
    except RuntimeError:
        # print(f"-------------Rejected by the second Gaussian: Vh={vh}, pixel ({col}, {row})---------------------")
        return vh, col, row, np.nan, np.nan, np.nan

    #Removing gaussians with means too close to the edge
    if mean-sigma < np.min(edges):
            # print(f"Removing fit: Vh={vh}, pixel ({col}, {row}) since mean is too close to edge")
            return vh, col, row, np.nan, np.nan, np.nan

    #--------------------------------------------------------------------------------
    # SECOND TRY OF THE CHARGEUP CUT, see second_try_threshold in injection_chargeup.py
    # If the Gaussian is below the second cut it fitted the chargeup peak, so the fit is redone with that cut.
    # This only happens for 5 pixels on sparc13, at one Vh each. All other points are not changed.
    if chargeup_cut is None and mean < (second_cut := second_try_threshold(all_tots)):
        return fit_pixel(file, ax, second_cut)
    #--------------------------------------------------------------------------------

    if ax is not None:
        # Draw the histogram that was fitted, with the fit on top
        ax.stairs(counts, edges, fill=True, color="#2a9df4", alpha=0.6)
        fit_x = np.linspace(edges[0], edges[-1], 200)
        ax.plot(fit_x, gaussian(fit_x, amplitude, mean, sigma), color="black", lw=1.5, label=f"{mean:.2f} ± {abs(sigma):.2f} µs")
        ax.legend(fontsize=9)

    chi2_red = np.sum(((counts - gaussian(centers, amplitude, mean, sigma)) / err ) ** 2) / max(len(counts) - 3, 1)
    mean_error = np.sqrt(covariance[1, 1]) 
    return vh, col, row, mean, abs(sigma), mean_error



#Fits the ToT vs Vh injection scan of one pixel with "curved_fit", with the threshold fixed to the S-curve threshold
def fit_tot_vs_vh(vhs, tots, tot_errors, threshold):
    """Fits curved_fit with a fixed threshold [mV] to the mean ToT [µs] vs Vh [mV] of one pixel. Returns popt = (a, b, c), or None if the fit fails"""
    def fixed_threshold_fit(Vh, a, b, c):
        return curved_fit(Vh, a, b, c, threshold)
    try:
        (a0, b0), _ = curve_fit(lambda x, a, b: a*x + b, vhs, tots, sigma=tot_errors)  # Straight line as the starting point
        if a0 <= 0:  # ToT has to grow with Vh, or the fit can not be inverted
            return None
        p0 = (a0, b0, 1.0)
        bounds = ([0, -np.inf, 0], [np.inf, np.inf, np.inf])
        popt, _ = curve_fit(fixed_threshold_fit, vhs, tots, sigma=tot_errors, absolute_sigma=True, p0=p0, bounds=bounds, maxfev=10000)
    except (RuntimeError, ValueError):
        return None
    return popt

#Calls "fit_tot_vs_vh" for all pixels
def fit_all_pixels(vhs, means, mean_errors, scurve, vh_cuts):
    """Returns the curved_fit parameters a = slope [µs/mV], b = intercept [µs], c [µs*mV], threshold [mV] and the reduced chi2 of the ToT vs Vh fit of every pixel,
    as arrays indexed [col, row], NaN where there is no fit. The threshold is not fitted, it is the S-curve threshold scurve[col, row]."""
    slopes = np.full(means.shape[1:], np.nan)
    intercepts = np.full(means.shape[1:], np.nan)
    cs = np.full(means.shape[1:], np.nan)
    thresholds = np.full(means.shape[1:], np.nan)
    reduced_chi_squareds = np.full(means.shape[1:], np.nan)

    removed_list = []
    for col, row in np.ndindex(means.shape[1:]):
        pixel_means = means[:, col, row]
        pixel_mean_errors = mean_errors[:, col, row]

        valid = np.isfinite(pixel_means) & np.isfinite(pixel_mean_errors) & (pixel_mean_errors > 0)
        too_close = vhs < vh_cuts[col, row]  # Too close to (or below) the threshold
        removed_list.append(valid & too_close)
        valid &= ~too_close

        if valid.sum() < 5:  # Too few points to have any degrees of freedom
            print("Less than 5 data points for the Vh fit")
            continue
        popt = fit_tot_vs_vh(vhs[valid], pixel_means[valid], pixel_mean_errors[valid], scurve[col, row])
        if popt is None:
            continue

        slopes[col, row], intercepts[col, row], cs[col, row] = popt
        thresholds[col, row] = scurve[col, row]
        reduced_chi_squareds[col, row] = np.sum(((pixel_means[valid] - curved_fit(vhs[valid], *popt, scurve[col, row])) / pixel_mean_errors[valid]) ** 2) / (valid.sum() - len(popt))


        residuals = pixel_means[valid] - curved_fit(
            vhs[valid], *popt, scurve[col, row]
        )

        normalised_residuals = residuals / pixel_mean_errors[valid]
        # print(f"\nPixel ({col}, {row})")
        # print(f"Mean error: {np.mean(pixel_mean_errors[valid]):.5f}")
        # print(f"RMS residual: {np.sqrt(np.mean(residuals**2)):.5f}")
        # print(f"Reduced chi2: {reduced_chi_squareds[col, row]:.2f}")
        # print("Normalised residuals:", normalised_residuals)

    print("Removing", np.sum(removed_list), "points that are smaller than threshold+", NOISE_MARGIN, " sigma*noise")
    return slopes, intercepts, cs, thresholds, reduced_chi_squareds


#Fits the ToT vs Vh of all pixels together, this is the default for the pixels without their own fit
def fit_default(calibration):
    """Returns the curved_fit parameters (a, b, c, threshold) of one fit to the ToT points of all pixels, with the threshold fixed to the one of the summed S-curve"""
    vhs, means, mean_errors = calibration["vhs"], calibration["means"], calibration["mean_errors"]
    threshold, noise = fit_summed_s_curve(*load_scurves(DATA_DIR, settings=SCURVE_SETTINGS))  # All injections of all pixels together
    cuts = np.maximum(calibration["vh_cuts"], threshold + NOISE_MARGIN * noise)  # The cut of the pixel and the cut of the summed S-curve

    all_vhs = np.broadcast_to(vhs[:, None, None], means.shape)  # The Vh of every point, indexed [vh, col, row]
    valid = np.isfinite(means) & np.isfinite(mean_errors) & (mean_errors > 0) & (all_vhs >= cuts)
    popt = fit_tot_vs_vh(all_vhs[valid], means[valid], mean_errors[valid], threshold)
    if popt is None:
        raise ValueError("The default ToT vs Vh fit of all pixels together failed")
    return np.array([*popt, threshold])


#Calls all the above functions, in order to fit the ToT vs Vh
def calibrate():
    files = sorted(DATA_DIR.glob(f"data_{SCURVE_SETTINGS}_vh*.raw"))  # Only the scan with these settings, the folder also has scans with other settings
    with ProcessPoolExecutor() as pool:
        results = list(tqdm(pool.map(fit_pixel, files, chunksize=16), total=len(files), colour="#e0479e"))
    vh, col, row, mean, sigma, mean_error = np.array(results).T

    vhs = np.unique(vh)
    means = np.full((len(vhs), SPARCAnalyser.NCOLS, SPARCAnalyser.NROWS), np.nan)  # [vh, col, row]
    means[np.searchsorted(vhs, vh), col.astype(int), row.astype(int)] = mean

    sigmas = np.full_like(means, np.nan)  # [vh, col, row]
    sigmas[np.searchsorted(vhs, vh), col.astype(int), row.astype(int)] = sigma

    mean_errors = np.full_like(means, np.nan)  # [vh, col, row]
    mean_errors[np.searchsorted(vhs, vh), col.astype(int), row.astype(int)] = mean_error

    # The S-curve threshold of every pixel, indexed [col, row]
    scurve, noises = scurve_thresholds(DATA_DIR, settings=SCURVE_SETTINGS)
    vh_cuts = scurve + NOISE_MARGIN * noises  # [mV] The lowest Vh used in the fit of every pixel

    # Fit the mean ToT vs Vh of every pixel with curved_fit and the S-curve threshold
    slopes, intercepts, cs, thresholds, reduced_chi_squareds = fit_all_pixels(vhs, means, mean_errors, scurve, vh_cuts)
    return {"vhs": vhs, "means": means, "sigmas": sigmas, "mean_errors": mean_errors,
            "slopes": slopes, "intercepts": intercepts, "cs": cs, "thresholds": thresholds,
            "reduced_chi_squareds": reduced_chi_squareds, "vh_cuts": vh_cuts, "noise_margin": NOISE_MARGIN}


#Loads a cache so we dont have to recompute every time
CALIBRATION_CACHE = ROOT / "sparcCache" / CHIP / f"injection_scurve_calibration_{SCURVE_SETTINGS}.npz"
def load_calibration(recompute=False):
    """Returns the same dict as calibrate(), but saves it to CALIBRATION_CACHE the first time and reads it from there after that.
    Use recompute=True (or delete the file) after changing the data, the fits or the S-curves."""
    if CALIBRATION_CACHE.exists() and not recompute:
        print(f"Loading the S-curve threshold ToT vs Vh calibration from {CALIBRATION_CACHE}")
        print()
        with np.load(CALIBRATION_CACHE) as cache:
            if "noise_margin" in cache and cache["noise_margin"] == NOISE_MARGIN:
                calibration = dict(cache)
                calibration["default_params"] = fit_default(calibration)  # Not read from the cache, it is quick to fit
                return calibration
        print("The cache was made with another cut, so it is remade")
    calibration = calibrate()
    CALIBRATION_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CALIBRATION_CACHE, **calibration)
    calibration["default_params"] = fit_default(calibration)
    # print(f"Saved the S-curve threshold ToT vs Vh calibration to {CALIBRATION_CACHE}")
    return calibration


#Inverts curved_fit: gives the Vh that a fit with parameters a, b, c, threshold maps to a ToT
def tot_to_charge(tot_ns, a, b, c, thr):
    s = a * thr + b
    u = s**2 + a * c - s * tot_ns
    root = np.sqrt(4 * a * s * c * tot_ns + u**2)
    with np.errstate(divide="ignore", invalid="ignore"):  # Both forms are the same, but the first one loses its precision when u < 0 and c is close to 0
        charge = np.where(u > 0, thr + (2 * c * tot_ns) / (root + u), thr + (root - u) / (2 * a * s))
    return charge


#Converts a ToT to Vh using the curved_fit of the pixel (with its S-curve threshold), or the mean of all pixels if that pixel has no fit
def tot_to_vh(tot, col, row, calibration):
    tot, col, row = np.broadcast_arrays(np.asarray(tot, dtype=float), np.asarray(col, dtype=int), np.asarray(row, dtype=int))
    params = [calibration[key] for key in ("slopes", "intercepts", "cs", "thresholds")]

    vh = np.array(tot_to_charge(tot, *(p[col, row] for p in params)))  # np.array so that a single ToT can also be assigned to

    # Pixels without a fit: the default fit of all pixels together
    no_fit = np.isnan(params[0][col, row])
    vh[no_fit] = tot_to_charge(tot[no_fit], *calibration["default_params"])

    return vh[()] if vh.ndim == 0 else vh  # A plain number back for a single ToT



#Redraws the last histogram that fit_pixel drew on ax with every BIN_MERGE bins as one wider bin, and scales its Gaussian fit to match
def merge_bins(ax, color):
    """Returns the new histogram and the fit line, in color (the fit darker)"""
    histogram, fit_line = ax.patches[-1], ax.lines[-1]
    counts, edges, _ = histogram.get_data()
    histogram.remove()  # Drawn again below with the wider bins
    n_wide = len(counts) // BIN_MERGE  # The last len(counts) % BIN_MERGE bins (in the tail, 3 sigma from the mean) are left out
    wide_counts = counts[:n_wide * BIN_MERGE].reshape(n_wide, BIN_MERGE).sum(axis=1)
    wide_edges = edges[:n_wide * BIN_MERGE + 1:BIN_MERGE]
    wide_fill = ax.stairs(wide_counts, wide_edges, fill=True, color=color, alpha=0.3)  # The filled histogram, see through (like the noise histogram in s_curve.py)
    wide_outline = ax.stairs(wide_counts, wide_edges, color=color, lw=1.5)  # The outline on top, not see through
    wide_histogram = (wide_fill, wide_outline)  # Both in the legend, on top of each other
    fit_line.set_ydata(BIN_MERGE * fit_line.get_ydata())  # The fit was made to the narrow bins, a bin BIN_MERGE times wider has BIN_MERGE times the counts
    fit_line.set_color([0.6 * value for value in to_rgb(color)])  # The same color as the histogram but darker
    ax.relim()
    ax.autoscale_view()
    return wide_histogram, fit_line


#Plots the ToT distributions and the final Gaussian fits of one pixel at a few Vh, all in the same figure
def plot_example_fits(pixel, example_vhs):
    col, row = pixel
    fig, ax = plt.subplots(num="Example ToT fits", figsize=(8, 6))
    handles, labels = [], []
    for vh, color in zip(example_vhs, EXAMPLE_COLORS):
        files = sorted(DATA_DIR.glob(f"data_{SCURVE_SETTINGS}_vh{vh}_c{col}_r{row}_run_*.raw"))
        if not files:
            print(f"Pixel ({col}, {row}): no file at Vh = {vh} mV")
            continue
        _, _, _, mean, sigma, _ = fit_pixel(files[0], ax)  # Draws the histogram that was fitted, with the final fit
        if np.isnan(mean):
            print(f"Pixel ({col}, {row}): no fit at Vh = {vh} mV")
            continue
        histogram, fit_line = merge_bins(ax, color)  # Every BIN_MERGE bins as one wider bin
        handles.append((histogram, fit_line))
        labels.append(f"$V_h$ = {vh} mV, fit: {mean:.1f} $\\pm$ {sigma:.1f} \\textmu s")
    ax.set_ylim(0, 1.25 * ax.get_ylim()[1])  # Room for the legend at the top
    style_axes(ax, r"ToT [\textmu s]", "Counts")
    ax.grid(False)  # No grid in the ToT distribution plots
    ax.legend(handles, labels, loc="upper right", ncols=2, fontsize=12, title=f"Pixel ({col}, {row}), Gaussian fits")
    fig.tight_layout()
    # fig.savefig(PLOT_DIR / f"{CHIP_NAME}_example_ToT_fits.pdf")


#Plots the ToT distribution and the final Gaussian fit of one pixel at one Vh, with every BIN_MERGE bins of the fitted histogram as one wider bin
def plot_single_fit(pixel, vh, color="#e0479e"):# "#2a9df4"):
    col, row = pixel
    files = sorted(DATA_DIR.glob(f"data_{SCURVE_SETTINGS}_vh{vh}_c{col}_r{row}_run_*.raw"))
    if not files:
        print(f"Pixel ({col}, {row}): no file at Vh = {vh} mV")
        return
    fig, ax = plt.subplots(num=f"ToT fit, pixel ({col}, {row}), Vh = {vh} mV", figsize=(8, 6))
    _, _, _, mean, sigma, _ = fit_pixel(files[0], ax)  # Draws the histogram that was fitted, with the final fit
    if np.isnan(mean):
        print(f"Pixel ({col}, {row}): no fit at Vh = {vh} mV")
        plt.close(fig)
        return
    wide_histogram, fit_line = merge_bins(ax, color)
    ax.set_ylim(0, ax.get_ylim()[1])  # Room for the legend at the top
    style_axes(ax, r"ToT [\textmu s]", "Counts")
    # ax.grid(False)  # No grid in the ToT distribution plots
    ax.legend([wide_histogram, fit_line], [f"Pixel ({col}, {row}), $V_h$ = {vh} mV", f"Gaussian fit: {mean:.2f} $\\pm$ {sigma:.2f} \\textmu s"], loc="upper right", fontsize=12)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{CHIP_NAME}_single_ToT.png")


#Loads all the ToT hits [µs] of one pixel in the injection scan with SCURVE_SETTINGS, without the injection chargeup (as in calibrator_scurve.load_pixel_tots)
def load_pixel_tots(col, row):
    """Returns a dict Vh [mV]: ToTs [µs]"""
    pixel_tots = {}
    for file in DATA_DIR.glob(f"data_{SCURVE_SETTINGS}_vh*_c{col}_r{row}_run_*.raw"):
        vh = int(re.search(r"_vh(\d+)_", file.name).group(1))
        analyser = SPARCAnalyser(file)
        analyser.do_output = False
        analyser.config.add("double_pulsing_limit", lower_limit)
        analyser.config.add("tot_upper_limit", upper_limit)
        analyser.analyze()
        tots = analyser.hits["tot"].to_numpy() * 1e-3  # ns to µs
        pixel_tots[vh] = tots[tots > otsu_threshold(tots)] if tots.size else tots  # Remove the injection chargeup
    return pixel_tots


#Legend symbol of a highlighted pixel: the dashed fit line with the dot and its error bar on top, all in the middle (the same as in calibrator_scurve.py)
class HandlerFitWithPoint(HandlerBase):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        color = orig_handle.lines[0].get_color()  # orig_handle is the ErrorbarContainer of the pixel's mean dots
        x_middle, y_middle = -xdescent + width / 2, -ydescent + height / 2
        fit_line = Line2D([-xdescent, -xdescent + width], [y_middle, y_middle], ls="--", lw=1.5, color=color)
        error_bar = Line2D([x_middle, x_middle], [y_middle - 0.8 * height, y_middle + 0.8 * height], lw=1.5, color=color)
        caps = Line2D([x_middle, x_middle], [y_middle - 0.8 * height, y_middle + 0.8 * height], ls="none", marker="_", ms=6, mew=1.5, color=color)  # ms = 2 * capsize
        dot = Line2D([x_middle], [y_middle], ls="none", marker=orig_handle.lines[0].get_marker(), ms=6, color=color)
        artists = [fit_line, error_bar, caps, dot]
        for artist in artists:
            artist.set_transform(trans)
        return artists


if __name__ == "__main__":
    calibration = load_calibration()
    vhs, means, sigmas, mean_errors = calibration["vhs"], calibration["means"], calibration["sigmas"], calibration["mean_errors"]
    print(f"Masking pixels {SPARCAnalyser.masked_pixels}")

    #Plot the ToT for all pixels, spread out slightly in x
    set_style()
    plot_example_fits(EXAMPLE_PIXEL, EXAMPLE_VHS)
    plot_single_fit(EXAMPLE_PIXEL, SINGLE_VH)
    fig, ax = plt.subplots(num="ToT vs Vh", figsize=(8, 6))
    zoom_ax = ax.inset_axes([0.7, 0.07, 0.27, 0.32])  # Bottom right corner, zoomed in on the low Vh region
    removed = vhs[:, None, None] < calibration["vh_cuts"]  # The points left out of the ToT vs Vh fit are not plotted, indexed [vh, col, row]
    x = np.repeat(vhs, SPARCAnalyser.NROWS * SPARCAnalyser.NCOLS) #+ np.random.default_rng(0).uniform(-5, 5, means.size)
    default_params = calibration["default_params"]
    print("Default fit of all pixels together: a = {:.5f} µs/mV, b = {:.4f} µs, c = {:.4f} µs*mV, threshold = {:.1f} mV".format(*default_params))
    all_tots = {pixel: load_pixel_tots(*pixel) for pixel in HIGHLIGHTED_PIXELS}  # pixel: {Vh: ToTs [µs]}
    legend_handles = {}  # Label: the dot and the dashed fit line of each pixel, drawn on top of each other in the legend
    for axis in (ax, zoom_ax):  # The same content in the main plot and in the zoom window
        axis.plot(x[~removed.ravel()], means[~removed], "o", color="#2a9df4", alpha=0.5, ms=4, mec="none")
        # The default fit of all pixels together, from its threshold. Drawn after the blue dots and before the pixels, so it is behind their fits
        default_vhs = np.linspace(default_params[3], vhs.max(), 300)
        (default_line,) = axis.plot(default_vhs, curved_fit(default_vhs, *default_params), "-", color="black", lw=1)
        for (pixel_col, pixel_row), color in HIGHLIGHTED_PIXELS.items():
            marker = PIXEL_MARKERS.get((pixel_col, pixel_row), "o")
            pixel_means = means[:, pixel_col, pixel_row]
            pixel_mean_errors = mean_errors[:, pixel_col, pixel_row]
            used = ~removed[:, pixel_col, pixel_row]
            for vh, tots in all_tots[pixel_col, pixel_row].items() if axis is ax else ():  # The ToT spread at every Vh: one dot at the center of every non-empty bin. Only in the main plot
                if vh < calibration["vh_cuts"][pixel_col, pixel_row]:
                    continue
                vh_index = np.searchsorted(vhs, vh)  # Only the hits within 5 sigma of the fitted Gaussian, without chargeup and merged hits that the chargeup cut did not remove
                tots = tots[np.abs(tots - means[vh_index, pixel_col, pixel_row]) < 5 * sigmas[vh_index, pixel_col, pixel_row]]
                if tots.size == 0:
                    continue
                counts, edges = np.histogram(tots, bins=HIT_BINS, range=np.percentile(tots, [0.5, 99.5]))  # Without the far tails, so the bins stay narrow
                filled = counts > 0
                centers = ((edges[:-1] + edges[1:]) / 2)[filled]
                dot_colors = np.tile(to_rgba(color), (centers.size, 1))
                dot_colors[:, 3] = counts[filled] / counts.max()  # The alpha follows the counts: 1 for the fullest bin, 0.5 for half as many
                axis.scatter(np.full(centers.size, vh), centers, c=dot_colors, s=6**2, marker=marker, edgecolors="none", zorder=2)  # s = ms**2, the size of the mean dots. zorder 2 like plot(), so it is drawn over the blue dots
            points = axis.errorbar(vhs[used], pixel_means[used], yerr=pixel_mean_errors[used], fmt=marker, color=color, ms=6, capsize=3)
            legend_handles.setdefault(f"Pixel ({pixel_col}, {pixel_row}) with fit", points)  # Drawn by HandlerFitWithPoint: the dot and error bar in the middle of the dashed fit line

            popt = (calibration["slopes"][pixel_col, pixel_row], calibration["intercepts"][pixel_col, pixel_row],
                    calibration["cs"][pixel_col, pixel_row], calibration["thresholds"][pixel_col, pixel_row])
            if np.isnan(popt[0]):
                if axis is ax:
                    print(f"Pixel ({pixel_col}, {pixel_row}): fit failed")
                continue
            valid = np.isfinite(pixel_means) & np.isfinite(pixel_mean_errors) & (pixel_mean_errors > 0)
            fit_vhs = np.linspace(popt[3], vhs[valid].max(), 300)  # From the threshold (ToT = 0), below it the curve goes through its pole
            axis.plot(fit_vhs, curved_fit(fit_vhs, *popt), "--", color=color, lw=1.5)
            if axis is ax:
                print(f"Pixel ({pixel_col}, {pixel_row}): S-curve threshold = {popt[3]:.1f} mV, reduced chi2 = {calibration['reduced_chi_squareds'][pixel_col, pixel_row]:.2f}")
    # The plot limits from chips.py, or automatic from the plotted points where they are None
    plotted_vhs, plotted_means = np.broadcast_to(vhs[:, None, None], means.shape)[~removed], means[~removed]
    zoom_vh_xlim = chip.zoom_vh_xlim or (np.nanmin(calibration["thresholds"]) - 10, np.nanmax(calibration["vh_cuts"]) + 10)  # From the lowest threshold to past the first fitted point of every pixel
    in_zoom = (plotted_vhs >= zoom_vh_xlim[0]) & (plotted_vhs <= zoom_vh_xlim[1])
    zoom_ylim = chip.zoom_ylim or (0, 1.15 * np.nanmax(plotted_means[in_zoom]))
    vh_xlim = chip.vh_xlim or (0, 1.08 * vhs.max())
    tot_ylim = chip.tot_ylim or (0, 1.08 * np.nanmax(plotted_means))
    zoom_ax.set_xlim(zoom_vh_xlim)
    zoom_ax.set_ylim(zoom_ylim)
    zoom_ax.tick_params(labelsize=9)
    zoom_ax.minorticks_off()  # Minor ticks only in the main plot, not in the zoom window
    zoom_indicator = ax.indicate_inset_zoom(zoom_ax, edgecolor="dimgrey", alpha=1)
    for connector in zoom_indicator.connectors:  # Replaced by the two lines below, from the right corners of the box to the left corners of the zoom window
        connector.set_visible(False)
    for box_y, zoom_y in ((zoom_ax.get_ylim()[1], 1), (zoom_ax.get_ylim()[0], 0)):  # Top corner to top corner, bottom corner to bottom corner
        ax.add_artist(ConnectionPatch(xyA=(zoom_ax.get_xlim()[1], box_y), coordsA=ax.transData, xyB=(0, zoom_y), coordsB=zoom_ax.transAxes, color="dimgrey", lw=1))
    ax.set_xlim(vh_xlim)
    ax.set_ylim(tot_ylim)
    style_axes(ax, r"$V_h$ [mV]", r"ToT [\textmu s]")
    # plt.title(f"{CHIP_NAME} injection scan, threshold from S-curve", fontsize=11)
    all_pixels_handle = Line2D([], [], ls="none", marker="o", color="#2a9df4", alpha=0.5, ms=6, mec="none")  # The same size as the dots of the highlighted pixels
    ax.legend([all_pixels_handle, *legend_handles.values(), default_line], ["All pixels", *legend_handles, "Average fit"], handler_map={ErrorbarContainer: HandlerFitWithPoint()}, handlelength=1.5)
    fig.tight_layout()
    plt.savefig(PLOT_DIR / f"{CHIP_NAME}_injection_vh.png")
    print()
    print("Mean reduced chi squared", np.nanmean(calibration['reduced_chi_squareds']))
    print("Median reduced chi squared", np.nanmedian(calibration['reduced_chi_squareds']))

    plt.show()
