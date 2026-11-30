"""
Like sparcAnalysis/calibrator.py, but with the injection calibration of injection_scurve.py,
where the threshold of every pixel is fixed to its S-curve threshold instead of fitted.
So the ToT to Vh conversion (Step 1) and Q_thr (Step 3) both use the S-curve threshold.
"""
import re
import warnings

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.container import ErrorbarContainer
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
import numpy as np
from scipy.constants import e
from scipy.optimize import OptimizeWarning, curve_fit

from chips import CHIP_NAME as CHIP, PLOT_DIR, chip
from fit_summary import print_summary
from injection_scurve import DATA_DIR, curved_fit, load_calibration, lower_limit, tot_to_vh, upper_limit
from injection_chargeup import otsu_threshold  
from plot_style import set_style, style_axes, style_map
from sparc_analyzer import SPARCAnalyser
from iron55 import DATA_FILE, OVERLAY_PIXELS, TOT_BINS, double_gaussian, fit_all_pixels, fit_peak, gaussian, load_hits

Q_FE = 1610 * e  # [C]
Q_FE_2 = 1780 * e  # [C]

CALIBRATED_PIXELS = {(14, 7): "#e0479e", (5, 6): "#ffc000"}#, (15, 13): "#008000"}
PIXEL_MARKERS = {(14, 7): "o", (5, 6): "D"}  # The marker of each pixel in CALIBRATED_PIXELS: circle and diamond, a circle if it is not in here
CSV_PATH = DATA_DIR.parent / f"calibration_scurve_{chip.settings}.csv"  # With the settings (vcasb, ...) in the name, so every vcasb has its own. One row per pixel: the curved_fit parameters and the capacitance, see Step 3
HIT_BINS = 10  # The ToT histogram of every Vh point of the highlighted pixels is drawn as one dot per (non-empty) bin

print("---------Using", CHIP, "----------")
print(f"---------Masking pixels {SPARCAnalyser.masked_pixels}---------\n")


#Loads all the ToT hits [µs] of one pixel in the injection scan, cleaned the same way as in injection.fit_pixel
def load_pixel_tots(col, row):
    """Returns a dict Vh [mV]: ToTs [µs], from the injection files with the same chip settings as the iron55 run"""
    settings = re.search(r"data_(.+)_run", DATA_FILE.name).group(1)  # The iron55 settings, the injection folder also has scans with other settings
    pixel_tots = {}
    for file in DATA_DIR.glob(f"data_{settings}_vh*_c{col}_r{row}_run_*.raw"):
        vh = int(re.search(r"_vh(\d+)_", file.name).group(1))
        analyser = SPARCAnalyser(file)
        analyser.do_output = False
        analyser.config.add("double_pulsing_limit", lower_limit)
        analyser.config.add("tot_upper_limit", upper_limit)
        analyser.analyze()
        tots = analyser.hits["tot"].to_numpy() * 1e-3  # ns to µs
        pixel_tots[vh] = tots[tots > otsu_threshold(tots)] if tots.size else tots  # Remove the injection chargeup
    return pixel_tots

#Legend symbol of a highlighted pixel: the dashed fit line with the dot and its error bar on top, all in the middle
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


def linear_fit(x, slope):
    return slope * x


calibration = load_calibration()
hits = load_hits()
hits["tot_us"] = hits["tot"] * 1e-3  
#mean and sigma of the two major iron55 peaks
mean1, sigma1, mean2, sigma2 = fit_all_pixels(hits)


#Step 1: convert iron ToT to Vh using tot_to_vh
vh1_iron, vh2_iron = np.full(mean1.shape, np.nan), np.full(mean2.shape, np.nan)  # [mV], indexed [col, row]
for col, row in np.ndindex(mean1.shape):
    tot1, tot2 = mean1[col][row], mean2[col][row]
    vh1_iron[col][row] = tot_to_vh(tot1, col, row, calibration)
    vh2_iron[col][row] = tot_to_vh(tot2, col, row, calibration)


#Step 2: for each pixel fit Q vs ToT. Vh = slope * Q, a line through zero
slopes_q = np.full(mean1.shape, np.nan)  # [mV/e], indexed [col, row]
for col, row in np.ndindex(mean1.shape):
    x = (Q_FE / e, Q_FE_2 / e)  # [electrons]
    y = (vh1_iron[col][row], vh2_iron[col][row])
    if np.isnan(mean2[col][row]):  # The double Gaussian failed (see iron55.py): a line through zero and K-alpha, which is the single Gaussian
        slopes_q[col][row] = y[0] / x[0]
        continue
    if not np.all(np.isfinite(y)):  # No Fe peaks in this pixel
        continue
    if y[1] <= y[0]:  # Bad Fe fit: the second peak (more charge) must have a larger Vh than the first
        continue
    (slope,), _ = curve_fit(linear_fit, x, y)
    slopes_q[col][row] = slope
C = 1 / slopes_q  # [e/mV]


# Safety check against a bad Fe peak fit: keep pixels within 50 % of the median C
outlier = np.abs(C / np.nanmedian(C) - 1) > 0.2
C[outlier] = np.nan





#Step 3: Use the ToT to charge conversion as
#convert a => ā = a / C_inj, b => b̄, c => c̄ = c * C_inj, V_h,thr => Q_thr = V_h,thr * C_inj
# The line from Step 2 passes through zero, so b̄ = b.
# The µs from the injection fit are converted to ns, so the parameters match tot_ns.
# A pixel without a C uses its own ToT fit with the mean C of the other pixels.
mean_C = np.nanmean(C)  # [e/mV]
C_filled = np.where(np.isfinite(C), C, mean_C)  # [e/mV], C itself only has the measured values
a_bar = calibration["slopes"] / C_filled * 1e3  # [ns/e]
b_bar = calibration["intercepts"] * 1e3 #+ 0 * C  # [ns], + 0 * C so that pixels without a C are NaN here too
c_bar = calibration["cs"] * C_filled * 1e3  # [ns*e]
Q_thr = calibration["thresholds"] * C_filled  # [e], the S-curve threshold (fixed in injection_scurve.py)

def tot_to_charge(tot_ns, a_bar, b, c_bar, Q_thr):
    s = a_bar * Q_thr + b
    u = s**2 + a_bar * c_bar - s * tot_ns
    root = np.sqrt(4 * a_bar * s * c_bar * tot_ns + u**2)
    with np.errstate(divide="ignore", invalid="ignore"):  # Both forms are the same, but the first one loses its precision when u < 0 and c is close to 0
        charge = np.where(u > 0, Q_thr + (2 * c_bar * tot_ns) / (root + u), Q_thr + (root - u) / (2 * a_bar * s))
    return charge



#Step 4: save the data in a csv file
pixel_params = np.array([a_bar, b_bar, c_bar, Q_thr])  
valid = np.all(np.isfinite(pixel_params), axis=0)  
# The default fit of all pixels together with the mean C, for the pixels without a calibration
default_a, default_b, default_c, default_threshold = calibration["default_params"]
default_params = np.array([default_a / mean_C * 1e3, default_b * 1e3, default_c * mean_C * 1e3, default_threshold * mean_C])  # Same units as pixel_params

with open(CSV_PATH, "w") as csv_file:
    csv_file.write("col,row,slope [ns/e],offset [ns],bend [ns*e],threshold [e]\n")
    csv_file.write("-1,-1," + ",".join(f"{p:.6g}" for p in default_params) + "\n")
    for col, row in zip(*np.nonzero(valid)):
        csv_file.write(f"{col},{row}," + ",".join(f"{p:.6g}" for p in pixel_params[:, col, row]) + "\n")
print_summary(calibration, hits, mean1, mean2, C, outlier, valid)
print(f"Wrote the calibration to {CSV_PATH.resolve()}")
filled_params = np.where(valid, pixel_params, default_params[:, None, None])  






#Step5: USe the ToT_to_charge to plot th calibrated iron spectra (in units of e) and the calibrated ToT vs Vh. scan (in units of e)
hit_cols, hit_rows = hits["column"].to_numpy(), hits["row"].to_numpy()
hits["electrons"] = tot_to_charge(hits["tot"].to_numpy(), *filled_params[:, hit_cols, hit_rows])

set_style()
CHARGE_CUT = 2000  # [e] Cut the spectrum to the right of the K-beta peak (1780 e), where it has died down, before the small bump at ~2100 e
FIT_UPPER_LIMIT = 1900  # [e] The double Gaussian is fitted from mean - sigma of K-alpha up to here
charge_range = (0, CHARGE_CUT)  # [e]
tot_range = (0, curved_fit(charge_range[1], *default_params) * 1e-3)  # [µs], the ToT of CHARGE_CUT on the average calibration, so the two spectra cover about the same range
N_BINS = 120  # Number of histogram bins of both spectra
tot_counts, tot_edges = np.histogram(hits["tot_us"], bins=N_BINS, range=tot_range)  # Uncalibrated
charge_counts, charge_edges = np.histogram(hits["electrons"], bins=N_BINS, range=charge_range)  # Calibrated

# Double Gaussian fit of the calibrated Fe peak (K-alpha and K-beta), the same steps as iron55.fit_peak but in electrons
charge_centers = (charge_edges[:-1] + charge_edges[1:]) / 2
peak_region = charge_centers > 0.6 * Q_FE / e  # Right of the noise peak at low charge
peak = np.argmax(np.where(peak_region, charge_counts, -1))
(amplitude, mean, sigma), _ = curve_fit(gaussian, charge_centers[peak_region], charge_counts[peak_region], p0=(charge_counts[peak], charge_centers[peak], 100))
single_range = np.abs(charge_centers - mean) < abs(sigma)  # Fit again within ±1 sigma of the first mean
(amplitude, mean, sigma), _ = curve_fit(gaussian, charge_centers[single_range], charge_counts[single_range], p0=(amplitude, mean, abs(sigma)))
sigma = abs(sigma)
double_range = (charge_centers > mean - sigma) & (charge_centers < FIT_UPPER_LIMIT)
(amplitude1, mean1, sigma1, amplitude2, mean2, sigma2), _ = curve_fit(double_gaussian, charge_centers[double_range], charge_counts[double_range],
    p0=(amplitude, mean, sigma, amplitude / 7, Q_FE_2 / Q_FE * mean, sigma), bounds=([0, mean - sigma, 0, 0, mean, 0], [np.inf, mean + sigma, 2 * sigma, np.inf, 1.3 * mean, 2 * sigma]), maxfev=10000)
print(f"Calibrated Fe peaks: K-alpha {mean1:.0f} ± {sigma1:.0f} e (expected {Q_FE / e:.0f} e), K-beta {mean2:.0f} ± {sigma2:.0f} e (expected {Q_FE_2 / e:.0f} e)")
fit_charges = np.linspace(charge_centers[double_range][0], FIT_UPPER_LIMIT, 500)  # Only drawn where it was fitted

# The same plot twice: with a log y axis and with a linear y axis
for log_scale in (True, False):
    fig, ax = plt.subplots(num="Charge distribution" + (" (log)" if log_scale else ""), figsize=(8, 6))
    tot_ax = ax.twiny()  # Top x axis in µs for the uncalibrated (raw ToT) spectrum, shares the y axis (Entries)
    tot_ax.set_zorder(ax.get_zorder() - 1)  # Draw the uncalibrated spectrum behind the calibrated one
    ax.patch.set_visible(False)  # The bottom axes background would otherwise hide the top axes behind it
    tot_ax.stairs(tot_counts, tot_edges, fill=True, color="#7cc4f8", alpha=0.6, label="Uncalibrated ")
    tot_ax.stairs(tot_counts, tot_edges, baseline=None, color="#1f7fc8", lw=1.2)  # Darker line along the top of the bins, baseline=None so it does not go down to 0 at the ends
    ax.stairs(charge_counts, charge_edges, fill=True, color="#c9a227", alpha=0.6, label="Calibrated ")
    ax.stairs(charge_counts, charge_edges, baseline=None, color="#9c7a12", lw=1.2)
    ax.plot(fit_charges, double_gaussian(fit_charges, amplitude1, mean1, sigma1, amplitude2, mean2, sigma2), color="black", lw=1.5) #, label=f"Double Gaussian fit: {mean1:.0f} $\\pm$ {sigma1:.0f} e$^{{-}}$")
    ax.set_xlim(charge_range)
    tot_ax.set_xlim(tot_range)
    if log_scale:
        ax.set_yscale("log")  # The top axis shares the y axis, so both spectra are on the log scale
        ax.set_ylim(1, 50 * charge_counts.max())  # From one entry, the tails of the fit go down to ~0 and would stretch the axis otherwise. Room for the legend at the top
    else:
        ax.set_ylim(chip.entries_ylim or (0, 1.25 * charge_counts.max()))  # Automatic if None in chips.py, with room for the legend at the top
        ax.yaxis.get_offset_text().set(horizontalalignment="right", x=-0.02)  # Move the x10^6 to the left, away from the 0 of the top axis
    style_axes(ax, r"Charge [e$^{-}$]", "Entries", tot_ax, r"ToT [\textmu s]")
    ax.tick_params(axis="x", labelcolor="#9c7a12")  # The numbers of each x axis in (a darker shade of) the color of its spectrum
    tot_ax.tick_params(axis="x", labelcolor="#1f7fc8")
    for line_charge, line_name, text_offset in ((Q_FE / e, r"Mn-K$_{\alpha}$", (-50, 20)), (Q_FE_2 / e, r"Mn-K$_{\beta}$", (5, 40))):  # Arrows pointing to the expected Fe-55 lines on the fit
        ax.annotate(line_name, xy=(line_charge, double_gaussian(line_charge, amplitude1, mean1, sigma1, amplitude2, mean2, sigma2)), xytext=text_offset, textcoords="offset points",
                    ha="center", arrowprops=dict(arrowstyle="->", color="black", lw=1.2, shrinkB=3))
    # ax.set_title(f"{CHIP} iron55, using scurve", fontsize=11)
    handles = [*tot_ax.get_legend_handles_labels()[0], *ax.get_legend_handles_labels()[0]]
    ax.legend(handles, [handle.get_label() for handle in handles], loc="upper right")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{CHIP}_iron55.pdf")
    # fig.savefig(PLOT_DIR / (f"{CHIP}_iron55_scurve" + ("" if log_scale else "_linear")))




#===================================
#                Q vs Vh
#===================================
# Vh vs Q: the line Vh = Q / C of Step 2 for every pixel, with the two Fe peaks of a few pixels
VH_Q_PIXELS = {(17, 20): "#e0479e", (1, 1): "#ffc000"}  # (col, row): color
fig, ax = plt.subplots(num="Vh vs Q", figsize=(8, 6))
line_charges = np.array([0, 1.1 * Q_FE_2 / e])  # [e]
has_c = np.isfinite(C)  # Without the pixels removed as outliers in Step 2
ax.plot(line_charges, line_charges[:, None] / C[has_c][None, :], color="#2a9df4", alpha=0.1, lw=0.8)
for (pixel_col, pixel_row), color in VH_Q_PIXELS.items():
    if not has_c[pixel_col, pixel_row]:
        print(f"Pixel ({pixel_col}, {pixel_row}): no C, not shown in Vh vs Q")
        continue
    ax.plot(line_charges, line_charges / C[pixel_col, pixel_row], "--", color=color, lw=1.5)
    ax.plot((Q_FE / e, Q_FE_2 / e), (vh1_iron[pixel_col, pixel_row], vh2_iron[pixel_col, pixel_row]), "o", color=color, ms=8,
            label=f"Pixel ({pixel_col}, {pixel_row})")
ax.set_xlim(0, line_charges[1])
ax.set_ylim(bottom=0)
style_axes(ax, r"Charge [e$^{-}$]", r"$V_h$ [mV]")
all_pixels_handle = Line2D([], [], color="#2a9df4", alpha=0.5, lw=0.8)
ax.legend([all_pixels_handle, *ax.get_legend_handles_labels()[0]], ["All pixels", *ax.get_legend_handles_labels()[1]], loc="upper left")
fig.tight_layout()
# fig.savefig(PLOT_DIR / f"{CHIP}_Vh_vs_Q_scurve.pdf")
# fig.savefig(PLOT_DIR / f"{CHIP}_Vh_vs_Q_scurve.png")

# The injected charge of every Vh point: Q = Vh * C, with each pixel's own C from Step 2
vhs, means, mean_errors = calibration["vhs"], calibration["means"], calibration["mean_errors"]
injected_electrons = vhs[:, None, None] * C_filled  # [electrons], indexed [vh, col, row]
removed = vhs[:, None, None] < calibration["vh_cuts"]  # The points left out of the ToT vs Vh fit in injection_scurve.py



fig, ax = plt.subplots(num="ToT vs injected charge", figsize=(8, 6))
zoom_ax = ax.inset_axes([0.7, 0.07, 0.27, 0.32])  # Bottom right corner, zoomed in on the low charge region
for (pixel_col, pixel_row) in CALIBRATED_PIXELS:
    if not valid[pixel_col, pixel_row]:
        print(f"Pixel ({pixel_col}, {pixel_row}): no calibration, not highlighted")
legend_handles = {}  # Label: the dot and the dashed fit line of each pixel, drawn on top of each other in the legend
all_tots = {pixel: load_pixel_tots(*pixel) for pixel in CALIBRATED_PIXELS}  # pixel: {Vh: ToTs [µs]}
for axis in (ax, zoom_ax):  # The same content in the main plot and in the zoom window
    axis.plot(injected_electrons[~removed], means[~removed], "o", color="#2a9df4", alpha=0.5, ms=4, mec="none")  # Without the points left out of the fit
    average_electrons = np.linspace(default_params[3], np.nanmax(injected_electrons), 300)  # From the threshold (ToT = 0) of the average fit
    (average_line,) = axis.plot(average_electrons, curved_fit(average_electrons, *default_params) * 1e-3, "-", color="black", lw=1)  # The default fit of all pixels together, ns to µs. Drawn after the blue dots and before the pixels, so it is behind their fits
    for (pixel_col, pixel_row), color in CALIBRATED_PIXELS.items():
        if not valid[pixel_col, pixel_row]:
            continue
        marker = PIXEL_MARKERS.get((pixel_col, pixel_row), "o")
        pixel_electrons = injected_electrons[:, pixel_col, pixel_row]
        pixel_removed = removed[:, pixel_col, pixel_row]  # Not plotted
        for vh, tots in all_tots[pixel_col, pixel_row].items() if axis is ax else ():  # The ToT spread at every Vh: one dot at the center of every non-empty bin. Only in the main plot
            if vh < calibration["vh_cuts"][pixel_col, pixel_row]:
                continue
            vh_index = np.searchsorted(vhs, vh)  # Only the hits within 5 sigma of the fitted Gaussian, without chargeup and merged hits (~31 µs) that the chargeup cut did not remove
            tots = tots[np.abs(tots - means[vh_index, pixel_col, pixel_row]) < 5 * calibration["sigmas"][vh_index, pixel_col, pixel_row]]
            if tots.size == 0:
                continue
            counts, edges = np.histogram(tots, bins=HIT_BINS, range=np.percentile(tots, [0.5, 99.5]))  # Without the far tails, so the bins stay narrow
            filled = counts > 0
            centers = ((edges[:-1] + edges[1:]) / 2)[filled]
            dot_colors = np.tile(to_rgba(color), (centers.size, 1))
            dot_colors[:, 3] = counts[filled] / counts.max()  # The alpha follows the counts: 1 for the fullest bin, 0.5 for half as many
            axis.scatter(np.full(centers.size, vh * C_filled[pixel_col, pixel_row]), centers, c=dot_colors, s=6**2, marker=marker, edgecolors="none", zorder=2)  # s = ms**2, the size of the mean dots. zorder 2 like plot(), so it is drawn over the blue dots (scatter is 1 by default)
        points = axis.errorbar(pixel_electrons[~pixel_removed], means[~pixel_removed, pixel_col, pixel_row], yerr=mean_errors[~pixel_removed, pixel_col, pixel_row], fmt=marker, color=color, ms=6, capsize=3)
        fit_electrons = np.linspace(Q_thr[pixel_col, pixel_row], np.nanmax(pixel_electrons), 300)  # From the threshold (ToT = 0), below it the curve goes through its pole
        (fit_line,) = axis.plot(fit_electrons, curved_fit(fit_electrons, *pixel_params[:, pixel_col, pixel_row]) * 1e-3, "--", color=color, lw=1.5)  # ns to µs
        # axis.plot(pixel_electrons[pixel_removed], means[pixel_removed, pixel_col, pixel_row], "o", color="black", ms=6, mec=color, mew=1, zorder=5)  # Black with an edge in the color of the pixel
        legend_handles.setdefault(f"Pixel ({pixel_col}, {pixel_row}) with fit", points)  # Drawn by HandlerFitWithPoint: the dot and error bar in the middle of the dashed fit line
zoom_ax.set_xlim(chip.zoom_xlim)
zoom_ax.set_ylim(chip.zoom_ylim)
# zoom_ax.grid(alpha=0.8)
zoom_ax.tick_params(labelsize=9)
zoom_ax.minorticks_off()  # Minor ticks only in the main plot, not in the zoom window
zoom_indicator = ax.indicate_inset_zoom(zoom_ax, edgecolor="dimgrey", alpha=1)
for connector in zoom_indicator.connectors:  # Replaced by the two lines below, from the right corners of the box to the left corners of the zoom window
    connector.set_visible(False)
for box_y, zoom_y in ((zoom_ax.get_ylim()[1], 1), (zoom_ax.get_ylim()[0], 0)):  # Top corner to top corner, bottom corner to bottom corner
    ax.add_artist(ConnectionPatch(xyA=(zoom_ax.get_xlim()[1], box_y), coordsA=ax.transData, xyB=(0, zoom_y), coordsB=zoom_ax.transAxes, color="dimgrey", lw=1))
plt.xlim(chip.charge_xlim)
plt.ylim(chip.tot_ylim)
style_axes(ax, r"Injected charge [e$^{-}$]", r"ToT [\textmu s]")
# plt.title(f"{CHIP} ToT distribution, using scurve", fontsize=11)
all_pixels_handle = Line2D([], [], ls="none", marker="o", color="#2a9df4", alpha=0.5, ms=6, mec="none")  # The same size as the dots of the highlighted pixels
# removed_handle = Line2D([], [], ls="none", marker="o", color="black", ms=6, mec="none")  # Legend entry of the black dots, use it with the legend line below
# ax.legend([all_pixels_handle, removed_handle, *legend_handles.values()], ["All pixels", "Removed from the fit", *legend_handles], handler_map={ErrorbarContainer: HandlerFitWithPoint()}, handlelength=1.5)
ax.legend([all_pixels_handle, *legend_handles.values(), average_line], ["All pixels", *legend_handles, "Average fit"], handler_map={ErrorbarContainer: HandlerFitWithPoint()}, handlelength=1.5)
plt.tight_layout()
plt.savefig(PLOT_DIR / f"{CHIP}_ToT_scurve.pdf")




capacitance = C[np.isfinite(C)] * e * 1e3 * 1e15 #(mV to farad, times 1e15 for femto)
min_c, max_c, mean_c, sigma_c = np.min(capacitance), np.max(capacitance), np.median(capacitance), capacitance.std()
c_counts, c_edges = np.histogram(capacitance, bins=30)#'auto')
c_centers = (c_edges[:-1] + c_edges[1:]) / 2
(amplitude, mean, sigma), _ = curve_fit(gaussian, c_centers, c_counts, p0=(c_counts.max(), mean_c, sigma_c))
print("The capacitance is", mean, "fF")

fig, ax = plt.subplots(num="Capacitance", figsize=(8, 6))
ax.stairs(c_counts, c_edges, fill=True, color="#2a9df4", alpha=0.6, label=f"Capacitance [fF] ({c_counts.sum()} pixels)")
# The pixels that use the mean C, stacked on top. They are not included in the fit
mean_c_pixels = valid & ~np.isfinite(C)
mean_c_counts, _ = np.histogram(C_filled[mean_c_pixels] * e * 1e3 * 1e15, bins=c_edges)
# ax.stairs(c_counts + mean_c_counts, c_edges, baseline=c_counts, fill=True, color="#e0479e", alpha=0.6, label=f"Mean C ({mean_c_counts.sum()} pixels), not in the fit")
fit_x = np.linspace(c_edges[0], c_edges[-1], 200)
ax.plot(fit_x, gaussian(fit_x, amplitude, mean, sigma), color="black", label=f"{mean:.3f} ± {abs(sigma):.3f} ")
ax.set_ylim(0, 1.2 * (c_counts.max()))  # Room for the legend at the top
style_axes(ax, r"C [fF]", "Pixels")
ax.legend()
fig.savefig(PLOT_DIR / f"{CHIP}_capacitance.png")


# capacitance_map = C * e * 1e3 * 1e15  # [fF], indexed [col, row]
# cmap = plt.get_cmap("plasma").copy()
# cmap.set_bad("lightgray")  # Pixels without a C
# fig, ax = plt.subplots(num="Capacitance map", figsize=(5, 4.5))
# image = ax.imshow(capacitance_map.T, origin="lower", cmap=cmap)
# fig.colorbar(image, ax=ax, label="C [fF]", fraction=0.046, pad=0.04)
# style_map(ax)
# fig.tight_layout()
# fig.savefig(PLOT_DIR / f"{CHIP}_capacitance_map.png")





plt.show()
