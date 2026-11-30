"""
S-curve threshold and noise of every pixel in an injection scan.
The number of events is cached in sparcCache/<chip>/, use recompute=True after the data or EVENT_SPLIT changes.
Run the file directly to plot the S-curves, or use the thresholds in another script (no plots or prints):
    from s_curve import scurve_thresholds
    thresholds, noises = scurve_thresholds(DATA_DIR, settings=SCURVE_SETTINGS)
"""

import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.special import erf
from tqdm import tqdm

from chips import DATA_DIR, PLOT_DIR, chip, CHIP_NAME
from plot_style import set_style, style_axes, style_map
from sparc_analyzer import SPARCAnalyser

ROOT = Path(__file__).resolve().parent.parent
NROWS, NCOLS = SPARCAnalyser.NROWS, SPARCAnalyser.NCOLS
N_INJECTIONS, EVENT_SPLIT, SETTINGS = chip.n_injections, chip.event_split, chip.settings
FILE_PATTERN = re.compile(r"^data_(vcasb\d+_ireset\d+_vcasn\d+_ibias\d+_idb\d+)_vh(\d+)_c(\d+)_r(\d+)_run_\d+\.raw$")  

XLIM = chip.scurve_xlim  # [mV] From chips.py, None is automatic
XLIM_ELECTRONS = chip.scurve_xlim_electrons  # [e] From chips.py, None is automatic
HIGHLIGHT = {"lowest threshold": ("#e0479e", "o", "--"),                      # pink squares, dashed
             "highest threshold": ("#1a9e3f", "s", (0, (6, 2, 1, 2, 1, 2))),  # green circles, dash-dot-dot
             "average threshold": ("#ffc000", "D", "-.")}                     # yellow diamonds, dash-dot


#-----------Data------------
def find_scan_files(data_dir, settings=None):
    """Returns the settings and the raw files of the scan in data_dir"""
    scans: dict[str, list[Path]] = {}
    for file in sorted(Path(data_dir).glob("data_*.raw")):
        if match := FILE_PATTERN.match(file.name):
            scans.setdefault(match.group(1), []).append(file)
    if settings is None and len(scans) == 1:
        settings = next(iter(scans))
    if settings not in scans:
        raise ValueError(f"No scan with settings {settings} in {data_dir}, pick one with settings=: {list(scans)}")
    return settings, scans[settings]


def count_events(file):
    """Returns the Vh, column, row and number of injection events of the injected pixel in one raw file"""
    vh, col, row = map(int, FILE_PATTERN.match(file.name).groups()[1:])
    analyser = SPARCAnalyser(file)
    analyser.do_output = False
    analyser.masked_pixels = [] 
    analyser.analyze()
    hits = analyser.hits
    timestamps = np.sort(hits.loc[(hits["row"] == row) & (hits["column"] == col), "timestamp"].to_numpy())
    n_events = 0 if timestamps.size == 0 else 1 + np.count_nonzero(np.diff(timestamps) >= EVENT_SPLIT)
    return vh, col, row, n_events


def load_scurves(data_dir, settings=None, recompute=False, output=False):
    """Returns the Vh values [mV] and the injection efficiency indexed [vh_index, col, row] (NaN where there is no file)"""
    settings, files = find_scan_files(data_dir, settings)
    chip = Path(data_dir).resolve().parent.name  # .../data/<chip>/injection
    cache_file = ROOT / "sparcCache" / chip / f"s_curve_events_{settings}.npz"
    if cache_file.exists() and not recompute:
        with np.load(cache_file) as cache:
            vhs, events = cache["vhs"], cache["events"]
    else:
        vhs = np.array(sorted({int(FILE_PATTERN.match(file.name).group(2)) for file in files}))
        events = np.full((len(vhs), NCOLS, NROWS), np.nan)
        with ProcessPoolExecutor() as executor:
            for vh, col, row, n_events in tqdm(executor.map(count_events, files, chunksize=16), total=len(files), colour="#e0479e", disable=not output):
                events[np.searchsorted(vhs, vh), col, row] = n_events
        if np.isnan(events).any():  # Not cached, otherwise the missing pixels would stay missing after the data arrives
            print(f"WARNING: {np.count_nonzero(np.isnan(events))} raw files are missing in {settings}")
        else:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_file, vhs=vhs, events=events)

    return vhs, np.minimum(events / N_INJECTIONS, 1)


#-----------Cumulative distribution function to fit the s-curve------------
def s_curve(vh, threshold, noise):
    return 0.5 * (1 + erf((vh - threshold) / (np.sqrt(2) * noise)))


def fit_pixel(vhs, efficiency):
    """Returns the threshold and noise [mV] of one pixel, NaN if it never crosses 50 %"""
    valid = ~np.isnan(efficiency)
    vhs, efficiency = vhs[valid], efficiency[valid]
    if vhs.size < 2 or efficiency.max() < 0.5 or efficiency.min() > 0.5:
        return np.nan, np.nan
    first_above = vhs[np.argmax(efficiency >= 0.5)]
    try:
        (threshold, noise), _ = curve_fit(s_curve, vhs, efficiency, p0=(first_above, 6), bounds=([0, 0.1], [vhs.max(), vhs.max()]))
    except RuntimeError:
        return np.nan, np.nan
    return threshold, noise


def fit_all_pixels(vhs, efficiency):
    """Returns the thresholds and noises [mV] of all pixels as arrays indexed [col, row], NaN where there is no fit"""
    thresholds, noises = np.full((NCOLS, NROWS), np.nan), np.full((NCOLS, NROWS), np.nan)
    for col, row in np.ndindex(NCOLS, NROWS):
        thresholds[col, row], noises[col, row] = fit_pixel(vhs, efficiency[:, col, row])
    return thresholds, noises


def sum_s_curves(efficiency):
    """Returns the injection efficiency of all pixels together at every Vh, without the masked pixels"""
    efficiency = efficiency.copy()
    for col, row in SPARCAnalyser.masked_pixels:
        efficiency[:, col, row] = np.nan
    return np.nanmean(efficiency, axis=(1, 2))


def fit_summed_s_curve(vhs, efficiency):
    """Returns the threshold and noise [mV] of one S-curve fit to all injections of all pixels together, without the masked pixels"""
    return fit_pixel(vhs, sum_s_curves(efficiency))


def scurve_thresholds(data_dir, settings=None, recompute=False, output=False):
    """Returns the S-curve threshold and noise [mV] of every pixel as arrays indexed [col, row].
    Pixels without an S-curve get the mean of the other pixels. Prints and plots only with output=True."""
    vhs, efficiency = load_scurves(data_dir, settings, recompute, output)
    thresholds, noises = fit_all_pixels(vhs, efficiency)
    for col, row in SPARCAnalyser.masked_pixels:  # Left out here and not in count_events, so the cached events do not depend on the mask
        thresholds[col, row] = noises[col, row] = np.nan
    no_fit = np.isnan(thresholds)
    if no_fit.all():
        raise ValueError(f"No pixel in {data_dir} crosses 50 % of its {N_INJECTIONS} injections")
    if output:
        print_results(thresholds, noises)
        plot_s_curves(vhs, efficiency, thresholds, noises)
        # capacitances = load_capacitances(data_dir, thresholds, settings or SETTINGS)
        # if capacitances is not None:
        #     plot_s_curves(vhs, efficiency, thresholds, noises, capacitances)
        #     plot_histogram({"All pixels": thresholds * capacitances}, r"Threshold $\mu$ [e$^{-}$]", "Threshold histogram in electrons", 1.5, "e$^{-}$")
        #     plot_histogram({"All pixels": noises * capacitances}, r"Noise $\sigma$ [e$^{-}$]", "Noise histogram in electrons", 0.15, "e$^{-}$", colors=("#e0479e",))
        
        # plot_map(thresholds, r"Threshold $\mu$ [mV]", "Threshold map")
        # plot_map(noises, r"Noise $\sigma$ [mV]", "Noise map")
        # plot_histogram({"All pixels": thresholds}, r"Threshold $\mu$ [mV]", "Threshold histogram", 1.5)
        # plot_histogram({"All pixels": noises}, r"Noise $\sigma$ [mV]", "Noise histogram", 0.15)
        # plot_histogram({"Even columns": noises[0::2], "Odd columns": noises[1::2]}, r"Noise $\sigma$ [mV]", "Noise even odd", 0.15)
        plt.show()
    return np.where(no_fit, np.nanmean(thresholds), thresholds), np.where(no_fit, np.nanmean(noises), noises)


#-----------Output------------
def load_capacitances(data_dir, thresholds, settings):
    """Returns the capacitance [e/mV] of every pixel as an array indexed [col, row], NaN where there is none, or None if there is no calibration.
    The calibration_scurve_<settings>.csv of calibrator_scurve.py has the thresholds in electrons, so C = threshold [e] / threshold [mV]. Run it again if the S-curves change."""
    csv_file = Path(data_dir).parent / f"calibration_scurve_{settings}.csv"  # Every setting (vcasb, ...) has its own
    if not csv_file.exists():
        print(f"No {csv_file}, run calibrator_scurve.py first to plot the S-curves in electrons")
        return None
    capacitances = np.full(thresholds.shape, np.nan)
    for col, row, _, _, _, threshold in np.genfromtxt(csv_file, delimiter=",", skip_header=2):  # Without the header and the default (-1, -1)
        capacitances[int(col), int(row)] = threshold / thresholds[int(col), int(row)]
    return capacitances


def print_results(thresholds, noises):
    no_fit = np.isnan(thresholds)
    print(f"Fitted {np.count_nonzero(~no_fit)} pixels, no fit (col, row): {[(int(col), int(row)) for col, row in np.argwhere(no_fit)]}")
    print()
    print(f"Threshold: mean {np.nanmean(thresholds):.1f} mV, median {np.nanmedian(thresholds):.1f} mV, std {np.nanstd(thresholds):.1f} mV")
    print(f"Noise: mean {np.nanmean(noises):.1f} mV, median {np.nanmedian(noises):.1f} mV, std {np.nanstd(noises):.1f} mV")


def pick_pixels(thresholds):
    """Returns the (col, row) of each HIGHLIGHT pixel. A pixel is only picked once, otherwise the next one is taken"""
    order = {"lowest threshold": thresholds,
             "highest threshold": -thresholds}
    picked = {}
    for name in order:
        pixels = (np.unravel_index(i, thresholds.shape) for i in np.argsort(order[name], axis=None))  # NaN is sorted last
        picked[name] = next((int(col), int(row)) for col, row in pixels if (col, row) not in picked.values())
    return picked


def plot_s_curves(vhs, efficiency, thresholds, noises, capacitances=None):
    """The fits of all pixels, and the points and fits of the HIGHLIGHT pixels, in mV, or in electrons with the capacitances [e/mV] of the pixels.
    In electrons the pixels use their own C, and all pixels summed use the mean C."""
    in_electrons = capacitances is not None
    scales = capacitances if in_electrons else np.ones_like(thresholds)  # Multiplies Vh, so nothing changes in mV
    mean_scale = np.nanmean(scales)
    unit, xlim = ("e$^{-}$", XLIM_ELECTRONS) if in_electrons else ("mV", XLIM)
    print_unit = "e" if in_electrons else "mV"
    thresholds, noises = thresholds * scales, noises * scales
    if xlim is None:  # Automatic: from 0 to past the top of almost all S-curves (threshold + 4 noise), without the few highest pixels
        xlim = (0, 1.1 * np.nanpercentile(thresholds + 4 * noises, 99.5))
    plt.figure("S-curves in electrons" if in_electrons else "S-curves", figsize=(11.5, 5.5), layout="constrained")  
    x = np.linspace(*xlim, 500)
    fits = s_curve(x[:, None], thresholds.ravel(), noises.ravel())  
    lines = plt.plot(x, fits, color="#2a9df4", lw=0.5, alpha=0.3, zorder=1.8)
    lines[0].set_label("All pixels, fits")
    print()
    picked = pick_pixels(thresholds)
    average_threshold, average_noise = (mean_scale * value for value in fit_summed_s_curve(vhs, efficiency))
    for name, (color, marker, linestyle) in HIGHLIGHT.items():
        if name == "average threshold":  # Not a pixel but the S-curve of all pixels together, its threshold is used in the default ToT vs Vh fit in injection_scurve.py
            threshold, noise = average_threshold, average_noise
            plt.plot(vhs * mean_scale, sum_s_curves(efficiency), marker, color=color, ms=7, label=f"All pixels summed, {name}")
            plt.plot(x, s_curve(x, threshold, noise), ls=linestyle, color=color, lw=2, label=f"fit: $\\mu$ = {threshold:.1f} {unit}, $\\sigma$ = {noise:.1f} {unit}")
            print(f"{name}: all pixels summed, threshold {threshold:.1f} {print_unit}, noise {noise:.1f} {print_unit}")
            continue
        col, row = picked[name]
        threshold, noise = thresholds[col, row], noises[col, row]
        plt.plot(vhs * scales[col, row], efficiency[:, col, row], marker, color=color, ms=7, label=f"Pixel with {name}")
        plt.plot(x, s_curve(x, threshold, noise), ls=linestyle, color=color, lw=2, label=f"fit: $\\mu$ = {threshold:.1f} {unit}, $\\sigma$ = {noise:.1f} {unit}")
        print(f"{name}: pixel ({col}, {row}), threshold {threshold:.1f} {print_unit}, noise {noise:.1f} {print_unit}")
    plt.axvline(average_threshold, color="#505050", ls=":", lw=1, zorder=1.9, label=f"Average threshold: {average_threshold:.1f} {unit}")  # Last, so it is at the bottom of the legend
    print()
    plt.axhline(0.5, color="#505050", ls=":", lw=1, zorder=0)  # 50 %, the threshold
    plt.xlim(xlim)
    plt.ylim(-0.05, 1.05)
    if in_electrons:
        top_axis = plt.gca().secondary_xaxis("top", functions=(lambda charge: charge / mean_scale, lambda vh: vh * mean_scale))  # Vh of the mean C
        style_axes(plt.gca(), r"Injected charge [e$^{-}$]", "Normalized counts", top_axis, r"$V_h$ [mV]")
    else:
        style_axes(plt.gca(), r"$V_h$ [mV]", "Normalized counts")
    legend = plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0, edgecolor="dimgray")
    for handle in legend.legend_handles:  # Full colour in the legend, even though the S-curves are see-through
        handle.set_alpha(1)
    # plt.title(CHIP_NAME, fontsize=17)
    plt.savefig(PLOT_DIR / f"{CHIP_NAME}_s_curves.pdf", dpi=150)


def plot_map(values, label, name):
    """Map of the chip with one value of every pixel as colour"""
    cmap = plt.get_cmap("plasma").copy()
    cmap.set_bad("lightgray")  # Pixels without a fit
    plt.figure(name, figsize=(7, 7))
    plt.imshow(values.T, origin="lower", cmap=cmap)
    plt.colorbar(label=label, fraction=0.046, pad=0.04)
    style_map(plt.gca())
    # plt.savefig(PLOT_DIR / f"{CHIP_NAME}_{name}.pdf", dpi=150)


def plot_histogram(groups, label, name, width, unit="mV", colors=("#2a78d6", "#d6702a")):
    """Histograms on top of each other of every group of pixels {group name: values}, with bins of the given width in the given unit"""
    groups = {group: values[~np.isnan(values)] for group, values in groups.items()}
    lowest, highest = min(v.min() for v in groups.values()), max(v.max() for v in groups.values())
    edges = np.arange(np.floor(lowest / width) * width, highest + width, width)  # Same bins for all groups
    plt.figure(name, figsize=(6, 4.5), layout="constrained")
    for (group, values), color in zip(groups.items(), colors):
        plt.hist(values, edges, histtype="stepfilled", color=color, alpha=0.3)
        plt.hist(values, edges, histtype="step", color=color, lw=1.5, label=f"{group}: mean {values.mean():.1f} {unit}, std {values.std():.1f} {unit}")
    plt.ylim(top=(1 + 0.15 * len(groups)) * plt.ylim()[1])  # Room for the legend at the top
    style_axes(plt.gca(), label, "Counts")
    plt.legend(loc="upper right")
    # plt.title(CHIP_NAME, fontsize=17)
    plt.savefig(PLOT_DIR / f"{CHIP_NAME}_{name}.pdf", dpi=150)


if __name__ == "__main__":
    set_style()
    scurve_thresholds(DATA_DIR, SETTINGS, output=True)
