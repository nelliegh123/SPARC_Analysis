import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

sys.path.append(str(Path(__file__).resolve().parent.parent / "sparcAnalysis"))  # sparc_analyzer.py and injection_chargeup.py are shared with sparcAnalysis
from injection import CHIP, DATA_DIR, HIGHLIGHTED_PIXELS, curved_fit, load_calibration
from scurve import scurve_thresholds

def fit_fixed_threshold(x, y, err, thr):
    def fixed(Vh, a, b, c):
        return curved_fit(Vh, a, b, c, thr)
    try:
        (a0, b0), _ = curve_fit(lambda v, a, b: a * v + b, x, y, sigma=err)
        popt, _ = curve_fit(fixed, x, y, sigma=err, absolute_sigma=True, p0=(a0, b0, 1.0),
                            bounds=([0, -np.inf, 0], [np.inf, np.inf, np.inf]), maxfev=10000)
    except (RuntimeError, ValueError):
        return None
    chi2 = np.sum(((y - fixed(x, *popt)) / err) ** 2) / (len(x) - 3)  # 3 free parameters now
    return popt, chi2


if __name__ == "__main__":
    calibration = load_calibration()  # The fits with the threshold as a free parameter (from the cache)
    vhs, means, mean_errors = calibration["vhs"], calibration["means"], calibration["mean_errors"]
    # scurve = scurve_thresholds(DATA_DIR, settings="vcasb300_ireset7_vcasn300_ibias100_idb200") #SPARC13
    # scurve = scurve_thresholds(DATA_DIR) #SPARC7
    scurve = scurve_thresholds(DATA_DIR, settings="vcasb360_ireset70_vcasn400_ibias700_idb300")  # SPARC7, same scan as SCURVE_SETTINGS in injection_scurve.py

    # Fixed threshold fit of every pixel, same pixel selection as fit_all_pixels in injection.py
    chi2_free_all = calibration["reduced_chi_squareds"]
    chi2_fixed_all = np.full_like(chi2_free_all, np.nan)
    for col, row in np.ndindex(chi2_fixed_all.shape):
        y, err = means[:, col, row], mean_errors[:, col, row]
        valid = np.isfinite(y) & np.isfinite(err) & (err > 0)
        if valid.sum() < 5:
            continue
        result = fit_fixed_threshold(vhs[valid], y[valid], err[valid], scurve[col, row])
        if result is not None:
            chi2_fixed_all[col, row] = result[1]

    both = np.isfinite(chi2_free_all) & np.isfinite(chi2_fixed_all)
    print()
    for name, chi2 in (("Threshold free", chi2_free_all), ("Threshold from S-curve", chi2_fixed_all)):
        print(f"{name}: {np.isfinite(chi2).sum()} fitted pixels, "
              f"mean reduced chi2 = {np.nanmean(chi2):.2f}, median reduced chi2 = {np.nanmedian(chi2):.2f} | "
              f"pixels where both fits worked ({both.sum()}): mean = {np.mean(chi2[both]):.2f}, median = {np.median(chi2[both]):.2f}")

    # Left: the full Vh range. Right: zoom on the threshold region, where the two fits differ
    plt.rcParams["font.size"] = 13
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for (col, row), color in HIGHLIGHTED_PIXELS.items():
        y, err = means[:, col, row], mean_errors[:, col, row]
        valid = np.isfinite(y) & np.isfinite(err) & (err > 0)
        x, y, err = vhs[valid], y[valid], err[valid]
        for ax in axes:
            ax.errorbar(x, y, yerr=err, fmt="o", color=color, ms=6, capsize=3, label=f"Pixel ({col}, {row})")

        # Threshold as a free parameter
        free = [calibration[k][col, row] for k in ("slopes", "intercepts", "cs", "thresholds")]
        chi2_free = calibration["reduced_chi_squareds"][col, row]
        print()
        print(f"Pixel ({col}, {row}) free : a={free[0]:.4g}, b={free[1]:.4g}, c={free[2]:.4g}, threshold={free[3]:.1f} mV, chi2={chi2_free:.2f}")
        if np.isfinite(free[0]):
            fit_vhs = np.linspace(free[3], x.max(), 400)  # Start at the threshold, so the bend down to ToT = 0 is visible
            for ax in axes:
                ax.plot(fit_vhs, curved_fit(fit_vhs, *free), "--", color=color, lw=1.5)
                ax.axvline(free[3], ls="--", color=color, lw=0.8, alpha=0.6)

        # Threshold fixed to the S-curve value
        thr = scurve[col, row]
        result = fit_fixed_threshold(x, y, err, thr)
        if result is None:
            print(f"Pixel ({col}, {row}) fixed: fit failed")
            continue
        popt, chi2_fixed = result
        print(f"Pixel ({col}, {row}) fixed: a={popt[0]:.4g}, b={popt[1]:.4g}, c={popt[2]:.4g}, threshold={thr:.1f} mV, chi2={chi2_fixed:.2f}")
        fit_vhs = np.linspace(thr, x.max(), 400)
        for ax in axes:
            ax.plot(fit_vhs, curved_fit(fit_vhs, *popt, thr), "-", color=color, lw=1.5)
            ax.axvline(thr, ls="-", color=color, lw=0.8, alpha=0.6)

    for ax in axes:
        ax.plot([], [], "k--", label="Threshold free")
        ax.plot([], [], "k-", label="Threshold from S-curve")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.5)
        ax.set_xlabel("Vh [mV]")
        ax.set_ylabel("Mean ToT [µs]")
    axes[0].set_title("Full range", fontsize=11)
    axes[1].set_xlim(50, 125)
    axes[1].set_ylim(0, 0.8)
    axes[1].set_title("Zoomed in", fontsize=11)
    axes[0].legend()
    fig.suptitle(f"{CHIP} injection scan: free vs S-curve threshold")
    fig.tight_layout()
    out = Path(__file__).resolve().parent.parent / f"{CHIP.capitalize()}_threshold_comparison.png"
    fig.savefig(out, dpi=130)
    print(f"Saved the plot to {out}")
    plt.show()
