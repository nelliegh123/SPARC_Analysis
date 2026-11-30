"""
The chip that s_curve.py, injection_scurve.py, iron55.py and calibrator_scurve.py use, with everything that differs between the chips.
Change CHIP to switch chip in all of them. To add a chip, copy a bundle in BUNDLES and change its values.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sparc_analyzer import SPARCAnalyser

CHIP = 'sparc13_vcasb50'  # <--- The only line to change: 'sparc7' or 'sparc13' (or 'sparc13_vcasb250', sparc13 with vcasb 250 instead of 300) (or 'sparc13_vcasb50' ... 'sparc13_vcasb350' in steps of 25, see the bottom)

BUNDLES = {
    'sparc7': SimpleNamespace(
        chip='sparc7', name='Sparc7',
        settings="vcasb360_ireset70_vcasn400_ibias700_idb300",  
        masked_pixels=[(26, 2), (18, 6)],
        # Injection
        lower_limit=80, upper_limit=15000,
        # S-curve
        n_injections=10000,
        event_split=100e3,  # [ns]
        # Iron55
        iron_run=0,
        iron_xrange=(0, 14),
        iron_tot_bins=np.linspace(0, 14, 112),
        iron_lower_limit=4,
        c_ratio_limits=(1.07, 1.15),  # The double Gaussian failed if K-beta / K-alpha (in ToT) is outside these limits, then the second single Gaussian is used. The expected ratio is 1780 / 1610 = 1.106
        # Plot limits in calibrator_scurve.py
        entries_ylim=(0, 1.15*1e6),  # Charge distribution, linear y axis
        charge_xlim=(0, 1400), tot_ylim=(0, 10),  # ToT vs injected charge
        zoom_xlim=(70, 140), zoom_ylim=(0, 0.8),  # Its zoom window
        # Plot limits in s_curve.py (were XLIM and XLIM_ELECTRONS there)
        scurve_xlim=(0, 150), scurve_xlim_electrons=(0, 165),  # [mV], [e]
        # Plot limits in injection_scurve.py, ToT vs Vh. The ToT limits are tot_ylim and zoom_ylim
        vh_xlim=(0, 1300), zoom_vh_xlim=(60, 140)),  # [mV]


    'sparc13': SimpleNamespace(
        chip='sparc13', name='Sparc13',
        settings="vcasb300_ireset7_vcasn300_ibias100_idb200",  #Sparc13
        masked_pixels=[],
        # Injection
        lower_limit=200, upper_limit=150000,
        # S-curve
        n_injections=10000,
        event_split=100e3,  # [ns]
        # Iron55
        iron_run=1,
        iron_xrange=(0, 70 * 129 / 99),
        iron_tot_bins=np.linspace(0, 70 * 129 / 99, 130),  # Up to 91.2 µs, with the same bin width as np.linspace(0, 70, 100)
        iron_lower_limit=30,  #Set this as a value in the "valley" between the left noise peak, and the actual iron peak
        c_ratio_limits=(1.07, 1.15),  # The double Gaussian failed if K-beta / K-alpha (in ToT) is outside these limits, then the second single Gaussian is used. The expected ratio is 1780 / 1610 = 1.106
        # Plot limits in calibrator_scurve.py
        entries_ylim=(0, 0.2*1e6),  # Charge distribution, linear y axis
        charge_xlim=(0, 1500), tot_ylim=(0, 60),  # ToT vs injected charge
        zoom_xlim=(70, 160), zoom_ylim=(0, 5),  # Its zoom window
        # Plot limits in s_curve.py (were XLIM and XLIM_ELECTRONS there)
        scurve_xlim=(0, 150), scurve_xlim_electrons=(0, 165),  # [mV], [e]
        # Plot limits in injection_scurve.py, ToT vs Vh. The ToT limits are tot_ylim and zoom_ylim
        vh_xlim=(0, 1300), zoom_vh_xlim=(60, 150)),  # [mV]

    # Sparc13 with vcasb 250. The same data folders as sparc13, so compare_vcasb.py and the caches work as for sparc13 (the cache names have the settings in them)
    # Compared to vcasb 300: the thresholds are ~25 mV higher (83-127 mV), C is lower (~0.96 instead of ~1.18 e/mV), the Fe peak is at the same ToT (~50 µs) and there are 2.8 times more iron55 hits
    'sparc13_vcasb250': SimpleNamespace(
        chip='sparc13', name='Sparc13-vcasb250',  # A '-' and not a '_', the titles are typeset by LaTeX
        settings="vcasb250_ireset7_vcasn300_ibias100_idb200",
        masked_pixels=[],
        # Injection
        lower_limit=200, upper_limit=150000,
        # S-curve
        n_injections=10000,
        event_split=100e3,  # [ns]
        # Iron55
        iron_run=0,
        iron_xrange=(0, 70 * 129 / 99),
        iron_tot_bins=np.linspace(0, 70 * 129 / 99, 130),  # Up to 91.2 µs, with the same bin width as np.linspace(0, 70, 100)
        iron_lower_limit=30,  # The valley between the noise peak and the iron peak is at ~30 µs, the same as for vcasb 300
        c_ratio_limits=(1.07, 1.15),  # The double Gaussian failed if K-beta / K-alpha (in ToT) is outside these limits, then the second single Gaussian is used. The expected ratio is 1780 / 1610 = 1.106
        # Plot limits in calibrator_scurve.py
        entries_ylim=(0, 0.6*1e6),  # Charge distribution, linear y axis. 2.8 times sparc13, for the 2.8 times more hits
        charge_xlim=(0, 1300), tot_ylim=(0, 55),  # ToT vs injected charge. 1200 mV is ~1160 e, the highest mean ToT is 51 µs
        zoom_xlim=(75, 150), zoom_ylim=(0, 4),  # Its zoom window. The thresholds are 80-120 e, the mean ToT up to 140 mV is at most 3.6 µs
        # Plot limits in s_curve.py (were XLIM and XLIM_ELECTRONS there)
        scurve_xlim=(0, 150), scurve_xlim_electrons=(0, 165),  # [mV], [e]
        # Plot limits in injection_scurve.py, ToT vs Vh. The ToT limits are tot_ylim and zoom_ylim
        vh_xlim=(0, 1300), zoom_vh_xlim=(80, 150)),  # [mV] The first points in the fits are at 96-141 mV
}


# The vcasb scan of sparc13: one bundle per vcasb, 'sparc13_vcasb50' ... 'sparc13_vcasb350'.
# The same as sparc13 except the settings, and all plot limits are None: worked out from the data, as the thresholds change a lot with vcasb.
# Once a scan is done, plot limits can be set by hand like for 'sparc13_vcasb250', e.g. BUNDLES['sparc13_vcasb50'].zoom_vh_xlim = (240, 320)
SPARC13_VCASBS = range(50, 351, 25)  # [mV] The vcasb values that have an iron55 run in data/sparc13/iron55
def sparc13_vcasb(vcasb):
    return SimpleNamespace(
        chip='sparc13', name=f'Sparc13-vcasb{vcasb}',
        settings=f"vcasb{vcasb}_ireset7_vcasn300_ibias100_idb200",
        masked_pixels=[],
        # Injection
        lower_limit=200, upper_limit=150000,
        # S-curve
        n_injections=10000,
        event_split=100e3,  # [ns]
        # Iron55
        iron_run=1 if vcasb == 300 else 0,  # vcasb 300 only has run 1
        iron_xrange=(0, 70 * 129 / 99),
        iron_tot_bins=np.linspace(0, 70 * 129 / 99, 130),  # Up to 91.2 µs, with the same bin width as np.linspace(0, 70, 100)
        iron_lower_limit=30,  # The valley between the noise peak and the iron peak, ~30 µs for vcasb 250 and 300. Check it in the iron55 plot for the other vcasb
        c_ratio_limits=(1.07, 1.15),  # The double Gaussian failed if K-beta / K-alpha (in ToT) is outside these limits, then the second single Gaussian is used. The expected ratio is 1780 / 1610 = 1.106
        # Plot limits, None is automatic (from the data)
        entries_ylim=None, charge_xlim=None, tot_ylim=None, zoom_xlim=None, zoom_ylim=None,
        scurve_xlim=None, scurve_xlim_electrons=None,
        vh_xlim=None, zoom_vh_xlim=None)

BUNDLES['sparc13_vcasb300'] = BUNDLES['sparc13']  # The same as 'sparc13', with its own limits. Before the loop, so the loop does not replace it
for vcasb in SPARC13_VCASBS:
    BUNDLES.setdefault(f'sparc13_vcasb{vcasb}', sparc13_vcasb(vcasb))  # setdefault: 'sparc13_vcasb250' and 'sparc13_vcasb300' keep their own limits above

chip = BUNDLES[CHIP]
CHIP = chip.chip  # From here on the chip itself, so 'sparc13' also for 'sparc13_vcasb250'. The folders below use it
CHIP_NAME = chip.name  # For the plot titles and file names

DATA_ROOT = Path(__file__).resolve().parent.parent / "../Stephan/data" / CHIP
DATA_DIR = DATA_ROOT / "injection"
IRON_FILE = DATA_ROOT / "iron55" / f"data_{chip.settings}_run_{chip.iron_run}.raw"

PLOT_DIR = Path(__file__).resolve().parent.parent / "sparcPlots" / CHIP
PLOT_DIR.mkdir(parents=True, exist_ok=True)

SPARCAnalyser.masked_pixels = chip.masked_pixels
