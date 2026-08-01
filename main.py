"""Ion-selective electrode measurement-chain demo.

Walks the full chain: concentration -> Nernst voltage -> sample & hold ->
ADC conditioning & quantization -> affine calibration back to concentration.

Usage:
    python main.py
Figures written to assets/.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ise_chain.adc import ADCConfig, affine_fit, condition_signal, quantize
from ise_chain.sensor import (
    ElectrodeParams,
    nernst_voltage,
    sample_and_hold,
    staircase_signal,
    three_level_signal,
)

ASSETS = "assets"
N = 10000
C_LOW, C_MID, C_HIGH = 1e-4, 1e-3, 1e-2


def plot_nernst(params):
    c = np.logspace(-5, -1, 200)
    e = nernst_voltage(c, params)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogx(c, e, lw=1.9)
    ax.set_xlabel("Ion concentration (mol/L)")
    ax.set_ylabel("Electrode voltage (V)")
    ax.set_title("Nernstian response of the ion-selective electrode")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "nernst_response.png"), dpi=120)
    plt.close(fig)


def plot_sample_hold(params):
    conc = three_level_signal(N, C_LOW, C_MID, C_HIGH)
    voltage = nernst_voltage(conc, params)
    held = sample_and_hold(voltage, period=25, delay=2)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax1.plot(voltage, lw=0.9)
    ax1.set_ylabel("Voltage (V)")
    ax1.set_title("Electrode voltage for a three-level concentration signal")
    ax1.grid(True, alpha=0.3)
    ax2.plot(held, lw=0.9, color="#d62728")
    ax2.set_xlabel("Sample index")
    ax2.set_ylabel("Voltage (V)")
    ax2.set_title("After sample-and-hold")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "sample_hold.png"), dpi=120)
    plt.close(fig)


def plot_adc_quantization(params):
    conc = staircase_signal(N, C_LOW, C_HIGH, steps=20)
    voltage = nernst_voltage(conc, params)
    v_min, v_max = voltage.min(), voltage.max()
    conditioned, _, _ = condition_signal(voltage, v_min, v_max, adc_max=5.0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for bits, color in [(4, "#aaa"), (8, "#4a90d9")]:
        q = quantize(conditioned, ADCConfig(bits=bits))
        axes[0].plot(q, lw=0.9, color=color, label=f"{bits}-bit")
    axes[0].plot(conditioned, lw=1.2, color="k", alpha=0.6, label="analog")
    axes[0].set_xlabel("Sample index")
    axes[0].set_ylabel("ADC input (V)")
    axes[0].set_title("Staircase signal at different ADC resolutions")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # calibration: quantized ADC value vs. true concentration (log)
    q8 = quantize(conditioned, ADCConfig(bits=8))
    log_c = np.log10(np.maximum(conc, 1e-12))
    a, b, r2 = affine_fit(q8, log_c)
    axes[1].scatter(q8[::20], log_c[::20], s=10, alpha=0.5, label="samples")
    xs = np.linspace(q8.min(), q8.max(), 100)
    axes[1].plot(xs, a * xs + b, "r-", lw=1.8, label=f"fit (R²={r2:.4f})")
    axes[1].set_xlabel("ADC input (V)")
    axes[1].set_ylabel("log₁₀ concentration")
    axes[1].set_title("Affine calibration: ADC value → concentration")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "adc_calibration.png"), dpi=120)
    plt.close(fig)
    return r2


def main():
    os.makedirs(ASSETS, exist_ok=True)
    params = ElectrodeParams()
    plot_nernst(params)
    plot_sample_hold(params)
    r2 = plot_adc_quantization(params)

    print("ISE measurement chain:")
    print(f"  Nernst slope at 20°C, z=2: "
          f"{(2.303 * 8.312 * 293.15) / (2 * 96500) * 1000:.2f} mV/decade")
    print(f"  Calibration fit R² (8-bit ADC) = {r2:.4f}")
    print("\nFigures written to assets/.")


if __name__ == "__main__":
    main()
