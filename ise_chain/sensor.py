"""Ion-selective electrode (ISE) measurement chain.

An ion-selective electrode converts ion concentration to a voltage through the
Nernst equation. This module models that sensor response, builds multi-level
test signals, and applies a sample-and-hold — the front end of a measurement
chain that feeds an ADC (see `adc.py`).
"""

from dataclasses import dataclass

import numpy as np

# Physical constants.
FARADAY = 96500.0       # C/mol
GAS_CONSTANT = 8.312    # J/(mol·K)


@dataclass(frozen=True)
class ElectrodeParams:
    """Parameters of the ion-selective electrode."""

    standard_potential_v: float = 0.2255  # E0 reference offset, V
    ion_charge: int = 2                    # z, charge number of the ion
    temperature_c: float = 20.0            # °C


def nernst_voltage(concentration, params: ElectrodeParams):
    """Electrode voltage from ion concentration via the Nernst equation.

    E = -E0 + (2.303 R T / zF) * log10(C)
    """
    t_kelvin = 273.15 + params.temperature_c
    c_safe = np.maximum(concentration, 1e-12)
    slope = (2.303 * GAS_CONSTANT * t_kelvin) / (params.ion_charge * FARADAY)
    return -params.standard_potential_v + slope * np.log10(c_safe)


def three_level_signal(n: int, low: float, mid: float, high: float) -> np.ndarray:
    """A concentration signal that steps through three levels and back."""
    sig = np.empty(n)
    q = n // 5
    sig[:q] = high
    sig[q:2 * q] = mid
    sig[2 * q:4 * q] = low
    sig[4 * q:] = high
    return sig


def staircase_signal(n: int, low: float, high: float, steps: int = 20) -> np.ndarray:
    """A rising staircase of concentration levels, framed by a baseline."""
    sig = np.full(n, high)
    start, step_len = int(n * 0.185), max(1, int(n * 0.03))
    levels = np.linspace(low, high, steps + 1)
    for j, level in enumerate(levels):
        i1 = start + j * step_len
        i2 = min(i1 + step_len, n)
        if i1 >= n:
            break
        sig[i1:i2] = level
    return sig


def sample_and_hold(signal: np.ndarray, period: int = 25,
                    delay: int = 2) -> np.ndarray:
    """Zero-order sample-and-hold: sample every `period`, hold until the next."""
    out = np.zeros_like(signal)
    for i in range(0, len(signal), period):
        k = i + delay
        if k >= len(signal):
            break
        out[i:i + period] = signal[k]
    return out
