"""ADC conditioning: offset/gain, quantization, and affine calibration.

The electrode voltage must be scaled into the ADC input range, quantized to a
finite number of bits, and then mapped back to concentration through a
calibration fit. This module covers that back end.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ADCConfig:
    """ADC full-scale range and resolution."""

    v_min: float = 0.0
    v_max: float = 5.0
    bits: int = 11


def condition_signal(voltage: np.ndarray, x_min: float, x_max: float,
                     adc_max: float = 5.0):
    """Affine-map a voltage span [x_min, x_max] onto [0, adc_max].

    Returns (conditioned, gain, offset).
    """
    span = (x_max - x_min) or 1.0
    gain = adc_max / span
    offset = -x_min * gain
    return voltage * gain + offset, gain, offset


def quantize(signal: np.ndarray, config: ADCConfig) -> np.ndarray:
    """Quantize a signal to the ADC's resolution over its full-scale range."""
    levels = 2 ** config.bits - 1
    clipped = np.clip(signal, config.v_min, config.v_max)
    codes = np.round((clipped - config.v_min) / (config.v_max - config.v_min) * levels)
    return config.v_min + codes / levels * (config.v_max - config.v_min)


def affine_fit(x: np.ndarray, y: np.ndarray):
    """Least-squares affine fit y ~ a*x + b. Returns (a, b, r2)."""
    a, b = np.polyfit(x, y, 1)
    y_hat = a * x + b
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2) or 1.0
    r2 = 1.0 - ss_res / ss_tot
    return float(a), float(b), float(r2)


def bit_weights(config: ADCConfig) -> np.ndarray:
    """Voltage weight of each ADC bit (LSB..MSB)."""
    lsb = (config.v_max - config.v_min) / (2 ** config.bits - 1)
    return lsb * 2 ** np.arange(config.bits)
