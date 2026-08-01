# Ion-Selective Electrode Measurement Chain

Model of a complete **ion-selective electrode (ISE) measurement chain**, from the
electrochemical sensor to a digitized, calibrated concentration reading.

The chain:

```
concentration → Nernst voltage → sample & hold → ADC conditioning
              → quantization → affine calibration → concentration
```

---

## Overview

- **Sensor model** — the Nernst equation converts ion concentration to electrode
  voltage, `E = -E0 + (2.303 R T / zF) · log10(C)`.
- **Test signals** — three-level and rising-staircase concentration profiles.
- **Sample & hold** — zero-order hold sampling of the electrode voltage.
- **ADC back end** — offset/gain conditioning into the ADC range, quantization to
  a chosen bit depth, and an affine calibration mapping ADC codes back to
  concentration.

---

## Results

Nernstian response of the electrode — voltage is linear in the logarithm of
concentration, with the expected ~29 mV/decade slope for a divalent ion at 20 °C:

![Nernst response](assets/nernst_response.png)

Electrode voltage for a three-level concentration signal, before and after
sample-and-hold:

![Sample and hold](assets/sample_hold.png)

Staircase signal at different ADC resolutions, and the affine calibration mapping
ADC values back to concentration:

![ADC and calibration](assets/adc_calibration.png)

---

## Repository structure

```
ise-adc-chain/
├── ise_chain/
│   ├── sensor.py   # Nernst model, test signals, sample-and-hold
│   └── adc.py      # conditioning, quantization, affine calibration, bit weights
├── main.py         # demo: full chain end to end; writes assets/
├── assets/         # generated figures
├── requirements.txt
└── LICENSE
```

---

## Getting started

```bash
pip install -r requirements.txt
python main.py
```

Programmatic use:

```python
import numpy as np
from ise_chain.sensor import ElectrodeParams, nernst_voltage, sample_and_hold
from ise_chain.adc import ADCConfig, condition_signal, quantize

params = ElectrodeParams()
v = nernst_voltage(np.array([1e-4, 1e-3, 1e-2]), params)
conditioned, gain, offset = condition_signal(v, v.min(), v.max(), adc_max=5.0)
codes = quantize(conditioned, ADCConfig(bits=8))
```

---

## Notes

Dependency-light (NumPy + Matplotlib). Electrode constants (`standard_potential_v`,
`ion_charge`, `temperature_c`) and ADC parameters (`v_min`, `v_max`, `bits`) are
grouped in small dataclasses so the chain can be adapted to a specific electrode
and converter.

---

## License

Released under the MIT License — see [LICENSE](LICENSE).
