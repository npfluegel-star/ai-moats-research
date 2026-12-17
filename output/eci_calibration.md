# ECI grounding of paper 1's capability units

Paper 1's law dK/dt = γ(αC)^β K^λ (1 − K/Kmax) − δ_K K has one free scale: rescaling K is equivalent to rescaling γ. That scale left the Prompt 4 lead half-life and the Prompt 5 θ unidentified. It is fixed by fitting the model's ln K path to the observed Epoch Capabilities Index (ECI) frontier, 2023-01 → 2026-12 (running max, N dates shown below), as ECI = a + b·ln K. The scale is chosen to minimize SSE (profile), and a and b by OLS.

| λ | Scale (K at 2023-01-01) | b (ECI per ln K) | SSE (model) | SSE (linear trend) | K today |
|---|---|---|---|---|---|
| 0.288 | 7.94 | 124.5 | 865 | 1406 | 12.7 |
| 0.497 | 15.8 | 102.9 | 874 | 1406 | 27.9 |
| 0.699 | 50.1 | 71.9 | 880 | 1406 | 113 |

N = 193 frontier dates. The calibrated model fits better than a linear trend at every λ. Average observed ECI frontier growth: 15.3 points/yr.

![ECI calibration](figures/eci_calibration.png)
