# Scaling results

Machine: macOS-27.0.1-arm64-arm-64bit-Mach-O, 10 cores, Python 3.14.8
pandas 3.1.2, numpy 2.4.6

Seconds per step (median of 20 for the prediction). Sizes above the real dataset (100,000 rows) are resampled from it with noise on `bmi`.

| Step | 10,000 rows | 100,000 rows | 1,000,000 rows | Growth, 10,000 to 1,000,000 rows |
|---|---|---|---|---|
| load | 0.010 | 0.064 | 0.492 | 49.2x |
| clean | 0.020 | 0.147 | 1.404 | 68.8x |
| validate | 0.004 | 0.019 | 0.152 | 37.9x |
| split | 0.025 | 0.102 | 1.226 | 49.4x |
| load + clean + validate + split | 0.059 | 0.332 | 3.274 | 55.3x |
| train | 8.940 | 42.561 | 291.810 | 32.6x |
| evaluate (test set) | 0.063 | 0.868 | 8.466 | 134.3x |
| feature importance | 1.359 | 3.212 | 4.615 | 3.4x |
| predict (one click) | 0.023 | 0.044 | 0.090 | 3.9x |
| rows after cleaning | 10,000 | 100,000 | 1,000,000 | |

## Performance budget at 100,000 rows

| Step | Budget (s) | Measured (s) | Met? |
|---|---|---|---|
| load + clean + validate + split | 10 | 0.332 | yes |
| train | 180 | 42.561 | yes |
| predict (one click) | 1 | 0.044 | yes |
