# Scaling results

Machine: macOS-27.0.1-arm64-arm-64bit-Mach-O, 10 cores, Python 3.14.8
pandas 3.1.2, numpy 2.4.6

Seconds per step (median of 20 for the prediction). Sizes above the real dataset (100,000 rows) are resampled from it with noise on `bmi`.

| Step | 10,000 rows | 100,000 rows | 1,000,000 rows | Growth, 10,000 to 1,000,000 rows |
|---|---|---|---|---|
| load | 0.011 | 0.061 | 0.721 | 66.1x |
| clean | 0.022 | 0.142 | 1.452 | 66.8x |
| split | 0.026 | 0.106 | 1.262 | 48.5x |
| load + clean + split | 0.059 | 0.310 | 3.435 | 58.5x |
| train | 17.287 | 81.278 | 307.120 | 17.8x |
| evaluate (test set) | 0.103 | 0.885 | 9.866 | 95.9x |
| feature importance | 2.385 | 7.540 | 11.372 | 4.8x |
| predict (one click) | 0.047 | 0.131 | 0.054 | 1.1x |
| rows after cleaning | 10,000 | 100,000 | 1,000,000 | |

## Performance budget at 100,000 rows

| Step | Budget (s) | Measured (s) | Met? |
|---|---|---|---|
| load + clean + split | 10 | 0.310 | yes |
| train | 180 | 81.278 | yes |
| predict (one click) | 1 | 0.131 | yes |
