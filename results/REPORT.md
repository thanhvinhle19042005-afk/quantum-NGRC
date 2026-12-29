# Benchmark Report: Classical RC vs. Quantum NGRC on All 5 mmWave-ARoF Datasets

- **Tổng thời gian chạy toàn bộ benchmark:** 62.49 phút (3749.2 giây)
- **Thiết kế đánh giá đa lần chạy:** `5` runs độc lập trên **Protocol A (Random 70/30, OFC 2026)** + `5` folds trên **Protocol B (Strict Chronological Non-Overlapping Blocked CV)**
- **Phạm vi dữ liệu:** Đầy đủ **5 bộ mmWave-ARoF** trong thư mục `datasets/` (`10km_16QAM_28_3`, `1m_64QAM_28_3`, `10km_64QAM_28_3`, `10km_64QAM_28_7`, `10km_64QAM_28_7_2sps`)

## 1. Thiết kế đảm bảo công bằng (Fairness Protocol)

1. **Khớp dung lượng tầng đọc 1-1 (`n_features` & `n_params`):**
   - **Tier 1 (Quad-Matched, S=2):** `u=21` (1-SPS, `F=946`, `1,892` tham số) và `u=11` (2-SPS, `F=1,035`, `2,070` tham số).
   - **Tier 2 (Cubic-Matched, S=3):** `u=11` (1-SPS, `F=2,047`, `4,094` tham số) và `u=5` (2-SPS, `F=1,561`, `3,122` tham số).
2. **Chung bộ giải Ridge Regression:** Cả hai thuật toán dùng chung tích lũy ma trận Gram (BLAS `dgemm`) + phân rã Cholesky (không phạt bias).
3. **Tinh chỉnh siêu tham số chỉ trên tập Train (Zero Test Leakage):** Q-NGRC, Classical RC-Windowed và Classical ESN-Temporal đều được tinh chỉnh trên cùng tập validation nội bộ trích từ Train.
4. **Kiểm định thống kê bắt cặp:** Báo cáo `Mean ± SD`, **Paired t-test** và **Wilcoxon signed-rank** trên đúng cùng các phân chia dữ liệu.

## 2. Kết quả Protocol A — Random 70/30 Split (5 Runs độc lập, Mean ± SD)

| Dataset | Model | Features (Params) | EVM (%) Mean ± SD | BER Mean ± SD | R² Mean | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| `10km_16QAM_28_3` | Q-NGRC Linear (S=0) | 43 (86) | 9.421 ± 0.021 | 2.501e-05 ± 1.3e-05 | 0.99113 | 0.17 |
| `10km_16QAM_28_3` | Classical RC-Windowed (Quad-Matched) | 946 (1892) | 8.897 ± 0.015 | 8.336e-06 ± 5.9e-06 | 0.99209 | 6.65 |
| `10km_16QAM_28_3` | Q-NGRC Quad (S=2) | 946 (1892) | 8.772 ± 0.026 | 8.336e-06 ± 5.9e-06 | 0.99231 | 4.29 |
| `10km_16QAM_28_3` | Classical RC-Windowed (Cubic-Matched) | 2047 (4094) | 9.387 ± 0.027 | 8.335e-06 ± 1.0e-05 | 0.99119 | 23.77 |
| `10km_16QAM_28_3` | Q-NGRC Cubic (S=3) | 2047 (4094) | 8.829 ± 0.035 | 6.668e-06 ± 7.0e-06 | 0.99221 | 14.19 |
| `1m_64QAM_28_3` | Q-NGRC Linear (S=0) | 43 (86) | 19.400 ± 0.038 | 7.981e-02 ± 6.0e-04 | 0.96237 | 0.14 |
| `1m_64QAM_28_3` | Classical RC-Windowed (Quad-Matched) | 946 (1892) | 19.384 ± 0.038 | 7.960e-02 ± 5.7e-04 | 0.96243 | 5.58 |
| `1m_64QAM_28_3` | Q-NGRC Quad (S=2) | 946 (1892) | 19.355 ± 0.034 | 7.940e-02 ± 4.3e-04 | 0.96254 | 3.37 |
| `1m_64QAM_28_3` | Classical RC-Windowed (Cubic-Matched) | 2047 (4094) | 18.210 ± 0.115 | 7.173e-02 ± 1.0e-03 | 0.96684 | 18.69 |
| `1m_64QAM_28_3` | Q-NGRC Cubic (S=3) | 2047 (4094) | 16.936 ± 0.051 | 6.091e-02 ± 3.3e-04 | 0.97132 | 11.71 |
| `10km_64QAM_28_3` | Q-NGRC Linear (S=0) | 43 (86) | 19.822 ± 0.045 | 8.364e-02 ± 3.7e-04 | 0.96071 | 0.19 |
| `10km_64QAM_28_3` | Classical RC-Windowed (Quad-Matched) | 946 (1892) | 19.805 ± 0.046 | 8.357e-02 ± 4.5e-04 | 0.96078 | 6.31 |
| `10km_64QAM_28_3` | Q-NGRC Quad (S=2) | 946 (1892) | 19.763 ± 0.046 | 8.341e-02 ± 4.1e-04 | 0.96095 | 3.75 |
| `10km_64QAM_28_3` | Classical RC-Windowed (Cubic-Matched) | 2047 (4094) | 17.917 ± 0.095 | 6.930e-02 ± 6.4e-04 | 0.96790 | 21.38 |
| `10km_64QAM_28_3` | Q-NGRC Cubic (S=3) | 2047 (4094) | 16.500 ± 0.050 | 5.616e-02 ± 4.8e-04 | 0.97278 | 13.55 |
| `10km_64QAM_28_7` | Q-NGRC Linear (S=0) | 43 (86) | 19.177 ± 0.062 | 7.606e-02 ± 2.2e-04 | 0.96321 | 0.15 |
| `10km_64QAM_28_7` | Classical RC-Windowed (Quad-Matched) | 946 (1892) | 19.061 ± 0.059 | 7.541e-02 ± 1.9e-04 | 0.96366 | 5.51 |
| `10km_64QAM_28_7` | Q-NGRC Quad (S=2) | 946 (1892) | 18.965 ± 0.055 | 7.544e-02 ± 2.7e-04 | 0.96402 | 3.56 |
| `10km_64QAM_28_7` | Classical RC-Windowed (Cubic-Matched) | 2047 (4094) | 17.512 ± 0.102 | 6.489e-02 ± 5.8e-04 | 0.96933 | 20.85 |
| `10km_64QAM_28_7` | Q-NGRC Cubic (S=3) | 2047 (4094) | 15.749 ± 0.061 | 5.033e-02 ± 4.9e-04 | 0.97519 | 11.67 |
| `10km_64QAM_28_7_2sps` | Q-NGRC Linear (S=0) | 45 (90) | 10.379 ± 0.021 | 1.263e-02 ± 1.7e-04 | 0.98923 | 0.14 |
| `10km_64QAM_28_7_2sps` | Classical RC-Windowed (Quad-Matched) | 1035 (2070) | 9.441 ± 0.033 | 7.776e-03 ± 1.6e-04 | 0.99109 | 5.93 |
| `10km_64QAM_28_7_2sps` | Q-NGRC Quad (S=2) | 1035 (2070) | 9.906 ± 0.024 | 1.013e-02 ± 1.0e-04 | 0.99019 | 3.65 |
| `10km_64QAM_28_7_2sps` | Classical RC-Windowed (Cubic-Matched) | 1561 (3122) | 8.680 ± 0.043 | 4.547e-03 ± 1.4e-04 | 0.99247 | 12.71 |
| `10km_64QAM_28_7_2sps` | Q-NGRC Cubic (S=3) | 1561 (3122) | 8.502 ± 0.037 | 3.746e-03 ± 2.2e-04 | 0.99277 | 7.96 |

## 3. Kết quả Protocol B — Strict Chronological 5-Fold Blocked CV (Zero Window Overlap)

| Dataset | Model | Features (Params) | EVM (%) Mean ± SD | BER Mean ± SD | R² Mean | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| `10km_16QAM_28_3` | Classical ESN-Temporal (Quad-Matched) | 946 (1892) | 28.769 ± 0.566 | 5.554e-02 ± 3.4e-03 | 0.91715 | 16.21 |
| `10km_16QAM_28_3` | Classical RC-Windowed (Quad-Matched) | 946 (1892) | 8.990 ± 0.533 | 1.000e-05 ± 1.0e-05 | 0.99190 | 6.60 |
| `10km_16QAM_28_3` | Q-NGRC Quad (S=2) | 946 (1892) | 8.866 ± 0.529 | 1.250e-05 ± 1.3e-05 | 0.99212 | 5.15 |
| `10km_16QAM_28_3` | Classical RC-Windowed (Cubic-Matched) | 2047 (4094) | 9.411 ± 0.535 | 7.502e-06 ± 1.1e-05 | 0.99112 | 24.61 |
| `10km_16QAM_28_3` | Q-NGRC Cubic (S=3) | 2047 (4094) | 8.875 ± 0.502 | 1.000e-05 ± 1.4e-05 | 0.99211 | 14.32 |
| `1m_64QAM_28_3` | Classical ESN-Temporal (Quad-Matched) | 946 (1892) | 33.353 ± 0.891 | 1.774e-01 ± 5.6e-03 | 0.88866 | 8.54 |
| `1m_64QAM_28_3` | Classical RC-Windowed (Quad-Matched) | 946 (1892) | 19.707 ± 0.693 | 8.209e-02 ± 6.0e-03 | 0.96112 | 7.79 |
| `1m_64QAM_28_3` | Q-NGRC Quad (S=2) | 946 (1892) | 19.663 ± 0.682 | 8.200e-02 ± 6.2e-03 | 0.96130 | 4.04 |
| `1m_64QAM_28_3` | Classical RC-Windowed (Cubic-Matched) | 2047 (4094) | 18.611 ± 0.861 | 7.511e-02 ± 7.2e-03 | 0.96530 | 22.31 |
| `1m_64QAM_28_3` | Q-NGRC Cubic (S=3) | 2047 (4094) | 17.332 ± 0.943 | 6.439e-02 ± 7.7e-03 | 0.96988 | 14.49 |
| `10km_64QAM_28_3` | Classical ESN-Temporal (Quad-Matched) | 946 (1892) | 31.431 ± 0.368 | 1.645e-01 ± 2.3e-03 | 0.90117 | 30.89 |
| `10km_64QAM_28_3` | Classical RC-Windowed (Quad-Matched) | 946 (1892) | 19.864 ± 0.289 | 8.401e-02 ± 2.9e-03 | 0.96053 | 24.03 |
| `10km_64QAM_28_3` | Q-NGRC Quad (S=2) | 946 (1892) | 19.800 ± 0.294 | 8.367e-02 ± 2.6e-03 | 0.96079 | 10.25 |
| `10km_64QAM_28_3` | Classical RC-Windowed (Cubic-Matched) | 2047 (4094) | 18.004 ± 0.466 | 6.949e-02 ± 4.0e-03 | 0.96756 | 37.52 |
| `10km_64QAM_28_3` | Q-NGRC Cubic (S=3) | 2047 (4094) | 16.626 ± 0.533 | 5.728e-02 ± 4.4e-03 | 0.97233 | 21.49 |
| `10km_64QAM_28_7` | Classical ESN-Temporal (Quad-Matched) | 946 (1892) | 26.021 ± 0.403 | 1.213e-01 ± 2.3e-03 | 0.93225 | 11.38 |
| `10km_64QAM_28_7` | Classical RC-Windowed (Quad-Matched) | 946 (1892) | 19.126 ± 0.221 | 7.613e-02 ± 1.7e-03 | 0.96340 | 7.57 |
| `10km_64QAM_28_7` | Q-NGRC Quad (S=2) | 946 (1892) | 19.000 ± 0.221 | 7.572e-02 ± 1.8e-03 | 0.96388 | 5.54 |
| `10km_64QAM_28_7` | Classical RC-Windowed (Cubic-Matched) | 2047 (4094) | 17.618 ± 0.178 | 6.570e-02 ± 1.7e-03 | 0.96895 | 30.01 |
| `10km_64QAM_28_7` | Q-NGRC Cubic (S=3) | 2047 (4094) | 15.824 ± 0.232 | 5.092e-02 ± 2.0e-03 | 0.97495 | 17.77 |
| `10km_64QAM_28_7_2sps` | Classical ESN-Temporal (Quad-Matched) | 1035 (2070) | 9.936 ± 0.202 | 9.962e-03 ± 1.1e-03 | 0.99012 | 9.15 |
| `10km_64QAM_28_7_2sps` | Classical RC-Windowed (Quad-Matched) | 1035 (2070) | 9.574 ± 0.238 | 8.305e-03 ± 1.2e-03 | 0.99083 | 6.81 |
| `10km_64QAM_28_7_2sps` | Q-NGRC Quad (S=2) | 1035 (2070) | 10.036 ± 0.228 | 1.078e-02 ± 1.3e-03 | 0.98992 | 3.96 |
| `10km_64QAM_28_7_2sps` | Classical RC-Windowed (Cubic-Matched) | 1561 (3122) | 8.825 ± 0.201 | 5.052e-03 ± 7.7e-04 | 0.99221 | 15.44 |
| `10km_64QAM_28_7_2sps` | Q-NGRC Cubic (S=3) | 1561 (3122) | 8.654 ± 0.201 | 4.282e-03 ± 7.1e-04 | 0.99251 | 9.85 |

## 4. Kiểm định thống kê bắt cặp (Paired Statistical Tests: Q-NGRC vs. Classical RC)

> $\Delta\text{EVM} = \text{EVM}_{\text{Q-NGRC}} - \text{EVM}_{\text{Classical RC}}$ (giá trị **âm** nghĩa là Q-NGRC tốt hơn).

| Dataset | Protocol | Comparison (Matched Features) | Q-NGRC EVM (%) | Classical RC EVM (%) | ΔEVM (%) Mean ± SD | Paired t-test p | Q-NGRC Wins | Winner |
|---|---|---|---:|---:|---:|---:|---:|---|
| `10km_16QAM_28_3` | `chrono_5fold` | Q-NGRC Quad (S=2) vs Classical RC-Windowed (Quad-Matched) (F=946) | 8.866 | 8.990 | -0.123 ± 0.011 | 1.54e-05 | 5/5 | **Q-NGRC** |
| `10km_16QAM_28_3` | `chrono_5fold` | Q-NGRC Quad (S=2) vs Classical ESN-Temporal (Quad-Matched) (F=946) | 8.866 | 28.769 | -19.903 ± 0.595 | 1.92e-07 | 5/5 | **Q-NGRC** |
| `10km_16QAM_28_3` | `chrono_5fold` | Q-NGRC Cubic (S=3) vs Classical RC-Windowed (Cubic-Matched) (F=2047) | 8.875 | 9.411 | -0.536 ± 0.062 | 4.30e-05 | 5/5 | **Q-NGRC** |
| `10km_16QAM_28_3` | `random_70_30` | Q-NGRC Quad (S=2) vs Classical RC-Windowed (Quad-Matched) (F=946) | 8.772 | 8.897 | -0.124 ± 0.012 | 2.35e-05 | 5/5 | **Q-NGRC** |
| `10km_16QAM_28_3` | `random_70_30` | Q-NGRC Cubic (S=3) vs Classical RC-Windowed (Cubic-Matched) (F=2047) | 8.829 | 9.387 | -0.558 ± 0.017 | 1.91e-07 | 5/5 | **Q-NGRC** |
| `1m_64QAM_28_3` | `chrono_5fold` | Q-NGRC Quad (S=2) vs Classical RC-Windowed (Quad-Matched) (F=946) | 19.663 | 19.707 | -0.044 ± 0.012 | 0.0013 | 5/5 | **Q-NGRC** |
| `1m_64QAM_28_3` | `chrono_5fold` | Q-NGRC Quad (S=2) vs Classical ESN-Temporal (Quad-Matched) (F=946) | 19.663 | 33.353 | -13.690 ± 0.383 | 1.47e-07 | 5/5 | **Q-NGRC** |
| `1m_64QAM_28_3` | `chrono_5fold` | Q-NGRC Cubic (S=3) vs Classical RC-Windowed (Cubic-Matched) (F=2047) | 17.332 | 18.611 | -1.279 ± 0.091 | 6.08e-06 | 5/5 | **Q-NGRC** |
| `1m_64QAM_28_3` | `random_70_30` | Q-NGRC Quad (S=2) vs Classical RC-Windowed (Quad-Matched) (F=946) | 19.355 | 19.384 | -0.029 ± 0.017 | 0.0190 | 5/5 | **Q-NGRC** |
| `1m_64QAM_28_3` | `random_70_30` | Q-NGRC Cubic (S=3) vs Classical RC-Windowed (Cubic-Matched) (F=2047) | 16.936 | 18.210 | -1.274 ± 0.079 | 3.45e-06 | 5/5 | **Q-NGRC** |
| `10km_64QAM_28_3` | `chrono_5fold` | Q-NGRC Quad (S=2) vs Classical RC-Windowed (Quad-Matched) (F=946) | 19.800 | 19.864 | -0.065 ± 0.015 | 6.15e-04 | 5/5 | **Q-NGRC** |
| `10km_64QAM_28_3` | `chrono_5fold` | Q-NGRC Quad (S=2) vs Classical ESN-Temporal (Quad-Matched) (F=946) | 19.800 | 31.431 | -11.631 ± 0.493 | 7.73e-07 | 5/5 | **Q-NGRC** |
| `10km_64QAM_28_3` | `chrono_5fold` | Q-NGRC Cubic (S=3) vs Classical RC-Windowed (Cubic-Matched) (F=2047) | 16.626 | 18.004 | -1.378 ± 0.067 | 1.37e-06 | 5/5 | **Q-NGRC** |
| `10km_64QAM_28_3` | `random_70_30` | Q-NGRC Quad (S=2) vs Classical RC-Windowed (Quad-Matched) (F=946) | 19.763 | 19.805 | -0.041 ± 0.019 | 0.0083 | 5/5 | **Q-NGRC** |
| `10km_64QAM_28_3` | `random_70_30` | Q-NGRC Cubic (S=3) vs Classical RC-Windowed (Cubic-Matched) (F=2047) | 16.500 | 17.917 | -1.417 ± 0.068 | 1.24e-06 | 5/5 | **Q-NGRC** |
| `10km_64QAM_28_7` | `chrono_5fold` | Q-NGRC Quad (S=2) vs Classical RC-Windowed (Quad-Matched) (F=946) | 19.000 | 19.126 | -0.126 ± 0.037 | 0.0017 | 5/5 | **Q-NGRC** |
| `10km_64QAM_28_7` | `chrono_5fold` | Q-NGRC Quad (S=2) vs Classical ESN-Temporal (Quad-Matched) (F=946) | 19.000 | 26.021 | -7.022 ± 0.264 | 4.78e-07 | 5/5 | **Q-NGRC** |
| `10km_64QAM_28_7` | `chrono_5fold` | Q-NGRC Cubic (S=3) vs Classical RC-Windowed (Cubic-Matched) (F=2047) | 15.824 | 17.618 | -1.794 ± 0.065 | 4.06e-07 | 5/5 | **Q-NGRC** |
| `10km_64QAM_28_7` | `random_70_30` | Q-NGRC Quad (S=2) vs Classical RC-Windowed (Quad-Matched) (F=946) | 18.965 | 19.061 | -0.096 ± 0.018 | 3.10e-04 | 5/5 | **Q-NGRC** |
| `10km_64QAM_28_7` | `random_70_30` | Q-NGRC Cubic (S=3) vs Classical RC-Windowed (Cubic-Matched) (F=2047) | 15.749 | 17.512 | -1.762 ± 0.133 | 7.65e-06 | 5/5 | **Q-NGRC** |
| `10km_64QAM_28_7_2sps` | `chrono_5fold` | Q-NGRC Quad (S=2) vs Classical RC-Windowed (Quad-Matched) (F=1035) | 10.036 | 9.574 | +0.462 ± 0.030 | 4.00e-06 | 0/5 | **Classical RC** |
| `10km_64QAM_28_7_2sps` | `chrono_5fold` | Q-NGRC Quad (S=2) vs Classical ESN-Temporal (Quad-Matched) (F=1035) | 10.036 | 9.936 | +0.100 ± 0.089 | 0.0666 | 1/5 | **Classical RC** |
| `10km_64QAM_28_7_2sps` | `chrono_5fold` | Q-NGRC Cubic (S=3) vs Classical RC-Windowed (Cubic-Matched) (F=1561) | 8.654 | 8.825 | -0.171 ± 0.019 | 3.76e-05 | 5/5 | **Q-NGRC** |
| `10km_64QAM_28_7_2sps` | `random_70_30` | Q-NGRC Quad (S=2) vs Classical RC-Windowed (Quad-Matched) (F=1035) | 9.906 | 9.441 | +0.465 ± 0.034 | 7.01e-06 | 0/5 | **Classical RC** |
| `10km_64QAM_28_7_2sps` | `random_70_30` | Q-NGRC Cubic (S=3) vs Classical RC-Windowed (Cubic-Matched) (F=1561) | 8.502 | 8.680 | -0.178 ± 0.014 | 8.67e-06 | 5/5 | **Q-NGRC** |

## 5. Độ bền nhiễu quang học (Werner Visibility) & Hiệu quả Pilot trên `10km_16QAM_28_3`

### 5.1. Quét độ rõ giao thoa quang học $V$ (Q-NGRC Quad, $u=21, S=2, \alpha=10^{-3}$)

| Optical Visibility $V$ | EVM (%) | Raw-Bit BER | Bit Errors |
|---:|---:|---:|---:|
| 1.000 | 8.795 | 0 | 0 |
| 0.999 | 8.796 | 0 | 0 |
| 0.995 | 8.799 | 0 | 0 |
| 0.990 | 8.802 | 0 | 0 |
| 0.950 | 8.838 | 0 | 0 |

### 5.2. Quét ngân sách Pilot huấn luyện $N_{\text{tr}}$ (Q-NGRC Quad, $u=21, S=2, \alpha=10^{-3}$)

| Training Symbols $N_{\text{tr}}$ | EVM (%) | Raw-Bit BER | Bit Errors |
|---:|---:|---:|---:|
| 2,000 | 11.947 | 1.751e-04 | 21 |
| 5,000 | 9.683 | 0 | 0 |
| 10,000 | 9.203 | 8.336e-06 | 1 |
| 30,000 | 8.882 | 0 | 0 |
| 69,979 | 8.795 | 0 | 0 |

## 6. Siêu tham số đã tinh chỉnh trên tập Train (Locked Hyperparameters)

```json
{
  "10km_16QAM_28_3": {
    "qngrc_quad": {
      "ridge_alpha": 0.01,
      "val_mse": 0.0034860623850353073
    },
    "qngrc_cubic": {
      "ridge_alpha": 0.01,
      "val_mse": 0.004054516634831026
    },
    "crc_win_quad": {
      "n_reservoir": 903,
      "input_scale": 0.08,
      "spectral_radius": 0.85,
      "ridge_alpha": 0.01,
      "val_mse": 0.003450080147924794
    },
    "crc_win_cubic": {
      "n_reservoir": 2024,
      "input_scale": 0.08,
      "spectral_radius": 0.85,
      "ridge_alpha": 0.0001,
      "val_mse": 0.004600972307925049
    },
    "crc_temporal_quad": {
      "n_reservoir": 945,
      "input_scale": 0.2,
      "spectral_radius": 0.82,
      "leak_rate": 0.9,
      "ridge_alpha": 0.01,
      "val_mse": 0.051112473808855904
    }
  },
  "1m_64QAM_28_3": {
    "qngrc_quad": {
      "ridge_alpha": 1.0,
      "val_mse": 0.018814158549465956
    },
    "qngrc_cubic": {
      "ridge_alpha": 0.01,
      "val_mse": 0.015642885712901938
    },
    "crc_win_quad": {
      "n_reservoir": 903,
      "input_scale": 0.08,
      "spectral_radius": 0.5,
      "ridge_alpha": 10.0,
      "val_mse": 0.01688919684420668
    },
    "crc_win_cubic": {
      "n_reservoir": 2024,
      "input_scale": 0.08,
      "spectral_radius": 0.5,
      "ridge_alpha": 1e-05,
      "val_mse": 0.01829477183773095
    },
    "crc_temporal_quad": {
      "n_reservoir": 945,
      "input_scale": 0.2,
      "spectral_radius": 0.82,
      "leak_rate": 0.9,
      "ridge_alpha": 0.01,
      "val_mse": 0.061824151938900535
    }
  },
  "10km_64QAM_28_3": {
    "qngrc_quad": {
      "ridge_alpha": 1.0,
      "val_mse": 0.02139610593181125
    },
    "qngrc_cubic": {
      "ridge_alpha": 0.01,
      "val_mse": 0.016484935274472572
    },
    "crc_win_quad": {
      "n_reservoir": 903,
      "input_scale": 0.08,
      "spectral_radius": 0.5,
      "ridge_alpha": 10.0,
      "val_mse": 0.0193557069952895
    },
    "crc_win_cubic": {
      "n_reservoir": 2024,
      "input_scale": 0.08,
      "spectral_radius": 0.5,
      "ridge_alpha": 1e-05,
      "val_mse": 0.01946323906468584
    },
    "crc_temporal_quad": {
      "n_reservoir": 945,
      "input_scale": 0.2,
      "spectral_radius": 0.82,
      "leak_rate": 0.9,
      "ridge_alpha": 0.01,
      "val_mse": 0.05465050665002728
    }
  },
  "10km_64QAM_28_7": {
    "qngrc_quad": {
      "ridge_alpha": 1.0,
      "val_mse": 0.01974264303216397
    },
    "qngrc_cubic": {
      "ridge_alpha": 0.001,
      "val_mse": 0.015630442985998024
    },
    "crc_win_quad": {
      "n_reservoir": 903,
      "input_scale": 0.08,
      "spectral_radius": 0.5,
      "ridge_alpha": 1.0,
      "val_mse": 0.018302962640189168
    },
    "crc_win_cubic": {
      "n_reservoir": 2024,
      "input_scale": 0.08,
      "spectral_radius": 0.5,
      "ridge_alpha": 1e-05,
      "val_mse": 0.019568191327268485
    },
    "crc_temporal_quad": {
      "n_reservoir": 945,
      "input_scale": 0.2,
      "spectral_radius": 0.82,
      "leak_rate": 0.9,
      "ridge_alpha": 0.01,
      "val_mse": 0.03630531079356085
    }
  },
  "10km_64QAM_28_7_2sps": {
    "qngrc_quad": {
      "ridge_alpha": 0.1,
      "val_mse": 0.005019394010341626
    },
    "qngrc_cubic": {
      "ridge_alpha": 1e-05,
      "val_mse": 0.003931789596565114
    },
    "crc_win_quad": {
      "n_reservoir": 990,
      "input_scale": 0.08,
      "spectral_radius": 0.5,
      "ridge_alpha": 0.001,
      "val_mse": 0.004774574343160757
    },
    "crc_win_cubic": {
      "n_reservoir": 1540,
      "input_scale": 0.08,
      "spectral_radius": 0.5,
      "ridge_alpha": 1e-05,
      "val_mse": 0.004043432037291345
    },
    "crc_temporal_quad": {
      "n_reservoir": 1034,
      "input_scale": 0.2,
      "spectral_radius": 0.55,
      "leak_rate": 0.9,
      "ridge_alpha": 0.001,
      "val_mse": 0.0052050670417236695
    }
  }
}
```

## 7. Danh sách biểu đồ trong `plots/`

- `plots/01_evm_comparison_all_datasets.png` — So sánh EVM (Mean ± SD) trên cả 5 bộ dữ liệu (Protocol A)
- `plots/02_ber_comparison_all_datasets.png` — So sánh Raw-Bit BER (thang log) trên cả 5 bộ dữ liệu
- `plots/03_multi_run_stability_boxplots.png` — Phân bố và độ ổn định qua 5 lần chạy trên từng bộ
- `plots/04_chronological_5fold_with_temporal_esn.png` — Đánh giá theo chuỗi thời gian thực (5-Fold Blocked CV + Temporal ESN)
- `plots/05_paired_advantage_and_runtime.png` — Độ chênh lệch EVM bắt cặp và thời gian huấn luyện CPU
