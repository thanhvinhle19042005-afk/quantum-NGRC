# Quantum Next-Generation Reservoir Computing (Q-NGRC) for mmWave Analog Radio-over-Fiber Equalization

**Author:** Lê Thành Vinh  
**Repository:** [thanhvinhle19042005-afk/quantum-NGRC](https://github.com/thanhvinhle19042005-afk/quantum-NGRC)

Kho mã nguồn đầy đủ bao gồm cài đặt thuật toán **Quantum Next-Generation Reservoir Computing (Q-NGRC)**, bộ chuẩn so sánh cân bằng dung lượng (**Capacity-Matched Multi-Run Benchmark**) giữa **Q-NGRC** và **Classical Reservoir Computing (Windowed RC & Recurrent Temporal ESN)** trên toàn bộ **5 bộ dữ liệu thực nghiệm mmWave Analog Radio-over-Fiber (ARoF)**, công cụ xem dữ liệu `.npz`, toàn bộ kết quả định lượng và bản thảo bài báo Springer Nature LNCS 6 trang.

---

## 1. Tổng quan thuật toán Q-NGRC

Q-NGRC (dựa trên công thức quang học của Wang et al., *arXiv:2502.16938v1*) loại bỏ nhu cầu huấn luyện lan truyền ngược (backpropagation) và ma trận hồi tiếp ngẫu nhiên của hồ chứa cổ điển bằng cách khai thác cấu trúc tích tensor lượng tử tất định:

1. **Tạo cửa sổ trượt đối xứng (Centered Sliding Window):** Gom $u$ symbol phức quanh symbol tâm $k$ thành vector thực $\mathbf{v}_k \in \mathbb{R}^{N_s}$ ($N_s = 2u$ cho 1-SPS, $N_s = 4u$ cho 2-SPS).
2. **Dịch dương trên tập Train (Train-Only Positivity Shift):** Ánh xạ các thành phần I/Q lưỡng cực vào miền dương $[0.05, 0.95]$ chỉ dựa trên cực trị của tập Train, giúp phép đo chiếu trong cơ sở tính toán bảo toàn trọn vẹn dấu I/Q mà không gây rò rỉ dữ liệu Test.
3. **Mã hóa biên độ lượng tử (Amplitude Encoding):** Chuẩn bị trạng thái tuyến tính $n_{\text{lin}} = \lceil \log_2 N_s \rceil$ qubit:
   $$|Q_{k,\text{lin}}\rangle = \frac{1}{\|\mathbf{v}_k\|_2} \sum_{i=0}^{N_s - 1} v_{k,i} |i\rangle$$
4. **Mở rộng phi tuyến bằng tích Tensor (Tensor-Product Nonlinear State):** Tạo $S$ bản sao đồng nhất của $|Q_{k,\text{lin}}\rangle$ (tổng $S \cdot n_{\text{lin}}$ qubit):
   $$|Q_{k,\text{nonlin}}^{(S)}\rangle = |Q_{k,\text{lin}}\rangle^{\otimes S}$$
   - Khi $S=2$ (**Q-NGRC Quad**): tạo không gian đơn thức bậc 2 ($6 \to 12$ qubit cho $u=21$, 1-SPS).
   - Khi $S=3$ (**Q-NGRC Cubic**): tạo đầy đủ không gian đơn thức bậc 3 ($5 \to 15$ qubit cho $u=11$, 1-SPS), triệt tiêu trực tiếp méo xuyên điều chế bậc ba trong băng (**IMD3**) của kênh quang-vô tuyến công suất cao.
5. **Đo chiếu cơ sở tính toán & Tầng đọc Ridge (Projective Measurement & Streaming Ridge Readout):** Lấy căn bậc hai xác suất Born $\sqrt{|\langle i | \psi \rangle|^2}$ (có mô hình nhiễu quang học Werner visibility $V \le 1$), tái chuẩn hóa theo $\|\mathbf{v}_k\|_2^S$, ghép thành vector đặc trưng $\mathbf{f}_k = [1, \mathbf{s}_k, \mathbf{r}_k]$ và giải ma trận trọng số đầu ra $\mathbf{W}_{\text{out}}$ ở dạng đóng bằng tích lũy ma trận Gram + Cholesky.

---

## 2. Cấu trúc kho mã nguồn (Repository Structure)

```text
quantum-NGRC/
├── README.md                              # Tài liệu hướng dẫn, kiến trúc & kết quả tổng hợp
├── requirements.txt                       # Danh sách thư viện Python (NumPy, SciPy, scikit-learn, Matplotlib)
├── qngrc_simulation.py                    # Cài đặt lõi QuantumNGRC (statevector, tensor product, Werner noise) + 3 tác vụ chuẩn (Timer, NARMA2, Lorenz63)
├── qngrc_mmwave_arof.py                   # Bộ cân bằng QuantumNGRCEqualizer (cửa sổ trượt, dịch dương, streaming Ridge) & kiểm chứng tương đương (<1e-12)
├── benchmark_crc_vs_qngrc.py              # Kịch bản đánh giá công bằng đa lần chạy: Q-NGRC vs Classical RC/ESN trên 5 bộ dữ liệu + quét Visibility & Pilot
├── utils_qam.py                           # Bộ tiện ích Gray QAM mod/demod, RMS EVM, raw-bit BER, RRC matched filter (tương thích MATLAB)
├── npz_viewer.py                          # Công cụ GUI + CLI xem cấu trúc, bảng I/Q, vẽ chòm sao và xuất CSV cho các tệp .npz
├── datasets/                              # 5 bộ dữ liệu thực nghiệm mmWave-ARoF (.npz) đã tiền xử lý
│   ├── README.md                          # Chú thích chi tiết cấu trúc khóa (keys), shape, dtype & thông số vật lý từng bộ
│   ├── 10km_16QAM_28_3.npz                # 16-QAM, 10 km, 28 GHz, 3 dBm, 1-SPS
│   ├── 1m_64QAM_28_3.npz                  # 64-QAM,  1 m,  28 GHz, 3 dBm, 1-SPS
│   ├── 10km_64QAM_28_3.npz                # 64-QAM, 10 km, 28 GHz, 3 dBm, 1-SPS
│   ├── 10km_64QAM_28_7.npz                # 64-QAM, 10 km, 28 GHz, 7 dBm, 1-SPS
│   └── 10km_64QAM_28_7_2sps.npz           # 64-QAM, 10 km, 28 GHz, 7 dBm, 2-SPS
├── results/                               # Toàn bộ kết quả định lượng và biểu đồ xuất trực tiếp từ benchmark_crc_vs_qngrc.py
│   ├── REPORT.md                          # Báo cáo Markdown chi tiết (Protocol A, Protocol B, Paired t-test, Visibility & Pilot sweeps)
│   ├── raw_runs.csv                       # Toàn bộ 250 lượt chạy độc lập (5 bộ × 2 giao thức × 5 mô hình × 5 lần chạy)
│   ├── summary_stats.csv                  # Thống kê Mean ± SD, CI95, Min/Max và thời gian huấn luyện CPU
│   ├── paired_significance.csv            # Kiểm định thống kê bắt cặp (Paired t-test & Wilcoxon signed-rank)
│   ├── full_results.json                  # Dữ liệu JSON đầy đủ (gồm cả siêu tham số đã tinh chỉnh & kết quả quét V, N_tr)
│   └── plots/                             # 5 biểu đồ độ phân giải cao (220 DPI)
│       ├── 01_evm_comparison_all_datasets.png
│       ├── 02_ber_comparison_all_datasets.png
│       ├── 03_multi_run_stability_boxplots.png
│       ├── 04_chronological_5fold_with_temporal_esn.png
│       └── 05_paired_advantage_and_runtime.png
└── paper_lncs/                            # Bản thảo bài báo 6 trang chuẩn Springer Nature LNCS (TikZ + pgfplots)
    ├── main.tex
    └── references.bib
```

---

## 3. Bộ dữ liệu thực nghiệm (`datasets/`)

Các tệp `.npz` được chuẩn bị từ bộ dữ liệu đo thực nghiệm mmWave-ARoF ([ArthurQianyiZhao/mmWave-AROF-Dataset](https://github.com/ArthurQianyiZhao/mmWave-AROF-Dataset)) sau đồng bộ khung FFT và lọc phối hợp RRC ($\alpha = 0.2$). Xem chú thích đầy đủ các khóa bên trong tại [`datasets/README.md`](datasets/README.md).

| Tập tin | Điều chế | Sợi quang | Sóng mang | Công suất PD | Lấy mẫu | Số symbol | Số bit gốc |
|---|---|---:|---:|---:|---:|---:|---:|
| `10km_16QAM_28_3.npz` | 16-QAM | 10 km | 28 GHz | 3 dBm | 1-SPS | 99,990 | 400,000 |
| `1m_64QAM_28_3.npz` | 64-QAM | 1 m | 28 GHz | 3 dBm | 1-SPS | 99,990 | 600,000 |
| `10km_64QAM_28_3.npz` | 64-QAM | 10 km | 28 GHz | 3 dBm | 1-SPS | 99,990 | 600,000 |
| `10km_64QAM_28_7.npz` | 64-QAM | 10 km | 28 GHz | 7 dBm | 1-SPS | 99,990 | 600,000 |
| `10km_64QAM_28_7_2sps.npz` | 64-QAM | 10 km | 28 GHz | 7 dBm | 2-SPS | 99,990 | 600,000 |

---

## 4. Cài đặt & Hướng dẫn chạy

### Cài đặt thư viện
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Chạy mã nguồn
```bash
# 1. Chạy toàn bộ benchmark công bằng trên cả 5 bộ dữ liệu (xuất kết quả vào results/)
python benchmark_crc_vs_qngrc.py

# 2. Vẽ lại 5 biểu đồ từ results/full_results.json (không cần huấn luyện lại)
python benchmark_crc_vs_qngrc.py --replot

# 3. Kiểm tra nhanh bộ cân bằng Q-NGRC trên bộ 10km_16QAM_28_3.npz
python qngrc_mmwave_arof.py

# 4. Chạy mô phỏng lõi QuantumNGRC trên 3 tác vụ chuẩn (Timer, NARMA2, Lorenz63)
python qngrc_simulation.py

# 5. Mở công cụ xem dữ liệu .npz (GUI hoặc CLI)
python npz_viewer.py datasets/10km_64QAM_28_7.npz
python npz_viewer.py --cli datasets/10km_64QAM_28_7.npz
```

---

## 5. Tóm tắt kết quả thực nghiệm

Toàn bộ thí nghiệm đảm bảo **khớp dung lượng tầng đọc 1-1** giữa Q-NGRC và Classical RC:
- **Tier 1 (Quad-Matched, $S=2$):** `F = 946` đặc trưng (`1,892` tham số) cho 1-SPS (`u=21`); `F = 1,035` (`2,070` tham số) cho 2-SPS (`u=11`).
- **Tier 2 (Cubic-Matched, $S=3$):** `F = 2,047` đặc trưng (`4,094` tham số) cho 1-SPS (`u=11`); `F = 1,561` (`3,122` tham số) cho 2-SPS (`u=5`).
- Cả hai sử dụng chung bộ giải **Streaming Gram + Cholesky Ridge** và được tinh chỉnh siêu tham số hoàn toàn trên tập Train trước khi đánh giá trên 2 giao thức: **Protocol A** (5 lần chia ngẫu nhiên 70/30, seeds 101–105) và **Protocol B** (5-Fold thời gian liên tục không chồng lấp với khoảng đệm `guard = num_taps`).

### 5.1. Kết quả chính — Protocol A (Random 70/30, 5 Runs độc lập, Mean ± SD)

| Dataset | Q-NGRC Linear ($S=0$) | CRC-Win Quad | Q-NGRC Quad ($S=2$) | CRC-Win Cubic | **Q-NGRC Cubic ($S=3$)** | $\Delta\text{EVM}_{\text{Cubic}}$ | Paired $p$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `10km_16QAM_28_3` | 9.42 ± 0.02% | 8.90 ± 0.02% | **8.77 ± 0.03%** | 9.39 ± 0.03% | 8.83 ± 0.04% | **−0.56%** | `1.91e-07` |
| `1m_64QAM_28_3` | 19.40 ± 0.04% | 19.38 ± 0.04% | 19.36 ± 0.03% | 18.21 ± 0.12% | **16.94 ± 0.05%** | **−1.27%** | `3.45e-06` |
| `10km_64QAM_28_3` | 19.82 ± 0.05% | 19.81 ± 0.05% | 19.76 ± 0.05% | 17.92 ± 0.10% | **16.50 ± 0.05%** | **−1.42%** | `1.24e-06` |
| `10km_64QAM_28_7` | 19.18 ± 0.06% | 19.06 ± 0.06% | 18.97 ± 0.06% | 17.51 ± 0.10% | **15.75 ± 0.06%** | **−1.76%** | `7.65e-06` |
| `10km_64QAM_28_7_2sps` | 10.38 ± 0.02% | 9.44 ± 0.03% | 9.91 ± 0.02% | 8.68 ± 0.04% | **8.50 ± 0.04%** | **−0.18%** | `8.67e-06` |

### 5.2. Các phát hiện nổi bật

- **Chiến thắng tuyệt đối ở bậc 3 (50/50 lượt đánh giá):** **Q-NGRC Cubic ($S=3$)** vượt trội **Classical RC-Windowed** cùng dung lượng trong **100% số lần chạy** trên cả 5 bộ dữ liệu và cả 2 giao thức (25/25 Random 70/30 + 25/25 Chronological 5-Fold, mọi $p \le 4.30 \times 10^{-5}$).
- **Triệt tiêu méo IMD3 trên kênh 64-QAM công suất cao (7 dBm, 10 km):** Ở 1-SPS, Q-NGRC Cubic giảm EVM từ **17.51% → 15.75%** (−1.76%) và giảm BER từ **6.49×10⁻² → 5.03×10⁻²** (−22.4% lỗi bit). Khi lấy mẫu phân suất 2-SPS, EVM đạt **8.50%** với BER **3.75×10⁻³** (dưới ngưỡng HD-FEC 7%).
- **Vượt trội Temporal Cycle ESN trên Protocol B:** Hồ chứa hồi quy tuần tự cổ điển (`Classical ESN-Temporal`) chịu suy giảm mạnh ở 1-SPS (EVM 26.02%–33.35%) do hiệu ứng phai bộ nhớ mũ và không cân bằng được đáp ứng tiền-xung (pre-cursor ISI), trong khi Q-NGRC duy trì ổn định **8.87%–17.33%**.
- **Nhanh hơn ~1.6× trên CPU:** Thời gian huấn luyện trung vị của Q-NGRC chỉ **3.56 s** (Quad) và **11.90 s** (Cubic), so với **5.73 s** và **20.03 s** của Classical RC cùng số đặc trưng.
- **Bền vững với nhiễu quang học & ít dữ liệu mẫu (`10km_16QAM_28_3`):** Q-NGRC Quad giữ nguyên **BER = 0** (0 lỗi bit trên 119,964 bit test) ngay cả khi độ rõ giao thoa quang học giảm xuống **$V = 0.95$** (EVM chỉ tăng nhẹ từ `8.795%` lên `8.838%`), và đạt **BER = 0** chỉ với **5,000 symbol pilot** huấn luyện.

Chi tiết toàn bộ các bảng số liệu và siêu tham số xem tại [`results/REPORT.md`](results/REPORT.md).

---

## 6. Biểu đồ minh họa (`results/plots/`)

### So sánh RMS EVM (%) trên cả 5 bộ dữ liệu (Protocol A)
![EVM Comparison Across All 5 Datasets](results/plots/01_evm_comparison_all_datasets.png)

### So sánh Raw-Bit BER (thang log) trên cả 5 bộ dữ liệu
![BER Comparison Across All 5 Datasets](results/plots/02_ber_comparison_all_datasets.png)

### Phân bố và độ ổn định qua 5 lần chạy độc lập
![Multi-Run Stability Boxplots](results/plots/03_multi_run_stability_boxplots.png)

### Đánh giá theo chuỗi thời gian thực — 5-Fold Blocked CV (bao gồm Temporal ESN)
![Chronological 5-Fold Blocked CV](results/plots/04_chronological_5fold_with_temporal_esn.png)

### Độ chênh lệch EVM bắt cặp ($\Delta\text{EVM}$) & Tốc độ huấn luyện CPU
![Paired EVM Advantage and CPU Runtime](results/plots/05_paired_advantage_and_runtime.png)

---

## 7. Tài liệu tham khảo chính

- L. Wang, P. Sun, L.-J. Kong, Y. Sun, and X. Zhang, *"Quantum Next-Generation Reservoir Computing and Its Quantum Optical Implementation,"* arXiv:2502.16938v1, 2025.
- Q. Zhao et al., *"mmWave-AROF-Dataset: Experimental Millimeter-Wave Analog Radio-over-Fiber Dataset and ML Receiver Baselines,"* OFC 2026 ([GitHub](https://github.com/ArthurQianyiZhao/mmWave-AROF-Dataset)).
- A. Rodan and P. Tiňo, *"Minimum Complexity Echo State Network,"* IEEE Trans. Neural Networks, vol. 22, no. 1, pp. 131–144, 2011.
