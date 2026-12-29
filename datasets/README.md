# mmWave-ARoF Preprocessed Datasets

Thư mục này chứa đầy đủ **5 bộ dữ liệu thực nghiệm mmWave Analog Radio-over-Fiber (ARoF)** đã qua đồng bộ hóa khung (FFT cross-correlation) và lọc phối hợp Root-Raised-Cosine (RRC, $\alpha = 0.2$, span $= 10$, 10-SPS gốc), lưu dưới định dạng nén NumPy `.npz`.

Nguồn dữ liệu thực nghiệm gốc: [ArthurQianyiZhao/mmWave-AROF-Dataset](https://github.com/ArthurQianyiZhao/mmWave-AROF-Dataset) (Zhao et al., OFC 2026).

---

## Danh sách 5 bộ dữ liệu

| Tập tin | Điều chế | Chiều dài sợi quang | Tần số sóng mang | Công suất thu (PD) | Lấy mẫu | Số symbol | Tổng số bit gốc | Kích thước |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `10km_16QAM_28_3.npz` | 16-QAM | 10 km | 28 GHz | 3 dBm | 1-SPS | 99,990 | 400,000 | ~1.61 MB |
| `1m_64QAM_28_3.npz` | 64-QAM | 1 m | 28 GHz | 3 dBm | 1-SPS | 99,990 | 600,000 | ~1.68 MB |
| `10km_64QAM_28_3.npz` | 64-QAM | 10 km | 28 GHz | 3 dBm | 1-SPS | 99,990 | 600,000 | ~1.68 MB |
| `10km_64QAM_28_7.npz` | 64-QAM | 10 km | 28 GHz | 7 dBm | 1-SPS | 99,990 | 600,000 | ~1.68 MB |
| `10km_64QAM_28_7_2sps.npz` | 64-QAM | 10 km | 28 GHz | 7 dBm | 2-SPS | 99,990 | 600,000 | ~3.14 MB |

---

## Cấu trúc các khóa (keys) bên trong file `.npz`

### 1. Các bộ 1-SPS (`10km_16QAM_28_3.npz`, `1m_64QAM_28_3.npz`, `10km_64QAM_28_3.npz`, `10km_64QAM_28_7.npz`)

| Key | Shape | Dtype | Ý nghĩa |
|---|---|---|---|
| `input` | `(99990, 1)` | `complex128` | Chuỗi symbol phức $I + jQ$ thu được sau bộ lọc RRC (đã đồng bộ). |
| `label` | `(99990, 1)` | `complex128` | Chuỗi symbol QAM phát chuẩn (công suất trung bình đơn vị, mã Gray). |
| `tx_bits` | `(400000,)` hoặc `(600000,)` | `uint8` | Chuỗi bit nhị phân phát gốc (MSB-first, dùng để tính raw-bit BER). |
| `delay` | `()` | `int64` | Độ trễ mẫu thô ước lượng bằng tương quan chéo FFT. |
| `offset` / metadata RRC | `()` | `int64` / `float64` | Tinh chỉnh pha lấy mẫu / thông số bộ lọc RRC (`rolloff=0.2`, `sps=10`, `filter_span=10`). |

### 2. Bộ phân suất 2-SPS (`10km_64QAM_28_7_2sps.npz`)

| Key | Shape | Dtype | Ý nghĩa |
|---|---|---|---|
| `rx_2sps` | `(99990, 2)` | `complex128` | 2 mẫu phức trên mỗi chu kỳ symbol (giúp bộ cân bằng khai thác đồng thời thông tin lệch pha lấy mẫu). |
| `tx` | `(99990,)` | `complex128` | Chuỗi symbol 64-QAM phát chuẩn. |
| `tx_bits` | `(600000,)` | `uint8` | Chuỗi bit nhị phân phát gốc (MSB-first). |

---

## Xem nhanh dữ liệu

Bạn có thể mở trực tiếp chòm sao I/Q, bảng số liệu và thống kê bằng công cụ `npz_viewer.py` đi kèm:

```bash
# Chế độ terminal (CLI)
python npz_viewer.py --cli datasets/10km_64QAM_28_7.npz

# Chế độ giao diện đồ họa (GUI - hỗ trợ vẽ chòm sao I/Q & xuất CSV)
python npz_viewer.py datasets/10km_64QAM_28_7.npz
```
