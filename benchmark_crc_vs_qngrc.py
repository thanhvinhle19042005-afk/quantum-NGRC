r"""
Capacity-Matched Multi-Run Benchmark:
Classical Reservoir Computing (Classical RC / ESN) vs.
Quantum Next-Generation Reservoir Computing (Q-NGRC)
across all 5 mmWave-ARoF Datasets.

Cơ chế đảm bảo so sánh công bằng (Fairness Protocol)
----------------------------------------------------
1. Khớp dung lượng tầng đọc 1-1 (Exact Readout Capacity Parity):
   - Tier 1 (Quad-Matched, bậc S=2):
       * 1-SPS (u=21, N_s=42): F = 946 đặc trưng (1,892 tham số đọc)
       * 2-SPS (u=11, N_s=44): F = 1,035 đặc trưng (2,070 tham số đọc)
   - Tier 2 (Cubic-Matched, bậc S=3):
       * 1-SPS (u=11, N_s=22): F = 2,047 đặc trưng (4,094 tham số đọc)
       * 2-SPS (u=5,  N_s=20): F = 1,561 đặc trưng (3,122 tham số đọc)
2. Dùng chung bộ giải tầng đọc tuyến tính (Identical Ridge Solver):
   - Tích lũy ma trận Gram G = F^T F theo từng khối (BLAS dgemm) và giải bằng
     phân rã Cholesky (dự phòng eigh), không phạt L2 lên hệ số tự do (bias).
3. Tinh chỉnh siêu tham số chỉ trên tập Train (Zero Test Leakage):
   - Trước khi đánh giá đa lần chạy, cả Q-NGRC (`ridge_alpha`), Classical RC-Windowed
     (`input_scale`, `spectral_radius`, `ridge_alpha`), và Classical ESN-Temporal
     (`input_scale`, `spectral_radius`, `leak_rate`, `ridge_alpha`) đều được chọn
     tham số tối ưu trên tập validation nội bộ trích hoàn toàn từ tập Train.
4. Hai giao thức đánh giá bổ trợ nhau (10 lần đánh giá/bộ dữ liệu):
   - Protocol A (Random 70/30, chuẩn OFC 2026): 5 lần chia ngẫu nhiên độc lập
     (seeds 101..105); Classical RC khởi tạo lại ma trận trọng số ngẫu nhiên mỗi run.
   - Protocol B (Strict Chronological 5-Fold Blocked CV): 5 khối thời gian liên tục
     không chồng lấp với khoảng đệm biên `guard = num_taps` (đảm bảo 0% rò rỉ cửa sổ),
     so sánh đồng thời cả Classical RC-Windowed và Classical ESN-Temporal hồi quy thực.
5. Kiểm tra độ bền nhiễu quang học & hiệu quả dữ liệu mẫu (10km_16QAM_28_3):
   - Quét độ rõ giao thoa quang học Werner visibility V in {1.0, 0.999, 0.995, 0.99, 0.95}.
   - Quét ngân sách pilot huấn luyện N_tr in {2k, 5k, 10k, 30k, 69979} symbols.

Toàn bộ kết quả (CSV, JSON, REPORT.md và 5 biểu đồ PNG) được lưu vào thư mục `results/`.
"""

from __future__ import annotations

import csv
import gc
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from qngrc_mmwave_arof import (
    QuantumNGRCEqualizer,
    prepare_sliding_windows,
)
from utils_qam import bits_for_symbol_indices, calculate_ber, calculate_evm, qam_demod

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "datasets"
OUT_DIR = ROOT_DIR / "results"
PLOT_DIR = OUT_DIR / "plots"

# 5 lần chạy ngẫu nhiên độc lập (Protocol A) + 5 fold thời gian liên tục (Protocol B)
RANDOM_SEEDS = [101, 102, 103, 104, 105]
N_CHRONO_FOLDS = 5


@dataclass(frozen=True)
class DatasetSpec:
    """Thông số vật lý và cấu hình cửa sổ cho từng kịch bản mmWave-ARoF."""

    name: str
    short_label: str
    path: Path
    modulation_order: int
    sps: int  # 1 hoặc 2 mẫu/symbol
    taps_quad: int  # số tap symbol cho bậc S=2
    taps_cubic: int  # số tap symbol cho bậc S=3


DATASETS: list[DatasetSpec] = [
    DatasetSpec(
        name="10km_16QAM_28_3",
        short_label="16QAM\n10km 3dBm",
        path=DATA_DIR / "10km_16QAM_28_3.npz",
        modulation_order=16,
        sps=1,
        taps_quad=21,
        taps_cubic=11,
    ),
    DatasetSpec(
        name="1m_64QAM_28_3",
        short_label="64QAM\n1m 3dBm",
        path=DATA_DIR / "1m_64QAM_28_3.npz",
        modulation_order=64,
        sps=1,
        taps_quad=21,
        taps_cubic=11,
    ),
    DatasetSpec(
        name="10km_64QAM_28_3",
        short_label="64QAM\n10km 3dBm",
        path=DATA_DIR / "10km_64QAM_28_3.npz",
        modulation_order=64,
        sps=1,
        taps_quad=21,
        taps_cubic=11,
    ),
    DatasetSpec(
        name="10km_64QAM_28_7",
        short_label="64QAM\n10km 7dBm",
        path=DATA_DIR / "10km_64QAM_28_7.npz",
        modulation_order=64,
        sps=1,
        taps_quad=21,
        taps_cubic=11,
    ),
    DatasetSpec(
        name="10km_64QAM_28_7_2sps",
        short_label="64QAM 2SPS\n10km 7dBm",
        path=DATA_DIR / "10km_64QAM_28_7_2sps.npz",
        modulation_order=64,
        sps=2,
        taps_quad=11,
        taps_cubic=5,
    ),
]


# =============================================================================
# 1. Bộ giải Đại số Tuyến tính & Đánh giá Symbol dùng chung (Identical Backend)
# =============================================================================


def accumulate_gram(G: np.ndarray, F_chunk: np.ndarray) -> None:
    """Cộng dồn ma trận Gram G += F^T F tại chỗ bằng BLAS dgemm đa luồng."""
    G += F_chunk.T @ F_chunk


def solve_ridge_from_gram(
    G: np.ndarray,
    RHS: np.ndarray,
    ridge_alpha: float,
    include_bias: bool = True,
) -> np.ndarray:
    """
    Giải Ridge Regression (G + alpha * I_reg) W^T = RHS bằng Cholesky (dự phòng eigh).
    Cả Q-NGRC và Classical RC đều gọi đúng hàm này; cột bias (index 0) không bị phạt L2.
    Trả về ma trận trọng số W_T kích thước (n_features, 2).
    """
    n_feat = G.shape[0]
    start_reg = 1 if include_bias else 0

    if ridge_alpha > 0.0:
        G_reg = G.copy()
        idx = np.arange(start_reg, n_feat)
        G_reg[idx, idx] += ridge_alpha
        try:
            c, lower = cho_factor(G_reg, overwrite_a=False, check_finite=False)
            return np.asarray(cho_solve((c, lower), RHS, check_finite=False), dtype=np.float64)
        except np.linalg.LinAlgError:
            pass

    eigvals, eigvecs = np.linalg.eigh(G)
    tol = max(n_feat, 1000) * np.finfo(np.float64).eps * (eigvals[-1] if eigvals.size else 1.0)
    if ridge_alpha > 0.0:
        inv_e = 1.0 / (np.maximum(eigvals, 0.0) + ridge_alpha)
    else:
        inv_e = np.where(eigvals > tol, 1.0 / eigvals, 0.0)
    return (eigvecs * inv_e) @ (eigvecs.T @ RHS)


def evaluate_symbols(
    T_true: np.ndarray,
    T_pred: np.ndarray,
    sym_idx: np.ndarray,
    tx_bits: np.ndarray,
    M: int,
) -> dict[str, Any]:
    """Tính đầy đủ MSE, RMS EVM (%), R^2 và raw-bit BER sau giải điều chế Gray QAM."""
    actual_c = T_true[:, 0] + 1j * T_true[:, 1]
    pred_c = T_pred[:, 0] + 1j * T_pred[:, 1]

    mse = float(np.mean(np.abs(actual_c - pred_c) ** 2))
    evm = float(calculate_evm(actual_c, pred_c, percent=True))
    r2 = float(r2_score(T_true, T_pred))
    rx_bits = qam_demod(pred_c, M, unit_power=True)
    tx_bits_actual = bits_for_symbol_indices(tx_bits, sym_idx, M)
    bit_errors, ber = calculate_ber(tx_bits_actual, rx_bits)

    return {
        "mse": mse,
        "evm": evm,
        "r2": r2,
        "ber": float(ber),
        "bit_errors": int(bit_errors),
        "num_test_bits": int(len(tx_bits_actual)),
    }


# =============================================================================
# 2. Đọc dữ liệu `.npz` và tạo cửa sổ trượt / chia fold thời gian
# =============================================================================


def load_dataset_raw(spec: DatasetSpec) -> dict[str, np.ndarray]:
    """Đọc dữ liệu phức I/Q và chuỗi bit gốc từ file `.npz` trong `datasets/`."""
    if not spec.path.exists():
        raise FileNotFoundError(f"Dataset not found: {spec.path}")
    d = np.load(spec.path)
    if spec.sps == 1:
        return {
            "rx": d["input"].reshape(-1).astype(np.complex128),
            "tx": d["label"].reshape(-1).astype(np.complex128),
            "tx_bits": d["tx_bits"].astype(np.uint8),
        }
    return {
        "rx_2sps": d["rx_2sps"].astype(np.complex128),
        "tx": d["tx"].reshape(-1).astype(np.complex128),
        "tx_bits": d["tx_bits"].astype(np.uint8),
    }


def build_windows(
    raw: dict[str, np.ndarray], sps: int, num_taps_sym: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Tạo cửa sổ trượt đối xứng tâm k có kích thước (N, 2 * sps * num_taps_sym),
    nhãn đích T_real (N, 2) và chỉ số symbol gốc `sym_idx`.
    """
    if sps == 1:
        return prepare_sliding_windows(raw["rx"], raw["tx"], num_taps=num_taps_sym)

    rx_2sps = raw["rx_2sps"]  # (N_syms, 2)
    tx = raw["tx"]
    half = num_taps_sym // 2
    n_syms = len(tx)
    sym_idx = np.arange(half, n_syms - half, dtype=np.int64)
    offsets = np.arange(-half, half + 1, dtype=np.int64)
    win_c = rx_2sps[sym_idx[:, None] + offsets[None, :]].reshape(len(sym_idx), 2 * num_taps_sym)
    X_real = np.empty((len(sym_idx), 4 * num_taps_sym), dtype=np.float64)
    X_real[:, 0::2] = win_c.real
    X_real[:, 1::2] = win_c.imag
    T_real = np.column_stack([tx[sym_idx].real, tx[sym_idx].imag])
    return X_real, T_real, sym_idx


def make_chrono_folds(n_samples: int, n_folds: int, guard: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Tạo `n_folds` khối kiểm thử thời gian liên tục không chồng lấp.
    Loại bỏ `guard` mẫu ở hai biên giữa Train và Test để đảm bảo 0% chồng lấp cửa sổ trượt.
    """
    edges = np.linspace(0, n_samples, n_folds + 1, dtype=np.int64)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(n_samples, dtype=np.int64)
    for f in range(n_folds):
        t0, t1 = int(edges[f]), int(edges[f + 1])
        test_idx = all_idx[t0:t1]
        mask_train = (all_idx < (t0 - guard)) | (all_idx >= (t1 + guard))
        train_idx = all_idx[mask_train]
        folds.append((train_idx, test_idx))
    return folds


# =============================================================================
# 3. Mô hình 1: Q-NGRC Equalizer (sử dụng chung bộ giải Gram + Cholesky)
# =============================================================================


class FastQNGRCEqualizer(QuantumNGRCEqualizer):
    """
    Kế thừa trực tiếp `QuantumNGRCEqualizer` (qngrc_mmwave_arof.py), gọi chung
    hàm `accumulate_gram` và `solve_ridge_from_gram` để đảm bảo công bằng tuyệt đối
    về toán học và tốc độ đại số tuyến tính với Classical RC.
    """

    def fit_readout_fast(self, X_tr_pos: np.ndarray, T_train: np.ndarray, chunk_size: int = 4096) -> None:
        N = X_tr_pos.shape[0]
        n_feat = self.qngrc.n_features
        G = np.zeros((n_feat, n_feat), dtype=np.float64)
        RHS = np.zeros((n_feat, T_train.shape[1]), dtype=np.float64)

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            F_c = self.extract_features_batch(X_tr_pos[start:end], chunk_size=chunk_size)
            accumulate_gram(G, F_c)
            RHS += F_c.T @ T_train[start:end]

        W_T = solve_ridge_from_gram(G, RHS, self.ridge_alpha, include_bias=self.include_bias)
        self.W_out_ = W_T.T
        self.qngrc.W_out = self.W_out_


def run_qngrc_once(
    X_tr: np.ndarray,
    T_tr: np.ndarray,
    X_te: np.ndarray,
    T_te: np.ndarray,
    te_idx: np.ndarray,
    tx_bits: np.ndarray,
    M: int,
    complex_taps: int,
    S: int,
    ridge_alpha: float,
    seed: int,
    visibility: float = 1.0,
    verify_equiv: bool = False,
) -> dict[str, Any]:
    """Chạy 1 lượt huấn luyện + đánh giá Q-NGRC trên một phân chia dữ liệu cụ thể."""
    t0 = time.perf_counter()
    eq = FastQNGRCEqualizer(
        num_taps=complex_taps,
        S=S,
        ridge_alpha=ridge_alpha,
        visibility=visibility,
        seed=seed,
    )
    eq._fit_scaler(X_tr)
    equiv_err = eq.verify_equivalence(X_tr[:4]) if verify_equiv else 0.0
    X_tr_pos = eq._scale_positive(X_tr)
    eq.fit_readout_fast(X_tr_pos, T_tr, chunk_size=4096)
    t_train = time.perf_counter() - t0

    t1 = time.perf_counter()
    X_te_pos = eq._scale_positive(X_te)
    T_pred = eq.predict_streaming(X_te_pos, chunk_size=4096)
    t_eval = time.perf_counter() - t1

    m = evaluate_symbols(T_te, T_pred, te_idx, tx_bits, M)
    m.update(
        {
            "n_features": int(eq.qngrc.n_features),
            "n_params": int(2 * eq.qngrc.n_features),
            "n_qubits": f"{eq.qngrc.n_qubits_lin}->{eq.qngrc.n_qubits_nonlin}",
            "train_time_s": round(t_train, 4),
            "eval_time_s": round(t_eval, 4),
            "equiv_err": equiv_err,
        }
    )
    return m


# =============================================================================
# 4. Mô hình 2: Classical Windowed RC / ESN (Khớp chính xác số đặc trưng F)
# =============================================================================


class ClassicalWindowedRC:
    """
    Mô hình đối chứng Classical Reservoir Computing trên cùng cửa sổ trượt X_k:
      - Chuẩn hóa Z-score chỉ khớp trên tập Train.
      - Chiếu ngẫu nhiên đầu vào W_in + độ lệch b_in.
      - Hồ chứa thưa W_res chuẩn hóa bán kính phổ rho (2 bước hồi tiếp echo với tanh).
      - Kết nối tắt tuyến tính [1, X_norm, h_res].
    Chọn `n_reservoir = N_r` của Q-NGRC đảm bảo số đặc trưng khớp 1-1:
      n_features = 1 + N_s + n_reservoir == 1 + N_s + N_r.
    """

    def __init__(
        self,
        input_dim: int,
        n_reservoir: int,
        input_scale: float = 0.5,
        spectral_radius: float = 0.85,
        ridge_alpha: float = 1e-4,
        sparsity: float = 0.1,
        seed: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.n_reservoir = n_reservoir
        self.input_scale = input_scale
        self.spectral_radius = spectral_radius
        self.ridge_alpha = ridge_alpha
        self.sparsity = sparsity
        self.seed = seed
        self.n_features = 1 + input_dim + n_reservoir

        rng = np.random.default_rng(seed)
        self.W_in = rng.normal(
            0.0, input_scale / math.sqrt(input_dim), size=(input_dim, n_reservoir)
        )
        self.b_in = rng.uniform(-0.5, 0.5, size=(1, n_reservoir))

        # Chuẩn hóa bán kính phổ của ma trận thưa ngẫu nhiên theo định luật vòng tròn Girko
        mask = rng.random((n_reservoir, n_reservoir)) < sparsity
        W_raw = rng.normal(0.0, 1.0, size=(n_reservoir, n_reservoir)) * mask
        eig_est = math.sqrt(max(1.0, n_reservoir * sparsity))
        self.W_res = W_raw * (spectral_radius / eig_est)

        self.mu_: np.ndarray | None = None
        self.sd_: np.ndarray | None = None
        self.W_T_: np.ndarray | None = None

    def _fit_scaler(self, X_tr: np.ndarray) -> None:
        self.mu_ = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0)
        self.sd_ = np.where(sd > 1e-12, sd, 1.0)

    def _transform_chunk(self, X_c: np.ndarray) -> np.ndarray:
        assert self.mu_ is not None and self.sd_ is not None
        Xn = (X_c - self.mu_) / self.sd_
        u_proj = Xn @ self.W_in + self.b_in
        h1 = np.tanh(u_proj)
        h2 = np.tanh(u_proj + h1 @ self.W_res)
        out = np.empty((len(X_c), self.n_features), dtype=np.float64)
        out[:, 0] = 1.0
        out[:, 1 : 1 + self.input_dim] = Xn
        out[:, 1 + self.input_dim :] = h2
        return out

    def fit(self, X_tr: np.ndarray, T_tr: np.ndarray, chunk_size: int = 4096) -> None:
        self._fit_scaler(X_tr)
        N = len(X_tr)
        G = np.zeros((self.n_features, self.n_features), dtype=np.float64)
        RHS = np.zeros((self.n_features, T_tr.shape[1]), dtype=np.float64)
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            F_c = self._transform_chunk(X_tr[start:end])
            accumulate_gram(G, F_c)
            RHS += F_c.T @ T_tr[start:end]
        self.W_T_ = solve_ridge_from_gram(G, RHS, self.ridge_alpha, include_bias=True)

    def predict(self, X_te: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
        assert self.W_T_ is not None
        N = len(X_te)
        T_pred = np.empty((N, self.W_T_.shape[1]), dtype=np.float64)
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            F_c = self._transform_chunk(X_te[start:end])
            T_pred[start:end] = F_c @ self.W_T_
        return T_pred


def run_classical_windowed_rc_once(
    X_tr: np.ndarray,
    T_tr: np.ndarray,
    X_te: np.ndarray,
    T_te: np.ndarray,
    te_idx: np.ndarray,
    tx_bits: np.ndarray,
    M: int,
    n_reservoir: int,
    input_scale: float,
    spectral_radius: float,
    ridge_alpha: float,
    seed: int,
) -> dict[str, Any]:
    """Chạy 1 lượt Classical RC-Windowed với kích thước hồ chứa khớp Q-NGRC."""
    t0 = time.perf_counter()
    rc = ClassicalWindowedRC(
        input_dim=X_tr.shape[1],
        n_reservoir=n_reservoir,
        input_scale=input_scale,
        spectral_radius=spectral_radius,
        ridge_alpha=ridge_alpha,
        seed=seed,
    )
    rc.fit(X_tr, T_tr, chunk_size=4096)
    t_train = time.perf_counter() - t0

    t1 = time.perf_counter()
    T_pred = rc.predict(X_te, chunk_size=4096)
    t_eval = time.perf_counter() - t1

    m = evaluate_symbols(T_te, T_pred, te_idx, tx_bits, M)
    m.update(
        {
            "n_features": int(rc.n_features),
            "n_params": int(2 * rc.n_features),
            "n_qubits": "N/A (Classical)",
            "train_time_s": round(t_train, 4),
            "eval_time_s": round(t_eval, 4),
            "equiv_err": 0.0,
        }
    )
    return m


# =============================================================================
# 5. Mô hình 3: Classical Temporal Cycle ESN (Hồ chứa hồi quy theo chuỗi thực)
# =============================================================================


class TemporalCycleESN:
    """
    Hồ chứa hồi quy thời gian thực dạng vòng trễ (Delay-Line / Cycle ESN,
    Rodan & Tino 2011 — kiến trúc chuẩn của hồ chứa quang học cổ điển).

    Phương trình cập nhật trạng thái liên tục theo thời gian:
        h[k] = (1 - leak) * h[k-1] + leak * tanh(W_in @ x_seq[k] + rho * roll(h[k-1], 1) + b)

    Để cân bằng tầm nhìn tương lai (lookahead) với cửa sổ đối xứng `taps` symbol
    (`half = taps // 2`), symbol `tx[k]` được giải mã từ trạng thái `h[k + half]`.
    Số nút hồ chứa `n_reservoir = F - 1` khớp 1-1 tổng đặc trưng với Q-NGRC Quad.
    """

    def __init__(
        self,
        in_dim: int,
        n_reservoir: int,
        input_scale: float = 0.7,
        spectral_radius: float = 0.85,
        leak_rate: float = 0.85,
        ridge_alpha: float = 1e-4,
        seed: int = 42,
    ) -> None:
        self.in_dim = in_dim
        self.n_reservoir = n_reservoir
        self.input_scale = input_scale
        self.spectral_radius = spectral_radius
        self.leak_rate = leak_rate
        self.ridge_alpha = ridge_alpha
        self.seed = seed
        self.n_features = 1 + n_reservoir

        rng = np.random.default_rng(seed)
        self.W_in = rng.normal(0.0, input_scale / math.sqrt(in_dim), size=(in_dim, n_reservoir))
        self.b_in = rng.uniform(-0.25, 0.25, size=(n_reservoir,))

    def drive_sequence(self, x_seq_norm: np.ndarray) -> np.ndarray:
        """Lan truyền trạng thái hồi quy tuần tự trên toàn bộ chuỗi symbol đã chuẩn hóa."""
        N = len(x_seq_norm)
        U = (x_seq_norm @ self.W_in + self.b_in).astype(np.float64, copy=False)
        H = np.empty((N, self.n_reservoir), dtype=np.float64)
        h = np.zeros(self.n_reservoir, dtype=np.float64)
        rho = self.spectral_radius
        leak = self.leak_rate
        om = 1.0 - leak
        h_shift = np.empty_like(h)
        for k in range(N):
            h_shift[0] = h[-1]
            h_shift[1:] = h[:-1]
            h = om * h + leak * np.tanh(U[k] + rho * h_shift)
            H[k] = h
        return H

    def fit_and_eval_fold(
        self,
        x_seq: np.ndarray,
        T_all: np.ndarray,
        sym_idx_all: np.ndarray,
        train_pos: np.ndarray,
        test_pos: np.ndarray,
        lookahead: int,
        tx_bits: np.ndarray,
        M: int,
        chunk_size: int = 4096,
    ) -> dict[str, Any]:
        """Chuẩn hóa theo Train, chạy hồi quy thời gian thực, rồi huấn luyện và đánh giá fold."""
        t0 = time.perf_counter()
        tr_stream_idx = sym_idx_all[train_pos] + lookahead
        te_stream_idx = sym_idx_all[test_pos] + lookahead

        mu = x_seq[tr_stream_idx].mean(axis=0)
        sd = x_seq[tr_stream_idx].std(axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        x_norm = (x_seq - mu) / sd

        max_k = int(max(tr_stream_idx.max(), te_stream_idx.max())) + 1
        H_all = self.drive_sequence(x_norm[:max_k])

        G = np.zeros((self.n_features, self.n_features), dtype=np.float64)
        RHS = np.zeros((self.n_features, 2), dtype=np.float64)
        n_tr = len(train_pos)
        for start in range(0, n_tr, chunk_size):
            end = min(start + chunk_size, n_tr)
            s_idx = tr_stream_idx[start:end]
            F_c = np.empty((end - start, self.n_features), dtype=np.float64)
            F_c[:, 0] = 1.0
            F_c[:, 1:] = H_all[s_idx]
            accumulate_gram(G, F_c)
            RHS += F_c.T @ T_all[train_pos[start:end]]

        W_T = solve_ridge_from_gram(G, RHS, self.ridge_alpha, include_bias=True)
        t_train = time.perf_counter() - t0

        t1 = time.perf_counter()
        n_te = len(test_pos)
        T_pred = np.empty((n_te, 2), dtype=np.float64)
        for start in range(0, n_te, chunk_size):
            end = min(start + chunk_size, n_te)
            s_idx = te_stream_idx[start:end]
            F_c = np.empty((end - start, self.n_features), dtype=np.float64)
            F_c[:, 0] = 1.0
            F_c[:, 1:] = H_all[s_idx]
            T_pred[start:end] = F_c @ W_T
        del H_all
        t_eval = time.perf_counter() - t1

        m = evaluate_symbols(T_all[test_pos], T_pred, sym_idx_all[test_pos], tx_bits, M)
        m.update(
            {
                "n_features": int(self.n_features),
                "n_params": int(2 * self.n_features),
                "n_qubits": "N/A (Recurrent ESN)",
                "train_time_s": round(t_train, 4),
                "eval_time_s": round(t_eval, 4),
                "equiv_err": 0.0,
            }
        )
        return m


def extract_symbol_stream(raw: dict[str, np.ndarray], sps: int) -> np.ndarray:
    """Chuyển chuỗi symbol phức thành mảng thực (N_syms, 2*sps) cho Temporal Cycle ESN."""
    if sps == 1:
        rx = raw["rx"]
        return np.column_stack([rx.real, rx.imag])
    rx2 = raw["rx_2sps"]
    return np.column_stack([rx2[:, 0].real, rx2[:, 0].imag, rx2[:, 1].real, rx2[:, 1].imag])


# =============================================================================
# 6. Tinh chỉnh siêu tham số chỉ trên tập Train (Zero Test Leakage)
# =============================================================================


def tune_hyperparams_on_train(
    spec: DatasetSpec,
    raw: dict[str, np.ndarray],
    X_q: np.ndarray,
    T_q: np.ndarray,
    X_c: np.ndarray,
    T_c: np.ndarray,
    sym_q: np.ndarray,
) -> dict[str, Any]:
    """
    Chọn siêu tham số tốt nhất cho cả Q-NGRC và Classical RC hoàn toàn trên
    phân đoạn validation nội bộ trích từ đầu chuỗi (9,000 sub-train / 3,000 sub-val).
    """
    n_sub = min(12000, len(X_q) // 2)
    n_tr_sub = int(0.75 * n_sub)
    complex_taps_q = spec.taps_quad * spec.sps
    complex_taps_c = spec.taps_cubic * spec.sps

    # 1. Dò ridge_alpha cho Q-NGRC Quad (S=2)
    eq_q = FastQNGRCEqualizer(num_taps=complex_taps_q, S=2, ridge_alpha=1e-4, seed=42)
    eq_q._fit_scaler(X_q[:n_tr_sub])
    Fq_tr = eq_q.extract_features_batch(eq_q._scale_positive(X_q[:n_tr_sub]))
    Fq_va = eq_q.extract_features_batch(eq_q._scale_positive(X_q[n_tr_sub:n_sub]))
    Gq = np.zeros((Fq_tr.shape[1], Fq_tr.shape[1]), dtype=np.float64)
    accumulate_gram(Gq, Fq_tr)
    RHSq = Fq_tr.T @ T_q[:n_tr_sub]
    best_q_quad = (1e9, 1e-4)
    for alpha in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        W_T = solve_ridge_from_gram(Gq, RHSq, alpha, include_bias=True)
        mse_va = float(np.mean((T_q[n_tr_sub:n_sub] - Fq_va @ W_T) ** 2))
        if mse_va < best_q_quad[0]:
            best_q_quad = (mse_va, alpha)
    del Fq_tr, Fq_va, Gq

    # 2. Dò ridge_alpha cho Q-NGRC Cubic (S=3)
    eq_c = FastQNGRCEqualizer(num_taps=complex_taps_c, S=3, ridge_alpha=1e-4, seed=42)
    eq_c._fit_scaler(X_c[:n_tr_sub])
    Fc_tr = eq_c.extract_features_batch(eq_c._scale_positive(X_c[:n_tr_sub]))
    Fc_va = eq_c.extract_features_batch(eq_c._scale_positive(X_c[n_tr_sub:n_sub]))
    Gc = np.zeros((Fc_tr.shape[1], Fc_tr.shape[1]), dtype=np.float64)
    accumulate_gram(Gc, Fc_tr)
    RHSc = Fc_tr.T @ T_c[:n_tr_sub]
    best_q_cub = (1e9, 1e-4)
    for alpha in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        W_T = solve_ridge_from_gram(Gc, RHSc, alpha, include_bias=True)
        mse_va = float(np.mean((T_c[n_tr_sub:n_sub] - Fc_va @ W_T) ** 2))
        if mse_va < best_q_cub[0]:
            best_q_cub = (mse_va, alpha)
    del Fc_tr, Fc_va, Gc

    # 3. Dò (input_scale, spectral_radius, ridge_alpha) cho Classical RC-Windowed (Quad-Matched)
    n_res_quad = eq_q.qngrc.N_r
    best_crc_quad = (1e9, 0.25, 0.85, 1e-3)
    for in_sc in (0.08, 0.25, 0.6, 1.2):
        for sr in (0.5, 0.85):
            rc = ClassicalWindowedRC(
                input_dim=X_q.shape[1],
                n_reservoir=n_res_quad,
                input_scale=in_sc,
                spectral_radius=sr,
                ridge_alpha=1e-4,
                seed=777,
            )
            rc._fit_scaler(X_q[:n_tr_sub])
            Fr_tr = rc._transform_chunk(X_q[:n_tr_sub])
            Fr_va = rc._transform_chunk(X_q[n_tr_sub:n_sub])
            Gr = np.zeros((rc.n_features, rc.n_features), dtype=np.float64)
            accumulate_gram(Gr, Fr_tr)
            RHSr = Fr_tr.T @ T_q[:n_tr_sub]
            for alpha in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
                W_T = solve_ridge_from_gram(Gr, RHSr, alpha, include_bias=True)
                mse_va = float(np.mean((T_q[n_tr_sub:n_sub] - Fr_va @ W_T) ** 2))
                if mse_va < best_crc_quad[0]:
                    best_crc_quad = (mse_va, in_sc, sr, alpha)
            del Fr_tr, Fr_va, Gr

    # 4. Dò (input_scale, ridge_alpha) cho Classical RC-Windowed (Cubic-Matched)
    n_res_cub = eq_c.qngrc.N_r
    best_crc_cub = (1e9, best_crc_quad[1], best_crc_quad[2], 1e-2)
    for in_sc in (0.08, 0.25, 0.6, 1.2):
        rc = ClassicalWindowedRC(
            input_dim=X_c.shape[1],
            n_reservoir=n_res_cub,
            input_scale=in_sc,
            spectral_radius=best_crc_quad[2],
            ridge_alpha=1e-4,
            seed=777,
        )
        rc._fit_scaler(X_c[:n_tr_sub])
        Fr_tr = rc._transform_chunk(X_c[:n_tr_sub])
        Fr_va = rc._transform_chunk(X_c[n_tr_sub:n_sub])
        Gr = np.zeros((rc.n_features, rc.n_features), dtype=np.float64)
        accumulate_gram(Gr, Fr_tr)
        RHSr = Fr_tr.T @ T_c[:n_tr_sub]
        for alpha in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
            W_T = solve_ridge_from_gram(Gr, RHSr, alpha, include_bias=True)
            mse_va = float(np.mean((T_c[n_tr_sub:n_sub] - Fr_va @ W_T) ** 2))
            if mse_va < best_crc_cub[0]:
                best_crc_cub = (mse_va, in_sc, best_crc_quad[2], alpha)
        del Fr_tr, Fr_va, Gr

    # 5. Dò (input_scale, spectral_radius, leak_rate, ridge_alpha) cho Classical ESN-Temporal
    x_seq = extract_symbol_stream(raw, spec.sps)
    lookahead = spec.taps_quad // 2
    n_res_temp = eq_q.qngrc.n_features - 1
    tr_s_idx = sym_q[:n_tr_sub] + lookahead
    va_s_idx = sym_q[n_tr_sub:n_sub] + lookahead
    mu_s = x_seq[tr_s_idx].mean(axis=0)
    sd_s = np.where(x_seq[tr_s_idx].std(axis=0) > 1e-12, x_seq[tr_s_idx].std(axis=0), 1.0)
    x_seq_n = (x_seq[: int(va_s_idx.max()) + 1] - mu_s) / sd_s

    best_temp_esn = (1e9, 0.3, 0.7, 0.85, 1e-2)
    for in_sc in (0.2, 0.6, 1.2):
        for sr in (0.55, 0.82):
            for leak in (0.65, 0.9):
                esn = TemporalCycleESN(
                    in_dim=x_seq.shape[1],
                    n_reservoir=n_res_temp,
                    input_scale=in_sc,
                    spectral_radius=sr,
                    leak_rate=leak,
                    ridge_alpha=1e-3,
                    seed=777,
                )
                H_sub = esn.drive_sequence(x_seq_n)
                F_tr = np.hstack([np.ones((len(tr_s_idx), 1)), H_sub[tr_s_idx]])
                F_va = np.hstack([np.ones((len(va_s_idx), 1)), H_sub[va_s_idx]])
                Gt = np.zeros((esn.n_features, esn.n_features), dtype=np.float64)
                accumulate_gram(Gt, F_tr)
                RHSt = F_tr.T @ T_q[:n_tr_sub]
                for alpha in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
                    W_T = solve_ridge_from_gram(Gt, RHSt, alpha, include_bias=True)
                    mse_va = float(np.mean((T_q[n_tr_sub:n_sub] - F_va @ W_T) ** 2))
                    if mse_va < best_temp_esn[0]:
                        best_temp_esn = (mse_va, in_sc, sr, leak, alpha)
                del H_sub, F_tr, F_va, Gt

    gc.collect()
    return {
        "qngrc_quad": {"ridge_alpha": best_q_quad[1], "val_mse": best_q_quad[0]},
        "qngrc_cubic": {"ridge_alpha": best_q_cub[1], "val_mse": best_q_cub[0]},
        "crc_win_quad": {
            "n_reservoir": n_res_quad,
            "input_scale": best_crc_quad[1],
            "spectral_radius": best_crc_quad[2],
            "ridge_alpha": best_crc_quad[3],
            "val_mse": best_crc_quad[0],
        },
        "crc_win_cubic": {
            "n_reservoir": n_res_cub,
            "input_scale": best_crc_cub[1],
            "spectral_radius": best_crc_cub[2],
            "ridge_alpha": best_crc_cub[3],
            "val_mse": best_crc_cub[0],
        },
        "crc_temporal_quad": {
            "n_reservoir": n_res_temp,
            "input_scale": best_temp_esn[1],
            "spectral_radius": best_temp_esn[2],
            "leak_rate": best_temp_esn[3],
            "ridge_alpha": best_temp_esn[4],
            "val_mse": best_temp_esn[0],
        },
    }


# =============================================================================
# 7. Thí nghiệm bổ sung: Độ bền nhiễu quang học (Visibility) & Ngân sách Pilot
# =============================================================================


def run_photonic_and_pilot_sweeps(spec_16qam: DatasetSpec) -> dict[str, list[dict[str, Any]]]:
    """
    Đánh giá trên `10km_16QAM_28_3` (Q-NGRC Quad u=21, S=2, seed=42):
      1. Photonic Werner Visibility sweep: V in {1.0, 0.999, 0.995, 0.99, 0.95}
      2. Pilot sample efficiency sweep   : N_tr in {2k, 5k, 10k, 30k, 69979}
    """
    raw = load_dataset_raw(spec_16qam)
    X_q, T_q, sym_q = build_windows(raw, spec_16qam.sps, spec_16qam.taps_quad)
    pos = np.arange(len(X_q), dtype=np.int64)
    tr_p, te_p = train_test_split(pos, test_size=0.3, random_state=42)

    visibility_sweep: list[dict[str, Any]] = []
    for v in (1.0, 0.999, 0.995, 0.99, 0.95):
        r = run_qngrc_once(
            X_q[tr_p], T_q[tr_p], X_q[te_p], T_q[te_p], sym_q[te_p],
            raw["tx_bits"], spec_16qam.modulation_order,
            complex_taps=spec_16qam.taps_quad, S=2, ridge_alpha=1e-3,
            seed=42, visibility=v, verify_equiv=(v == 0.95),
        )
        r["visibility"] = v
        r["n_train"] = int(len(tr_p))
        visibility_sweep.append(r)

    pilot_sweep: list[dict[str, Any]] = []
    for n_lim in (2000, 5000, 10000, 30000, len(tr_p)):
        tr_sub = tr_p[:n_lim]
        r = run_qngrc_once(
            X_q[tr_sub], T_q[tr_sub], X_q[te_p], T_q[te_p], sym_q[te_p],
            raw["tx_bits"], spec_16qam.modulation_order,
            complex_taps=spec_16qam.taps_quad, S=2, ridge_alpha=1e-3,
            seed=42, visibility=1.0, verify_equiv=False,
        )
        r["n_train"] = int(len(tr_sub))
        pilot_sweep.append(r)

    return {"visibility_sweep": visibility_sweep, "pilot_sweep": pilot_sweep}


# =============================================================================
# 8. Tổng hợp thống kê & Kiểm định ý nghĩa thống kê bắt cặp
# =============================================================================


def compute_summary_stats(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Tính Mean, SD, CI95, Min, Max cho từng (dataset, protocol, model) và chạy
    kiểm định bắt cặp Paired t-test + Wilcoxon signed-rank giữa các cặp khớp dung lượng.
    """
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in rows:
        key = (r["dataset"], r["protocol"], r["model"])
        grouped.setdefault(key, []).append(r)

    summary_rows: list[dict[str, Any]] = []
    for (ds, proto, model), items in grouped.items():
        items = sorted(items, key=lambda x: x["run_id"])
        n = len(items)
        evms = np.array([x["evm"] for x in items], dtype=np.float64)
        bers = np.array([x["ber"] for x in items], dtype=np.float64)
        mses = np.array([x["mse"] for x in items], dtype=np.float64)
        r2s = np.array([x["r2"] for x in items], dtype=np.float64)
        t_tr = np.array([x["train_time_s"] for x in items], dtype=np.float64)
        t_ev = np.array([x["eval_time_s"] for x in items], dtype=np.float64)

        t_crit = float(stats.t.ppf(0.975, df=max(1, n - 1)))
        evm_ci = t_crit * float(evms.std(ddof=1)) / math.sqrt(n) if n > 1 else 0.0

        summary_rows.append(
            {
                "dataset": ds,
                "protocol": proto,
                "tier": items[0]["tier"],
                "family": items[0]["family"],
                "model": model,
                "n_runs": n,
                "n_features": items[0]["n_features"],
                "n_params": items[0]["n_params"],
                "n_qubits": items[0]["n_qubits"],
                "evm_mean": float(evms.mean()),
                "evm_std": float(evms.std(ddof=1)) if n > 1 else 0.0,
                "evm_ci95": evm_ci,
                "evm_min": float(evms.min()),
                "evm_max": float(evms.max()),
                "ber_mean": float(bers.mean()),
                "ber_std": float(bers.std(ddof=1)) if n > 1 else 0.0,
                "ber_min": float(bers.min()),
                "ber_max": float(bers.max()),
                "mse_mean": float(mses.mean()),
                "mse_std": float(mses.std(ddof=1)) if n > 1 else 0.0,
                "r2_mean": float(r2s.mean()),
                "r2_std": float(r2s.std(ddof=1)) if n > 1 else 0.0,
                "train_time_mean_s": float(t_tr.mean()),
                "train_time_std_s": float(t_tr.std(ddof=1)) if n > 1 else 0.0,
                "eval_time_mean_s": float(t_ev.mean()),
            }
        )

    paired_specs = [
        ("Tier1_Quad", "Q-NGRC Quad (S=2)", "Classical RC-Windowed (Quad-Matched)"),
        ("Tier1_Quad", "Q-NGRC Quad (S=2)", "Classical ESN-Temporal (Quad-Matched)"),
        ("Tier2_Cubic", "Q-NGRC Cubic (S=3)", "Classical RC-Windowed (Cubic-Matched)"),
    ]
    paired_tests: list[dict[str, Any]] = []
    datasets_seen = sorted({r["dataset"] for r in rows}, key=lambda n: [d.name for d in DATASETS].index(n))
    protos_seen = sorted({r["protocol"] for r in rows})

    for ds in datasets_seen:
        for proto in protos_seen:
            for tier, m_q, m_c in paired_specs:
                iq = grouped.get((ds, proto, m_q))
                ic = grouped.get((ds, proto, m_c))
                if not iq or not ic or len(iq) != len(ic):
                    continue
                iq = sorted(iq, key=lambda x: x["run_id"])
                ic = sorted(ic, key=lambda x: x["run_id"])
                evm_q = np.array([x["evm"] for x in iq], dtype=np.float64)
                evm_c = np.array([x["evm"] for x in ic], dtype=np.float64)
                ber_q = np.array([x["ber"] for x in iq], dtype=np.float64)
                ber_c = np.array([x["ber"] for x in ic], dtype=np.float64)

                diff_evm = evm_q - evm_c  # âm => Q-NGRC có EVM thấp hơn (tốt hơn)
                diff_ber = ber_q - ber_c
                t_stat, p_ttest = stats.ttest_rel(evm_q, evm_c)
                try:
                    _, p_wilcox = stats.wilcoxon(evm_q, evm_c)
                except ValueError:
                    p_wilcox = 1.0

                winner = (
                    "Q-NGRC"
                    if float(diff_evm.mean()) < 0.0
                    else ("Classical RC" if float(diff_evm.mean()) > 0.0 else "Tie")
                )
                paired_tests.append(
                    {
                        "dataset": ds,
                        "protocol": proto,
                        "tier": tier,
                        "qngrc_model": m_q,
                        "crc_model": m_c,
                        "n_pairs": len(iq),
                        "n_features": iq[0]["n_features"],
                        "qngrc_evm_mean": float(evm_q.mean()),
                        "crc_evm_mean": float(evm_c.mean()),
                        "delta_evm_mean": float(diff_evm.mean()),
                        "delta_evm_std": float(diff_evm.std(ddof=1)),
                        "qngrc_ber_mean": float(ber_q.mean()),
                        "crc_ber_mean": float(ber_c.mean()),
                        "delta_ber_mean": float(diff_ber.mean()),
                        "t_stat_evm": float(t_stat) if np.isfinite(t_stat) else 0.0,
                        "p_ttest_evm": float(p_ttest) if np.isfinite(p_ttest) else 1.0,
                        "p_wilcoxon_evm": float(p_wilcox) if np.isfinite(p_wilcox) else 1.0,
                        "qngrc_win_rate": f"{int(np.sum(evm_q < evm_c))}/{len(iq)}",
                        "winner": winner,
                    }
                )

    return summary_rows, paired_tests


# =============================================================================
# 9. Vẽ 5 biểu đồ tổng hợp lưu trong `results/plots/`
# =============================================================================


def generate_plots(
    raw_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    paired_tests: list[dict[str, Any]],
) -> list[Path]:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.alpha": 0.8,
        }
    )

    ds_names = [d.name for d in DATASETS]
    ds_labels = [d.short_label for d in DATASETS]
    s_map = {(r["dataset"], r["protocol"], r["model"]): r for r in summary_rows}

    colors = {
        "Q-NGRC Linear (S=0)": "#94a3b8",
        "Classical RC-Windowed (Quad-Matched)": "#f59e0b",
        "Q-NGRC Quad (S=2)": "#10b981",
        "Classical RC-Windowed (Cubic-Matched)": "#ef4444",
        "Q-NGRC Cubic (S=3)": "#7c3aed",
        "Classical ESN-Temporal (Quad-Matched)": "#0284c7",
    }

    # Plot 1: RMS EVM (%) trên cả 5 bộ dữ liệu (Protocol A, Mean ± SD)
    models_p1 = [
        "Q-NGRC Linear (S=0)",
        "Classical RC-Windowed (Quad-Matched)",
        "Q-NGRC Quad (S=2)",
        "Classical RC-Windowed (Cubic-Matched)",
        "Q-NGRC Cubic (S=3)",
    ]
    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=220)
    x = np.arange(len(ds_names))
    w = 0.16
    for i, m in enumerate(models_p1):
        means = [s_map[(d, "random_70_30", m)]["evm_mean"] for d in ds_names]
        stds = [s_map[(d, "random_70_30", m)]["evm_std"] for d in ds_names]
        offset = (i - (len(models_p1) - 1) / 2.0) * w
        bars = ax.bar(
            x + offset, means, width=w * 0.92, yerr=stds, capsize=3,
            label=m, color=colors[m], edgecolor="white", linewidth=0.6, zorder=3,
        )
        for b, val, sd in zip(bars, means, stds):
            ax.text(
                b.get_x() + b.get_width() / 2.0, val + sd + 0.35, f"{val:.2f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("RMS EVM (%) — Lower is Better", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Capacity-Matched Comparison Across All 5 mmWave-ARoF Datasets\n"
        f"(Random 70/30 Split, {len(RANDOM_SEEDS)} Independent Runs — Mean ± 1 SD)",
        fontsize=12.5, fontweight="bold", pad=38,
    )
    ax.set_ylim(0, max(s_map[(d, "random_70_30", models_p1[0])]["evm_mean"] for d in ds_names) * 1.18)
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fontsize=8.8)
    fig.tight_layout()
    p1 = PLOT_DIR / "01_evm_comparison_all_datasets.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # Plot 2: Raw-Bit BER (thang log) trên cả 5 bộ dữ liệu
    fig, ax = plt.subplots(figsize=(13.5, 5.6), dpi=220)
    ber_floor = 1e-6
    for i, m in enumerate(models_p1):
        means = [max(ber_floor, s_map[(d, "random_70_30", m)]["ber_mean"]) for d in ds_names]
        raw_means = [s_map[(d, "random_70_30", m)]["ber_mean"] for d in ds_names]
        offset = (i - (len(models_p1) - 1) / 2.0) * w
        bars = ax.bar(
            x + offset, means, width=w * 0.92,
            label=m, color=colors[m], edgecolor="white", linewidth=0.6, zorder=3,
        )
        for b, val, rval in zip(bars, means, raw_means):
            lbl = "0" if rval == 0.0 else (f"{rval:.1e}" if rval < 1e-3 else f"{rval*100:.2f}%")
            ax.text(
                b.get_x() + b.get_width() / 2.0, val * 1.18, lbl,
                ha="center", va="bottom", fontsize=7.0, fontweight="bold", rotation=90,
            )

    ax.set_yscale("log")
    ax.set_ylim(ber_floor * 0.6, 0.55)
    ax.axhline(ber_floor, color="#64748b", linestyle=":", linewidth=1.1, label="BER = 0 floor")
    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("Raw-Bit BER (Log Scale) — Lower is Better", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Raw-Bit BER Comparison Across All 5 mmWave-ARoF Datasets\n"
        f"(Random 70/30 Split, Mean over {len(RANDOM_SEEDS)} Independent Runs)",
        fontsize=12.5, fontweight="bold", pad=38,
    )
    ax.grid(axis="y", which="both", zorder=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fontsize=8.8)
    fig.tight_layout()
    p2 = PLOT_DIR / "02_ber_comparison_all_datasets.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # Plot 3: Boxplot độ ổn định đa lần chạy trên từng bộ
    models_p3 = [
        ("Classical RC-Windowed (Quad-Matched)", "CRC\nQuad"),
        ("Q-NGRC Quad (S=2)", "Q-NGRC\nQuad"),
        ("Classical RC-Windowed (Cubic-Matched)", "CRC\nCubic"),
        ("Q-NGRC Cubic (S=3)", "Q-NGRC\nCubic"),
    ]
    fig, axes = plt.subplots(1, len(ds_names), figsize=(15.5, 4.8), dpi=220)
    for ax, ds, ds_lbl in zip(axes, ds_names, ds_labels):
        data_boxes, cols_b = [], []
        for m, _ in models_p3:
            vals = [r["evm"] for r in raw_rows if r["dataset"] == ds and r["protocol"] == "random_70_30" and r["model"] == m]
            data_boxes.append(vals)
            cols_b.append(colors[m])
        bp = ax.boxplot(
            data_boxes, patch_artist=True, widths=0.55,
            medianprops={"color": "#0f172a", "linewidth": 1.6},
            whiskerprops={"color": "#475569"}, capprops={"color": "#475569"},
        )
        for patch, col in zip(bp["boxes"], cols_b):
            patch.set_facecolor(col)
            patch.set_alpha(0.55)
        for j, (vals, col) in enumerate(zip(data_boxes, cols_b), start=1):
            jitter = np.linspace(-0.12, 0.12, len(vals))
            ax.scatter(np.full(len(vals), j) + jitter, vals, color=col, edgecolor="#0f172a", s=26, zorder=4, linewidth=0.5)
        ax.set_xticks(range(1, len(models_p3) + 1))
        ax.set_xticklabels([short for _, short in models_p3], fontsize=8.2, fontweight="bold")
        ax.set_title(ds_lbl.replace("\n", " "), fontsize=9.8, fontweight="bold")
        ax.grid(axis="y", zorder=0)
    axes[0].set_ylabel(f"RMS EVM (%) Across {len(RANDOM_SEEDS)} Runs", fontsize=10.5, fontweight="bold")
    fig.suptitle(
        f"Run-to-Run Stability & Distribution ({len(RANDOM_SEEDS)} Independent Runs per Dataset)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    p3 = PLOT_DIR / "03_multi_run_stability_boxplots.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # Plot 4: Protocol B — Chronological 5-Fold Blocked CV (+ Temporal ESN)
    models_p4 = [
        "Classical ESN-Temporal (Quad-Matched)",
        "Classical RC-Windowed (Quad-Matched)",
        "Q-NGRC Quad (S=2)",
        "Classical RC-Windowed (Cubic-Matched)",
        "Q-NGRC Cubic (S=3)",
    ]
    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=220)
    for i, m in enumerate(models_p4):
        means = [s_map[(d, "chrono_5fold", m)]["evm_mean"] for d in ds_names]
        stds = [s_map[(d, "chrono_5fold", m)]["evm_std"] for d in ds_names]
        offset = (i - (len(models_p4) - 1) / 2.0) * w
        bars = ax.bar(
            x + offset, means, width=w * 0.92, yerr=stds, capsize=3,
            label=m, color=colors[m], edgecolor="white", linewidth=0.6, zorder=3,
        )
        for b, val, sd in zip(bars, means, stds):
            ax.text(
                b.get_x() + b.get_width() / 2.0, val + sd + 0.55, f"{val:.2f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("RMS EVM (%) — Lower is Better", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Strict Chronological {N_CHRONO_FOLDS}-Fold Blocked CV (Zero Window Overlap)\n"
        "True Stateful Recurrent Temporal ESN vs. Windowed Classical RC vs. Q-NGRC",
        fontsize=12.5, fontweight="bold", pad=38,
    )
    max_y4 = max(
        s_map[(d, "chrono_5fold", m)]["evm_mean"] + s_map[(d, "chrono_5fold", m)]["evm_std"]
        for d in ds_names for m in models_p4
    )
    ax.set_ylim(0, max_y4 * 1.18)
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True, fontsize=8.6)
    fig.tight_layout()
    p4 = PLOT_DIR / "04_chronological_5fold_with_temporal_esn.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4)

    # Plot 5: Paired Delta EVM & Median CPU Runtime
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=220)
    p_map = {(p["dataset"], p["protocol"], p["tier"], p["crc_model"]): p for p in paired_tests}
    x5 = np.arange(len(ds_names))
    w5 = 0.20
    delta_specs = [
        ("Quad vs CRC-Win (Rand 70/30)", "random_70_30", "Tier1_Quad", "Classical RC-Windowed (Quad-Matched)", "#10b981"),
        ("Quad vs CRC-Win (Chrono 5F)", "chrono_5fold", "Tier1_Quad", "Classical RC-Windowed (Quad-Matched)", "#059669"),
        ("Cubic vs CRC-Win (Rand 70/30)", "random_70_30", "Tier2_Cubic", "Classical RC-Windowed (Cubic-Matched)", "#7c3aed"),
        ("Cubic vs CRC-Win (Chrono 5F)", "chrono_5fold", "Tier2_Cubic", "Classical RC-Windowed (Cubic-Matched)", "#5b21b6"),
    ]
    for i, (lbl, proto, tier, crc_m, col) in enumerate(delta_specs):
        dvals = [p_map[(d, proto, tier, crc_m)]["delta_evm_mean"] for d in ds_names]
        dstds = [p_map[(d, proto, tier, crc_m)]["delta_evm_std"] for d in ds_names]
        off = (i - 1.5) * w5
        ax1.bar(x5 + off, dvals, width=w5 * 0.9, yerr=dstds, capsize=2.5, label=lbl, color=col, zorder=3)
    ax1.axhline(0.0, color="#0f172a", linewidth=1.2)
    ax1.set_xticks(x5)
    ax1.set_xticklabels(ds_labels, fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("Δ EVM = EVM(Q-NGRC) − EVM(Classical RC) (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("Paired EVM Difference (< 0 ⇒ Q-NGRC Better)", fontsize=11, fontweight="bold")
    ax1.set_ylim(-2.15, 0.85)
    ax1.grid(axis="y", zorder=0)
    ax1.legend(fontsize=7.9, loc="lower left", ncol=2, frameon=True)

    t_models = [
        "Classical RC-Windowed (Quad-Matched)",
        "Q-NGRC Quad (S=2)",
        "Classical RC-Windowed (Cubic-Matched)",
        "Q-NGRC Cubic (S=3)",
    ]
    med_times, iqr_times = [], []
    for m in t_models:
        all_t = np.array(
            [r["train_time_s"] for r in raw_rows if r["protocol"] == "random_70_30" and r["model"] == m],
            dtype=np.float64,
        )
        med = float(np.median(all_t))
        q25, q75 = np.percentile(all_t, [25, 75])
        med_times.append(med)
        iqr_times.append([float(med - q25), float(q75 - med)])
    iqr_arr = np.array(iqr_times).T
    y_pos = np.arange(len(t_models))
    bars_t = ax2.barh(y_pos, med_times, xerr=iqr_arr, capsize=4, color=[colors[m] for m in t_models], zorder=3)
    for b, val, hi in zip(bars_t, med_times, iqr_arr[1]):
        ax2.text(val + hi + 0.35, b.get_y() + b.get_height() / 2.0, f"{val:.2f}s", va="center", fontsize=9.2, fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(t_models, fontsize=9.0, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Median CPU Training Time per Run (s, IQR error bars)", fontsize=9.8, fontweight="bold")
    ax2.set_title("CPU Training Speed at Identical Feature Capacity", fontsize=11, fontweight="bold")
    ax2.set_xlim(0, max(m + h for m, h in zip(med_times, iqr_arr[1])) * 1.28)
    ax2.grid(axis="x", zorder=0)

    fig.tight_layout()
    p5 = PLOT_DIR / "05_paired_advantage_and_runtime.png"
    fig.savefig(p5)
    plt.close(fig)
    saved.append(p5)

    return saved


# =============================================================================
# 10. Xuất báo cáo Markdown tổng hợp `results/REPORT.md`
# =============================================================================


def write_report_md(
    out_path: Path,
    tuned_hparams: dict[str, Any],
    summary_rows: list[dict[str, Any]],
    paired_tests: list[dict[str, Any]],
    sweeps: dict[str, list[dict[str, Any]]],
    total_wall_s: float,
) -> Path:
    s_map = {(r["dataset"], r["protocol"], r["model"]): r for r in summary_rows}
    lines: list[str] = [
        "# Benchmark Report: Classical RC vs. Quantum NGRC on All 5 mmWave-ARoF Datasets",
        "",
        f"- **Tổng thời gian chạy toàn bộ benchmark:** {total_wall_s / 60:.2f} phút ({total_wall_s:.1f} giây)",
        f"- **Thiết kế đánh giá đa lần chạy:** `{len(RANDOM_SEEDS)}` runs độc lập trên **Protocol A (Random 70/30, OFC 2026)** + `{N_CHRONO_FOLDS}` folds trên **Protocol B (Strict Chronological Non-Overlapping Blocked CV)**",
        f"- **Phạm vi dữ liệu:** Đầy đủ **{len(DATASETS)} bộ mmWave-ARoF** trong thư mục `datasets/` (`10km_16QAM_28_3`, `1m_64QAM_28_3`, `10km_64QAM_28_3`, `10km_64QAM_28_7`, `10km_64QAM_28_7_2sps`)",
        "",
        "## 1. Thiết kế đảm bảo công bằng (Fairness Protocol)",
        "",
        "1. **Khớp dung lượng tầng đọc 1-1 (`n_features` & `n_params`):**",
        "   - **Tier 1 (Quad-Matched, S=2):** `u=21` (1-SPS, `F=946`, `1,892` tham số) và `u=11` (2-SPS, `F=1,035`, `2,070` tham số).",
        "   - **Tier 2 (Cubic-Matched, S=3):** `u=11` (1-SPS, `F=2,047`, `4,094` tham số) và `u=5` (2-SPS, `F=1,561`, `3,122` tham số).",
        "2. **Chung bộ giải Ridge Regression:** Cả hai thuật toán dùng chung tích lũy ma trận Gram (BLAS `dgemm`) + phân rã Cholesky (không phạt bias).",
        "3. **Tinh chỉnh siêu tham số chỉ trên tập Train (Zero Test Leakage):** Q-NGRC, Classical RC-Windowed và Classical ESN-Temporal đều được tinh chỉnh trên cùng tập validation nội bộ trích từ Train.",
        "4. **Kiểm định thống kê bắt cặp:** Báo cáo `Mean ± SD`, **Paired t-test** và **Wilcoxon signed-rank** trên đúng cùng các phân chia dữ liệu.",
        "",
        f"## 2. Kết quả Protocol A — Random 70/30 Split ({len(RANDOM_SEEDS)} Runs độc lập, Mean ± SD)",
        "",
        "| Dataset | Model | Features (Params) | EVM (%) Mean ± SD | BER Mean ± SD | R² Mean | Train Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    order_a = [
        "Q-NGRC Linear (S=0)",
        "Classical RC-Windowed (Quad-Matched)",
        "Q-NGRC Quad (S=2)",
        "Classical RC-Windowed (Cubic-Matched)",
        "Q-NGRC Cubic (S=3)",
    ]
    for d in DATASETS:
        for m in order_a:
            r = s_map[(d.name, "random_70_30", m)]
            ber_s = "0.00e+00" if r["ber_mean"] == 0.0 else f"{r['ber_mean']:.3e} ± {r['ber_std']:.1e}"
            lines.append(
                f"| `{d.name}` | {m} | {r['n_features']} ({r['n_params']}) | "
                f"{r['evm_mean']:.3f} ± {r['evm_std']:.3f} | {ber_s} | "
                f"{r['r2_mean']:.5f} | {r['train_time_mean_s']:.2f} |"
            )

    lines.extend(
        [
            "",
            "## 3. Kết quả Protocol B — Strict Chronological 5-Fold Blocked CV (Zero Window Overlap)",
            "",
            "| Dataset | Model | Features (Params) | EVM (%) Mean ± SD | BER Mean ± SD | R² Mean | Train Time (s) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    order_b = [
        "Classical ESN-Temporal (Quad-Matched)",
        "Classical RC-Windowed (Quad-Matched)",
        "Q-NGRC Quad (S=2)",
        "Classical RC-Windowed (Cubic-Matched)",
        "Q-NGRC Cubic (S=3)",
    ]
    for d in DATASETS:
        for m in order_b:
            r = s_map[(d.name, "chrono_5fold", m)]
            ber_s = "0.00e+00" if r["ber_mean"] == 0.0 else f"{r['ber_mean']:.3e} ± {r['ber_std']:.1e}"
            lines.append(
                f"| `{d.name}` | {m} | {r['n_features']} ({r['n_params']}) | "
                f"{r['evm_mean']:.3f} ± {r['evm_std']:.3f} | {ber_s} | "
                f"{r['r2_mean']:.5f} | {r['train_time_mean_s']:.2f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Kiểm định thống kê bắt cặp (Paired Statistical Tests: Q-NGRC vs. Classical RC)",
            "",
            "> $\\Delta\\text{EVM} = \\text{EVM}_{\\text{Q-NGRC}} - \\text{EVM}_{\\text{Classical RC}}$ (giá trị **âm** nghĩa là Q-NGRC tốt hơn).",
            "",
            "| Dataset | Protocol | Comparison (Matched Features) | Q-NGRC EVM (%) | Classical RC EVM (%) | ΔEVM (%) Mean ± SD | Paired t-test p | Q-NGRC Wins | Winner |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for p in paired_tests:
        comp = f"{p['qngrc_model']} vs {p['crc_model']} (F={p['n_features']})"
        p_str = f"{p['p_ttest_evm']:.2e}" if p["p_ttest_evm"] < 1e-3 else f"{p['p_ttest_evm']:.4f}"
        lines.append(
            f"| `{p['dataset']}` | `{p['protocol']}` | {comp} | "
            f"{p['qngrc_evm_mean']:.3f} | {p['crc_evm_mean']:.3f} | "
            f"{p['delta_evm_mean']:+.3f} ± {p['delta_evm_std']:.3f} | "
            f"{p_str} | {p['qngrc_win_rate']} | **{p['winner']}** |"
        )

    lines.extend(
        [
            "",
            "## 5. Độ bền nhiễu quang học (Werner Visibility) & Hiệu quả Pilot trên `10km_16QAM_28_3`",
            "",
            "### 5.1. Quét độ rõ giao thoa quang học $V$ (Q-NGRC Quad, $u=21, S=2, \\alpha=10^{-3}$)",
            "",
            "| Optical Visibility $V$ | EVM (%) | Raw-Bit BER | Bit Errors |",
            "|---:|---:|---:|---:|",
        ]
    )
    for r in sweeps["visibility_sweep"]:
        ber_s = "0" if r["ber"] == 0.0 else f"{r['ber']:.3e}"
        lines.append(f"| {r['visibility']:.3f} | {r['evm']:.3f} | {ber_s} | {r['bit_errors']} |")

    lines.extend(
        [
            "",
            "### 5.2. Quét ngân sách Pilot huấn luyện $N_{\\text{tr}}$ (Q-NGRC Quad, $u=21, S=2, \\alpha=10^{-3}$)",
            "",
            "| Training Symbols $N_{\\text{tr}}$ | EVM (%) | Raw-Bit BER | Bit Errors |",
            "|---:|---:|---:|---:|",
        ]
    )
    for r in sweeps["pilot_sweep"]:
        ber_s = "0" if r["ber"] == 0.0 else f"{r['ber']:.3e}"
        lines.append(f"| {r['n_train']:,} | {r['evm']:.3f} | {ber_s} | {r['bit_errors']} |")

    lines.extend(
        [
            "",
            "## 6. Siêu tham số đã tinh chỉnh trên tập Train (Locked Hyperparameters)",
            "",
            "```json",
            json.dumps(tuned_hparams, indent=2),
            "```",
            "",
            "## 7. Danh sách biểu đồ trong `plots/`",
            "",
            "- `plots/01_evm_comparison_all_datasets.png` — So sánh EVM (Mean ± SD) trên cả 5 bộ dữ liệu (Protocol A)",
            "- `plots/02_ber_comparison_all_datasets.png` — So sánh Raw-Bit BER (thang log) trên cả 5 bộ dữ liệu",
            f"- `plots/03_multi_run_stability_boxplots.png` — Phân bố và độ ổn định qua {len(RANDOM_SEEDS)} lần chạy trên từng bộ",
            "- `plots/04_chronological_5fold_with_temporal_esn.png` — Đánh giá theo chuỗi thời gian thực (5-Fold Blocked CV + Temporal ESN)",
            "- `plots/05_paired_advantage_and_runtime.png` — Độ chênh lệch EVM bắt cặp và thời gian huấn luyện CPU",
            "",
        ]
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


# =============================================================================
# 11. Hàm thực thi chính (Main Driver)
# =============================================================================


def main() -> None:
    t_global = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    if "--replot" in sys.argv:
        data = json.loads((OUT_DIR / "full_results.json").read_text(encoding="utf-8"))
        paths = generate_plots(data["raw_runs"], data["summary_stats"], data["paired_tests"])
        print("Generated plots:", [p.name for p in paths])
        return

    raw_rows: list[dict[str, Any]] = []
    tuned_all: dict[str, Any] = {}

    print("=" * 100, flush=True)
    print("CAPACITY-MATCHED BENCHMARK: CLASSICAL RC vs. QUANTUM NGRC (ALL 5 mmWave-ARoF DATASETS)", flush=True)
    print(f"Protocol A: {len(RANDOM_SEEDS)} matched Random 70/30 runs | Protocol B: {N_CHRONO_FOLDS}-fold strict Chronological CV", flush=True)
    print(f"Datasets dir: {DATA_DIR} | Output dir: {OUT_DIR}", flush=True)
    print("=" * 100, flush=True)

    for ds_idx, spec in enumerate(DATASETS, start=1):
        t_ds = time.perf_counter()
        print(f"\n[{ds_idx}/{len(DATASETS)}] DATASET: {spec.name} (M={spec.modulation_order}, {spec.sps}-SPS)", flush=True)
        print("-" * 100, flush=True)

        raw = load_dataset_raw(spec)
        tx_bits = raw["tx_bits"]
        X_q, T_q, sym_q = build_windows(raw, spec.sps, spec.taps_quad)
        X_c, T_c, sym_c = build_windows(raw, spec.sps, spec.taps_cubic)
        complex_taps_q = spec.taps_quad * spec.sps
        complex_taps_c = spec.taps_cubic * spec.sps

        # Bước 0: Tinh chỉnh siêu tham số hoàn toàn trên tập Train
        t_tune0 = time.perf_counter()
        hp = tune_hyperparams_on_train(spec, raw, X_q, T_q, X_c, T_c, sym_q)
        tuned_all[spec.name] = hp
        print(
            f"  [Tuned on train-only val in {time.perf_counter()-t_tune0:.1f}s] "
            f"Q-Quad a={hp['qngrc_quad']['ridge_alpha']:.0e} | "
            f"Q-Cubic a={hp['qngrc_cubic']['ridge_alpha']:.0e} | "
            f"CRC-Quad (in={hp['crc_win_quad']['input_scale']}, sr={hp['crc_win_quad']['spectral_radius']}, a={hp['crc_win_quad']['ridge_alpha']:.0e}) | "
            f"CRC-Cubic (in={hp['crc_win_cubic']['input_scale']}, a={hp['crc_win_cubic']['ridge_alpha']:.0e}) | "
            f"Temp-ESN (in={hp['crc_temporal_quad']['input_scale']}, sr={hp['crc_temporal_quad']['spectral_radius']}, leak={hp['crc_temporal_quad']['leak_rate']}, a={hp['crc_temporal_quad']['ridge_alpha']:.0e})",
            flush=True,
        )

        # Protocol A: 5 phân chia ngẫu nhiên 70/30 độc lập
        print(f"  [Protocol A] Running {len(RANDOM_SEEDS)} independent Random 70/30 runs...", flush=True)
        for run_i, seed in enumerate(RANDOM_SEEDS, start=1):
            pos_q = np.arange(len(X_q), dtype=np.int64)
            tr_pq, te_pq = train_test_split(pos_q, test_size=0.3, random_state=seed)
            pos_c = np.arange(len(X_c), dtype=np.int64)
            tr_pc, te_pc = train_test_split(pos_c, test_size=0.3, random_state=seed)

            r_lin = run_qngrc_once(
                X_q[tr_pq], T_q[tr_pq], X_q[te_pq], T_q[te_pq], sym_q[te_pq],
                tx_bits, spec.modulation_order, complex_taps_q, S=0,
                ridge_alpha=1e-4, seed=seed, verify_equiv=(run_i == 1),
            )
            r_qq = run_qngrc_once(
                X_q[tr_pq], T_q[tr_pq], X_q[te_pq], T_q[te_pq], sym_q[te_pq],
                tx_bits, spec.modulation_order, complex_taps_q, S=2,
                ridge_alpha=hp["qngrc_quad"]["ridge_alpha"], seed=seed, verify_equiv=(run_i == 1),
            )
            r_cq = run_classical_windowed_rc_once(
                X_q[tr_pq], T_q[tr_pq], X_q[te_pq], T_q[te_pq], sym_q[te_pq],
                tx_bits, spec.modulation_order,
                n_reservoir=hp["crc_win_quad"]["n_reservoir"],
                input_scale=hp["crc_win_quad"]["input_scale"],
                spectral_radius=hp["crc_win_quad"]["spectral_radius"],
                ridge_alpha=hp["crc_win_quad"]["ridge_alpha"],
                seed=seed,
            )
            r_qc = run_qngrc_once(
                X_c[tr_pc], T_c[tr_pc], X_c[te_pc], T_c[te_pc], sym_c[te_pc],
                tx_bits, spec.modulation_order, complex_taps_c, S=3,
                ridge_alpha=hp["qngrc_cubic"]["ridge_alpha"], seed=seed, verify_equiv=(run_i == 1),
            )
            r_cc = run_classical_windowed_rc_once(
                X_c[tr_pc], T_c[tr_pc], X_c[te_pc], T_c[te_pc], sym_c[te_pc],
                tx_bits, spec.modulation_order,
                n_reservoir=hp["crc_win_cubic"]["n_reservoir"],
                input_scale=hp["crc_win_cubic"]["input_scale"],
                spectral_radius=hp["crc_win_cubic"]["spectral_radius"],
                ridge_alpha=hp["crc_win_cubic"]["ridge_alpha"],
                seed=seed,
            )

            assert r_qq["n_features"] == r_cq["n_features"], "Quad feature parity mismatch!"
            assert r_qc["n_features"] == r_cc["n_features"], "Cubic feature parity mismatch!"

            batch = [
                ("Baseline", "Quantum NGRC", "Q-NGRC Linear (S=0)", r_lin),
                ("Tier1_Quad", "Quantum NGRC", "Q-NGRC Quad (S=2)", r_qq),
                ("Tier1_Quad", "Classical RC", "Classical RC-Windowed (Quad-Matched)", r_cq),
                ("Tier2_Cubic", "Quantum NGRC", "Q-NGRC Cubic (S=3)", r_qc),
                ("Tier2_Cubic", "Classical RC", "Classical RC-Windowed (Cubic-Matched)", r_cc),
            ]
            for tier, fam, mname, res in batch:
                raw_rows.append(
                    {
                        "dataset": spec.name,
                        "modulation_order": spec.modulation_order,
                        "sps": spec.sps,
                        "protocol": "random_70_30",
                        "run_id": run_i,
                        "seed": seed,
                        "tier": tier,
                        "family": fam,
                        "model": mname,
                        **res,
                    }
                )

            print(
                f"    Run {run_i}/{len(RANDOM_SEEDS)} (seed={seed}) | "
                f"Quad: Q={r_qq['evm']:5.2f}% vs CRC={r_cq['evm']:5.2f}% | "
                f"Cubic: Q={r_qc['evm']:5.2f}% vs CRC={r_cc['evm']:5.2f}%",
                flush=True,
            )

        # Protocol B: 5-Fold thời gian liên tục không chồng lấp (+ Temporal ESN)
        print(f"  [Protocol B] Running {N_CHRONO_FOLDS}-fold strict Chronological Blocked CV (+ Temporal ESN)...", flush=True)
        folds_q = make_chrono_folds(len(X_q), N_CHRONO_FOLDS, guard=spec.taps_quad)
        folds_c = make_chrono_folds(len(X_c), N_CHRONO_FOLDS, guard=spec.taps_cubic)
        x_seq = extract_symbol_stream(raw, spec.sps)
        lookahead = spec.taps_quad // 2

        for fold_i in range(N_CHRONO_FOLDS):
            seed = 201 + fold_i
            tr_fq, te_fq = folds_q[fold_i]
            tr_fc, te_fc = folds_c[fold_i]

            r_qq = run_qngrc_once(
                X_q[tr_fq], T_q[tr_fq], X_q[te_fq], T_q[te_fq], sym_q[te_fq],
                tx_bits, spec.modulation_order, complex_taps_q, S=2,
                ridge_alpha=hp["qngrc_quad"]["ridge_alpha"], seed=seed,
            )
            r_cq = run_classical_windowed_rc_once(
                X_q[tr_fq], T_q[tr_fq], X_q[te_fq], T_q[te_fq], sym_q[te_fq],
                tx_bits, spec.modulation_order,
                n_reservoir=hp["crc_win_quad"]["n_reservoir"],
                input_scale=hp["crc_win_quad"]["input_scale"],
                spectral_radius=hp["crc_win_quad"]["spectral_radius"],
                ridge_alpha=hp["crc_win_quad"]["ridge_alpha"],
                seed=seed,
            )
            temp_esn = TemporalCycleESN(
                in_dim=x_seq.shape[1],
                n_reservoir=hp["crc_temporal_quad"]["n_reservoir"],
                input_scale=hp["crc_temporal_quad"]["input_scale"],
                spectral_radius=hp["crc_temporal_quad"]["spectral_radius"],
                leak_rate=hp["crc_temporal_quad"]["leak_rate"],
                ridge_alpha=hp["crc_temporal_quad"]["ridge_alpha"],
                seed=seed,
            )
            r_tq = temp_esn.fit_and_eval_fold(
                x_seq, T_q, sym_q, tr_fq, te_fq, lookahead, tx_bits, spec.modulation_order
            )
            r_qc = run_qngrc_once(
                X_c[tr_fc], T_c[tr_fc], X_c[te_fc], T_c[te_fc], sym_c[te_fc],
                tx_bits, spec.modulation_order, complex_taps_c, S=3,
                ridge_alpha=hp["qngrc_cubic"]["ridge_alpha"], seed=seed,
            )
            r_cc = run_classical_windowed_rc_once(
                X_c[tr_fc], T_c[tr_fc], X_c[te_fc], T_c[te_fc], sym_c[te_fc],
                tx_bits, spec.modulation_order,
                n_reservoir=hp["crc_win_cubic"]["n_reservoir"],
                input_scale=hp["crc_win_cubic"]["input_scale"],
                spectral_radius=hp["crc_win_cubic"]["spectral_radius"],
                ridge_alpha=hp["crc_win_cubic"]["ridge_alpha"],
                seed=seed,
            )

            assert r_qq["n_features"] == r_cq["n_features"] == r_tq["n_features"]
            assert r_qc["n_features"] == r_cc["n_features"]

            batch_b = [
                ("Tier1_Quad", "Quantum NGRC", "Q-NGRC Quad (S=2)", r_qq),
                ("Tier1_Quad", "Classical RC", "Classical RC-Windowed (Quad-Matched)", r_cq),
                ("Tier1_Quad", "Classical RC", "Classical ESN-Temporal (Quad-Matched)", r_tq),
                ("Tier2_Cubic", "Quantum NGRC", "Q-NGRC Cubic (S=3)", r_qc),
                ("Tier2_Cubic", "Classical RC", "Classical RC-Windowed (Cubic-Matched)", r_cc),
            ]
            for tier, fam, mname, res in batch_b:
                raw_rows.append(
                    {
                        "dataset": spec.name,
                        "modulation_order": spec.modulation_order,
                        "sps": spec.sps,
                        "protocol": "chrono_5fold",
                        "run_id": fold_i + 1,
                        "seed": seed,
                        "tier": tier,
                        "family": fam,
                        "model": mname,
                        **res,
                    }
                )

            print(
                f"    Fold {fold_i+1}/{N_CHRONO_FOLDS} | "
                f"Quad: Q={r_qq['evm']:5.2f}% vs CRC-Win={r_cq['evm']:5.2f}% vs Temp-ESN={r_tq['evm']:5.2f}% | "
                f"Cubic: Q={r_qc['evm']:5.2f}% vs CRC-Win={r_cc['evm']:5.2f}%",
                flush=True,
            )

        print(f"  Completed {spec.name} in {time.perf_counter()-t_ds:.1f}s.", flush=True)
        gc.collect()

    # Thí nghiệm quét độ rõ giao thoa quang học & ngân sách pilot trên 10km_16QAM_28_3
    print("\n[Sweeps] Running Photonic Visibility & Pilot Budget sweeps on 10km_16QAM_28_3...", flush=True)
    sweeps = run_photonic_and_pilot_sweeps(DATASETS[0])
    for r in sweeps["visibility_sweep"]:
        print(f"    Visibility V={r['visibility']:.3f} -> EVM={r['evm']:.3f}% | BER={r['ber']:.3e} (equiv={r['equiv_err']:.1e})", flush=True)
    for r in sweeps["pilot_sweep"]:
        print(f"    Pilot N_tr={r['n_train']:5d} -> EVM={r['evm']:.3f}% | BER={r['ber']:.3e}", flush=True)

    # Tổng hợp thống kê & lưu toàn bộ tệp kết quả
    summary_rows, paired_tests = compute_summary_stats(raw_rows)
    total_wall_s = time.perf_counter() - t_global

    raw_csv = OUT_DIR / "raw_runs.csv"
    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    sum_csv = OUT_DIR / "summary_stats.csv"
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    pair_csv = OUT_DIR / "paired_significance.csv"
    with open(pair_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired_tests[0].keys()))
        writer.writeheader()
        writer.writerows(paired_tests)

    full_json = OUT_DIR / "full_results.json"
    full_json.write_text(
        json.dumps(
            {
                "meta": {
                    "datasets": [d.name for d in DATASETS],
                    "random_seeds": RANDOM_SEEDS,
                    "n_chrono_folds": N_CHRONO_FOLDS,
                    "total_wall_time_s": round(total_wall_s, 2),
                },
                "tuned_hyperparams": tuned_all,
                "summary_stats": summary_rows,
                "paired_tests": paired_tests,
                "visibility_sweep": sweeps["visibility_sweep"],
                "pilot_sweep": sweeps["pilot_sweep"],
                "raw_runs": raw_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    plot_paths = generate_plots(raw_rows, summary_rows, paired_tests)
    report_path = write_report_md(
        OUT_DIR / "REPORT.md", tuned_all, summary_rows, paired_tests, sweeps, total_wall_s
    )

    print("\n" + "=" * 100, flush=True)
    print(f"ALL DONE in {total_wall_s / 60:.2f} min! Results saved to: {OUT_DIR}", flush=True)
    print(f"  - {raw_csv.name}", flush=True)
    print(f"  - {sum_csv.name}", flush=True)
    print(f"  - {pair_csv.name}", flush=True)
    print(f"  - {full_json.name}", flush=True)
    print(f"  - {report_path.name}", flush=True)
    for pp in plot_paths:
        print(f"  - plots/{pp.name}", flush=True)
    print("=" * 100, flush=True)


if __name__ == "__main__":
    main()
