r"""
Quantum Next-Generation Reservoir Computing (Q-NGRC) Equalizer
for mmWave Analog Radio-over-Fiber (ARoF) Fiber-Wireless Links.

Tích hợp mô hình lõi `QuantumNGRC` từ `qngrc_simulation.py`
(Wang et al., arXiv:2502.16938v1) với bộ tiện ích QAM/EVM/BER tương thích MATLAB
trong `utils_qam.py`:

Pipeline cân bằng tín hiệu lượng tử (Quantum Equalization Pipeline):
  1. Cửa sổ trượt đối xứng (Centered Sliding Window):
     Gom `num_taps` symbol phức liên tiếp quanh symbol tâm k thành vector thực
     v_k \in R^{N_s} (N_s = 2 * num_taps cho 1-SPS hoặc 4 * num_taps cho 2-SPS).
  2. Dịch dương trên tập Train (Train-Only Positivity Shift):
     Ánh xạ I/Q lưỡng cực vào khoảng dương [0.05, 0.95] chỉ sử dụng min/max của
     tập Train nhằm bảo toàn dấu I/Q qua phép đo chiếu chuẩn |<i|Q_lin>| = v_i / ||v||
     mà không gây rò rỉ dữ liệu tập Test.
  3. Mã hóa biên độ & Trạng thái phi tuyến tích Tensor (Amplitude Encoding & Tensor Product):
     - Trạng thái tuyến tính: |Q_{k,lin}> = (1 / ||v_k||) sum_i v_{k,i} |i>
       trên n_lin = ceil(log2(N_s)) qubit.
     - Trạng thái phi tuyến bậc S: |Q_{k,nonlin}^S> = |Q_{k,lin}>^{\otimes S}
       trên S * n_lin qubit (với mô hình nhiễu quang học Werner visibility V <= 1).
  4. Đo chiếu trong cơ sở tính toán & Tái chuẩn hóa (Computational-Basis Measurement):
     Thu đặc trưng s_k (tuyến tính) và r_k (đa thức bậc S gồm C(N_s + S - 1, S) đơn thức).
  5. Tầng đọc tuyến tính Ridge (Closed-Form Streaming Ridge Readout):
     Tích lũy ma trận Gram G = F^T F theo khối (streaming) và giải bằng Cholesky
     (không phạt hệ số tự do bias) để tìm ma trận trọng số W_out tối ưu toàn cục.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from qngrc_simulation import QuantumNGRC
from utils_qam import (
    bits_for_symbol_indices,
    calculate_ber,
    calculate_evm,
    qam_demod,
)

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "datasets"

# Kết quả tham chiếu từ bộ chuẩn OFC 2026 (Zhao et al.) trên 10km_16QAM_28_3.npz
# (cùng chuẩn chia 70/30, NUM_TAPS=21, raw-bit BER)
OFC_BASELINES_10KM_16QAM_28_3 = [
    {"name": "XGBoost (OFC Baseline)", "mse": 0.0098, "evm": 9.92, "r2": 0.9902, "ber": 5.818412e-03},
    {"name": "MLP (OFC Baseline)", "mse": 0.0090, "evm": 9.47, "r2": 0.9910, "ber": 1.667167e-05},
    {"name": "GRU (OFC Baseline)", "mse": 0.0042, "evm": 6.44, "r2": 0.9958, "ber": 2.917542e-04},
    {"name": "Transformer (OFC Baseline)", "mse": 0.0005, "evm": 2.31, "r2": 0.9995, "ber": 0.0},
    {"name": "LSTM (OFC Baseline)", "mse": 0.00003, "evm": 0.55, "r2": 1.0000, "ber": 8.335834e-06},
]


def prepare_sliding_windows(
    received_symbols: np.ndarray,
    total_tx_symbols: np.ndarray,
    num_taps: int = 21,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Tạo cửa sổ trượt đối xứng tâm k gồm `num_taps` symbol phức (1-SPS).

    Args:
        received_symbols: Mảng 1D symbol phức thu được r[n].
        total_tx_symbols: Mảng 1D symbol phức phát chuẩn s[n].
        num_taps: Số tap symbol (số lẻ, ví dụ 21 hoặc 11).

    Returns:
        X_real: Ma trận (num_examples, 2 * num_taps) chứa các thành phần I/Q xen kẽ.
        T_real: Ma trận đích (num_examples, 2) chứa [I_tx, Q_tx] tại tâm cửa sổ.
        symbol_indices: Chỉ số symbol gốc để ánh xạ chính xác vào chuỗi `tx_bits`.
    """
    rx = np.asarray(received_symbols, dtype=np.complex128).reshape(-1)
    tx = np.asarray(total_tx_symbols, dtype=np.complex128).reshape(-1)
    tap_delay = num_taps // 2
    num_symbols = len(tx)
    num_examples = num_symbols - 2 * tap_delay

    # Vector hóa trích xuất cửa sổ trượt đối xứng [k - L, ..., k, ..., k + L]
    idx = np.arange(num_examples)[:, None] + np.arange(num_taps)[None, :]
    X_complex = rx[idx]
    T_complex = tx[tap_delay : num_symbols - tap_delay]

    X_real = np.empty((num_examples, 2 * num_taps), dtype=np.float64)
    X_real[:, 0::2] = X_complex.real
    X_real[:, 1::2] = X_complex.imag
    T_real = np.column_stack([T_complex.real, T_complex.imag])
    symbol_indices = np.arange(tap_delay, num_symbols - tap_delay, dtype=np.int64)
    return X_real, T_real, symbol_indices


class QuantumNGRCEqualizer:
    r"""
    Bộ cân bằng kênh quang-vô tuyến dựa trên Quantum NGRC (`qngrc_simulation.py`).

    Mỗi cửa sổ trượt `num_taps` mẫu phức (N_s = 2 * num_taps thành phần thực I/Q)
    được mã hóa biên độ vào trạng thái lượng tử tuyến tính |Q_{k,lin}> trên
    n_lin = ceil(log2(N_s)) qubit và trạng thái tích tensor bậc S
    |Q_{k,nonlin}^S> = |Q_{k,lin}>^{\otimes S} trên S * n_lin qubit.
    Sau phép đo chiếu trong cơ sở tính toán (có hỗ trợ mô phỏng độ rõ giao thoa
    quang học Werner visibility V <= 1) và tái chuẩn hóa theo chuẩn ||v_k||,
    tầng đọc tuyến tính W_out được giải ở dạng đóng bằng Ridge Regression.
    """

    def __init__(
        self,
        num_taps: int = 21,
        S: int = 2,
        ridge_alpha: float = 1e-4,
        visibility: float = 1.0,
        shift_low: float = 0.05,
        shift_high: float = 0.95,
        include_bias: bool = True,
        renormalize: bool = True,
        seed: int = 42,
    ) -> None:
        self.num_taps = num_taps
        self.tap_delay = num_taps // 2
        self.S = S
        self.ridge_alpha = ridge_alpha
        self.visibility = visibility
        self.shift_low = shift_low
        self.shift_high = shift_high
        self.include_bias = include_bias
        self.renormalize = renormalize
        self.seed = seed

        # Khởi tạo mô hình lõi QuantumNGRC (statevector + projective measurement)
        self.qngrc = QuantumNGRC(
            d=2,
            u=num_taps,
            q=1,
            S=S,
            include_bias=include_bias,
            renormalize=renormalize,
            ridge_alpha=ridge_alpha,
            visibility=visibility,
            shots=None,
            seed=seed,
        )

        # Lưu sẵn danh sách các tổ hợp lặp (i_1 <= ... <= i_S) để vector hóa phép đo
        if S > 0:
            self._tuple_arr = np.array(self.qngrc.nonlin_tuples, dtype=np.int64)  # (N_r, S)
        else:
            self._tuple_arr = np.empty((0, 0), dtype=np.int64)

        self.x_min_: np.ndarray | None = None
        self.x_max_: np.ndarray | None = None
        self.x_span_: np.ndarray | None = None
        self.W_out_: np.ndarray | None = None

    def _fit_scaler(self, X_train: np.ndarray) -> None:
        """Tính cận min/max theo từng chiều I/Q chỉ trên tập Train (tránh data leakage)."""
        self.x_min_ = X_train.min(axis=0)
        self.x_max_ = X_train.max(axis=0)
        span = self.x_max_ - self.x_min_
        self.x_span_ = np.where(span > 1e-12, span, 1.0)

    def _scale_positive(self, X: np.ndarray) -> np.ndarray:
        """
        Ánh xạ biên độ I/Q lưỡng cực vào miền dương [shift_low, shift_high]
        để phép đo cơ sở tính toán sqrt(|<i|Q_{k,lin}>|^2) * ||v|| = v_i
        bảo toàn đầy đủ thông tin dấu âm/dương của tín hiệu I và Q.
        """
        assert self.x_min_ is not None and self.x_span_ is not None
        scaled = self.shift_low + (self.shift_high - self.shift_low) * (X - self.x_min_) / self.x_span_
        return np.clip(scaled, 1e-4, 1.5)

    def extract_features_batch(self, X_pos: np.ndarray, chunk_size: int = 8192) -> np.ndarray:
        """
        Trích xuất vector đặc trưng lượng tử theo lô (tương đương toán học chính xác
        với `QuantumNGRC.extract_features()` trong `qngrc_simulation.py`).

        Returns:
            Ma trận đặc trưng F có kích thước (N, n_features) gồm [1, s_k, r_k].
        """
        N = X_pos.shape[0]
        n_feat = self.qngrc.n_features
        dim_lin = self.qngrc.dim_lin
        V = self.visibility
        S = self.S
        N_s = self.qngrc.N_s

        # Khớp chính xác cơ chế của QuantumNGRC: tích tensor tường minh khi dim_lin^S <= 16384,
        # và cơ chế chuẩn bị lặp S bản sao độc lập cho không gian Hilbert lớn (Section IV).
        explicit_tensor = (dim_lin**S <= 16384) if S > 0 else False
        dim_nonlin = dim_lin**S if explicit_tensor else dim_lin

        out = np.empty((N, n_feat), dtype=np.float64)
        col_lin_start = 1 if self.include_bias else 0
        col_nl_start = col_lin_start + N_s

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            V_chunk = X_pos[start:end]  # (B, N_s)
            norms = np.linalg.norm(V_chunk, axis=1, keepdims=True)  # (B, 1)
            safe_norms = np.where(norms > 1e-15, norms, 1.0)
            amps = np.where(norms > 1e-15, V_chunk / safe_norms, 0.0)  # (B, N_s)

            # Xác suất Born tuyến tính |<i|Q_{k,lin}>|^2 (và nhiễu Werner nếu V < 1)
            probs_lin_ideal = amps**2
            if V < 1.0:
                probs_lin = np.clip(V * probs_lin_ideal + (1.0 - V) / dim_lin, 0.0, 1.0)
            else:
                probs_lin = probs_lin_ideal

            s_k = np.sqrt(probs_lin)
            if self.renormalize:
                s_k = s_k * norms

            if self.include_bias:
                out[start:end, 0] = 1.0
            out[start:end, col_lin_start:col_nl_start] = s_k

            if S > 0:
                if V >= 1.0 and self.renormalize:
                    # Khi V=1.0 và tái chuẩn hóa: sqrt(prod_m |<i_m|Q_lin>|^2) * ||v||^S
                    # đồng nhất tuyệt đối (<1e-15) với prod_m s_k[:, i_m].
                    r_k = s_k[:, self._tuple_arr[:, 0]].copy()
                    for m in range(1, S):
                        r_k *= s_k[:, self._tuple_arr[:, m]]
                    out[start:end, col_nl_start:] = r_k
                else:
                    if explicit_tensor:
                        # Mô hình trạng thái trộn Werner trên không gian tensor D = dim_lin^S
                        p_prod = np.ones((end - start, self.qngrc.N_r), dtype=np.float64)
                        for m in range(S):
                            p_prod *= probs_lin_ideal[:, self._tuple_arr[:, m]]
                        if V < 1.0:
                            probs_nl = np.clip(V * p_prod + (1.0 - V) / dim_nonlin, 0.0, 1.0)
                        else:
                            probs_nl = p_prod
                    else:
                        # Chuẩn bị lặp lại S bản sao |Q_{k,lin}> (mỗi bản sao chịu visibility V)
                        probs_nl = np.ones((end - start, self.qngrc.N_r), dtype=np.float64)
                        for m in range(S):
                            probs_nl *= probs_lin[:, self._tuple_arr[:, m]]

                    r_k = np.sqrt(probs_nl)
                    if self.renormalize:
                        r_k = r_k * (norms**S)
                    out[start:end, col_nl_start:] = r_k

        return out

    def verify_equivalence(self, X_sample: np.ndarray) -> float:
        """
        Kiểm chứng đơn vị: khẳng định phép trích xuất theo lô khớp hoàn toàn
        (< 1e-12) với mô phỏng statevector tường minh trong `QuantumNGRC`.
        """
        X_pos = self._scale_positive(X_sample)
        F_batch = self.extract_features_batch(X_pos)
        F_scalar = np.vstack([self.qngrc.extract_features(row) for row in X_pos])
        max_diff = float(np.max(np.abs(F_batch - F_scalar)))
        assert max_diff < 1e-12, f"Batch vs scalar Q-NGRC mismatch: {max_diff:.3e}"
        return max_diff

    def fit_readout_streaming(
        self, X_tr_pos: np.ndarray, T_train: np.ndarray, chunk_size: int = 4096
    ) -> None:
        """
        Huấn luyện tầng đọc Ridge dạng đóng theo kiểu streaming (tích lũy ma trận Gram
        G = F^T F và RHS = F^T T từng khối), tiết kiệm RAM (<60 MB cho S=3) nhưng
        cho nghiệm chính xác tuyệt đối bằng Cholesky (với dự phòng eigh).
        """
        N = X_tr_pos.shape[0]
        n_feat = self.qngrc.n_features
        G = np.zeros((n_feat, n_feat), dtype=np.float64)
        RHS = np.zeros((n_feat, T_train.shape[1]), dtype=np.float64)

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            F_c = self.extract_features_batch(X_tr_pos[start:end], chunk_size=chunk_size)
            G += F_c.T @ F_c
            RHS += F_c.T @ T_train[start:end]

        if self.ridge_alpha > 0.0:
            G_reg = G.copy()
            # Không áp dụng phạt L2 lên hệ số tự do bias (cột 0)
            start_reg = 1 if self.include_bias else 0
            idx = np.arange(start_reg, n_feat)
            G_reg[idx, idx] += self.ridge_alpha
            try:
                c, lower = cho_factor(G_reg, overwrite_a=False, check_finite=False)
                W_T = np.asarray(cho_solve((c, lower), RHS, check_finite=False), dtype=np.float64)
                self.W_out_ = W_T.T
                self.qngrc.W_out = self.W_out_
                return
            except np.linalg.LinAlgError:
                pass

        # Dự phòng bằng phân rã trị riêng đối xứng nếu ma trận suy biến hạng
        eigvals, eigvecs = np.linalg.eigh(G)
        tol = max(N, n_feat) * np.finfo(np.float64).eps * (eigvals[-1] if eigvals.size else 1.0)
        if self.ridge_alpha > 0.0:
            inv_e = 1.0 / (np.maximum(eigvals, 0.0) + self.ridge_alpha)
        else:
            inv_e = np.where(eigvals > tol, 1.0 / eigvals, 0.0)
        W_T = (eigvecs * inv_e) @ (eigvecs.T @ RHS)
        self.W_out_ = W_T.T
        self.qngrc.W_out = self.W_out_

    def predict_streaming(self, X_pos: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
        """Dự đoán symbol I/Q theo từng khối để tối ưu bộ nhớ."""
        assert self.W_out_ is not None
        N = X_pos.shape[0]
        T_pred = np.empty((N, self.W_out_.shape[0]), dtype=np.float64)
        W_T = self.W_out_.T
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            F_c = self.extract_features_batch(X_pos[start:end], chunk_size=chunk_size)
            T_pred[start:end] = F_c @ W_T
        return T_pred

    def fit_and_evaluate(
        self,
        X_train: np.ndarray,
        T_train: np.ndarray,
        X_test: np.ndarray,
        T_test: np.ndarray,
        test_symbol_indices: np.ndarray,
        tx_bits: np.ndarray,
        modulation_order: int,
        eval_visibility: float | None = None,
        verify_n: int = 8,
    ) -> dict:
        """Huấn luyện, đánh giá đầy đủ (MSE, EVM, R2, BER) và đo thời gian thực thi."""
        t0 = time.perf_counter()
        self._fit_scaler(X_train)

        max_equiv_err = 0.0
        if verify_n > 0:
            max_equiv_err = self.verify_equivalence(X_train[:verify_n])

        X_tr_pos = self._scale_positive(X_train)
        t_feat = time.perf_counter()

        self.fit_readout_streaming(X_tr_pos, T_train, chunk_size=4096)
        assert self.W_out_ is not None
        t_fit = time.perf_counter()

        orig_v = self.visibility
        if eval_visibility is not None:
            self.visibility = eval_visibility
        X_te_pos = self._scale_positive(X_test)
        T_pred = self.predict_streaming(X_te_pos, chunk_size=4096)
        self.visibility = orig_v
        t_eval = time.perf_counter()

        actual_symbols = T_test[:, 0] + 1j * T_test[:, 1]
        eq_symbols = T_pred[:, 0] + 1j * T_pred[:, 1]
        rx_center = X_test[:, 2 * self.tap_delay] + 1j * X_test[:, 2 * self.tap_delay + 1]

        mse_before = float(np.mean(np.abs(actual_symbols - rx_center) ** 2))
        mse_after = float(np.mean(np.abs(actual_symbols - eq_symbols) ** 2))
        evm_before = calculate_evm(actual_symbols, rx_center, percent=True)
        evm_after = calculate_evm(actual_symbols, eq_symbols, percent=True)
        r2_before = float(r2_score(T_test, np.column_stack([rx_center.real, rx_center.imag])))
        r2_after = float(r2_score(T_test, T_pred))

        rx_bits_before = qam_demod(rx_center, modulation_order, unit_power=True)
        rx_bits_after = qam_demod(eq_symbols, modulation_order, unit_power=True)
        tx_bits_actual = bits_for_symbol_indices(tx_bits, test_symbol_indices, modulation_order)

        bit_errors_before, ber_before = calculate_ber(tx_bits_actual, rx_bits_before)
        bit_errors_after, ber_after = calculate_ber(tx_bits_actual, rx_bits_after)

        return {
            "num_taps": self.num_taps,
            "S": self.S,
            "ridge_alpha": self.ridge_alpha,
            "visibility": self.visibility,
            "n_qubits_lin": self.qngrc.n_qubits_lin,
            "n_qubits_nonlin": self.qngrc.n_qubits_nonlin,
            "n_features": self.qngrc.n_features,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "num_test_bits": len(tx_bits_actual),
            "mse_before": mse_before,
            "mse_after": mse_after,
            "evm_before": evm_before,
            "evm_after": evm_after,
            "r2_before": r2_before,
            "r2_after": r2_after,
            "bit_errors_before": bit_errors_before,
            "ber_before": ber_before,
            "bit_errors_after": bit_errors_after,
            "ber_after": ber_after,
            "feat_time_s": round(t_feat - t0, 3),
            "fit_time_s": round(t_fit - t_feat, 3),
            "train_time_s": round(t_fit - t0, 3),
            "eval_time_s": round(t_eval - t_fit, 3),
            "equiv_err": max_equiv_err,
            "eq_symbols": eq_symbols,
            "actual_symbols": actual_symbols,
            "received_symbols": rx_center,
        }


def run_single_dataset_demo(
    npz_path: Path,
    modulation_order: int = 16,
    configs: list[dict] | None = None,
    test_size: float = 0.3,
    random_state: int = 42,
) -> list[dict]:
    """Chạy nhanh Q-NGRC trên một file `.npz` trong `datasets/`."""
    data = np.load(npz_path)
    rx_syms = data["input"].flatten()
    tx_syms = data["label"].flatten()
    tx_bits = data["tx_bits"]

    if configs is None:
        configs = [
            {"label": "Q-NGRC Linear (u=21, S=0)", "num_taps": 21, "S": 0, "ridge_alpha": 1e-4},
            {"label": "Q-NGRC Quad   (u=21, S=2)", "num_taps": 21, "S": 2, "ridge_alpha": 1e-4},
            {"label": "Q-NGRC Cubic  (u=11, S=3)", "num_taps": 11, "S": 3, "ridge_alpha": 1e-4},
        ]

    results = []
    for cfg in configs:
        num_taps = cfg["num_taps"]
        S = cfg["S"]
        ridge_alpha = cfg.get("ridge_alpha", 1e-4)
        visibility = cfg.get("visibility", 1.0)
        n_train_limit = cfg.get("n_train_limit", None)
        label = cfg["label"]

        X_real, T_real, sym_idx = prepare_sliding_windows(rx_syms, tx_syms, num_taps=num_taps)
        split_out = train_test_split(
            X_real, T_real, sym_idx, test_size=test_size, random_state=random_state
        )
        X_train = np.asarray(split_out[0], dtype=np.float64)
        X_test = np.asarray(split_out[1], dtype=np.float64)
        T_train = np.asarray(split_out[2], dtype=np.float64)
        T_test = np.asarray(split_out[3], dtype=np.float64)
        test_sym_idx = np.asarray(split_out[5], dtype=np.int64)

        if n_train_limit is not None and n_train_limit < len(X_train):
            X_train = X_train[:n_train_limit]
            T_train = T_train[:n_train_limit]

        eq = QuantumNGRCEqualizer(
            num_taps=num_taps,
            S=S,
            ridge_alpha=ridge_alpha,
            visibility=visibility,
            seed=random_state,
        )
        res = eq.fit_and_evaluate(
            X_train,
            T_train,
            X_test,
            T_test,
            test_sym_idx,
            tx_bits,
            modulation_order=modulation_order,
        )
        res["label"] = label
        results.append(res)

        print(
            f"  [{label:28s}] Qubits={res['n_qubits_lin']:2d}->{res['n_qubits_nonlin']:2d} | "
            f"Feat={res['n_features']:4d} | EVM={res['evm_after']:5.2f}% | "
            f"R2={res['r2_after']:.5f} | BER={res['ber_after']:.3e} | "
            f"Time={res['train_time_s']:.2f}s (equiv={res['equiv_err']:.1e})"
        )
    return results


def main() -> None:
    """Chạy nhanh kiểm tra Q-NGRC trên bộ 10km_16QAM_28_3.npz."""
    default_npz = DATA_DIR / "10km_16QAM_28_3.npz"
    if not default_npz.exists():
        print(f"Dataset not found: {default_npz}", file=sys.stderr)
        sys.exit(1)

    print("=" * 92)
    print("Quantum NGRC Equalizer — Quick Verification on datasets/10km_16QAM_28_3.npz")
    print("=" * 92)
    res = run_single_dataset_demo(default_npz, modulation_order=16)

    print("\nSummary (JSON preview):")
    stripped = [
        {k: v for k, v in r.items() if k not in ("eq_symbols", "actual_symbols", "received_symbols")}
        for r in res
    ]
    print(json.dumps(stripped, indent=2))


if __name__ == "__main__":
    main()
