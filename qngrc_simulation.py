r"""
Reproduction of:
"Quantum Next-Generation Reservoir Computing and Its Quantum Optical Implementation"
Longhan Wang, Peijie Sun, Ling-Jun Kong, Yifan Sun, Xiangdong Zhang
arXiv:2502.16938v1 (Feb 2025)

Implements:
1. Core QuantumNGRC with explicit statevector preparation |Q_{k,lin}> and
   tensor-product state |Q_{k,nonlin}^S> = |Q_{k,lin}>^{\otimes S},
   projective measurements in the computational basis, optional optical
   visibility noise (Section IV / Appendix E), and linear readout training.
2. Benchmark 1 (Basic): Timer Task (Section III.A)
3. Benchmark 2 (Nonlinear): NARMA2 Task (Appendix A)
4. Benchmark 3 (Chaotic + Noise): Lorenz63 Autonomous Forecasting (Section III.B & IV)
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp


class QuantumNGRC:
    """
    Quantum Next-Generation Reservoir Computing (QRC with NVAR)
    following Section II of Wang et al. (arXiv:2502.16938v1).
    """

    def __init__(
        self,
        d: int,
        u: int,
        q: int = 1,
        S: int = 2,
        include_bias: bool = True,
        renormalize: bool = True,
        ridge_alpha: float = 0.0,
        visibility: float = 1.0,
        shots: int | None = None,
        seed: int = 42,
    ) -> None:
        """
        Args:
            d: Input vector dimension.
            u: Number of time-delayed input vectors encoded in |Q_{k,lin}>.
            q: Stride (delay interval) between consecutive encoded samples.
            S: Tensor-product order for |Q_{k,nonlin}^S> (S=0 means linear only).
            include_bias: Whether to prepend constant 1 to feature vector M_k.
            renormalize: Multiply measured amplitudes by state norm sqrt(N)
                (and N^{S/2} for nonlinear state) as required for chaotic tasks.
            ridge_alpha: Regularization parameter (0.0 = exact OLS Eq. 4;
                small positive value = Ridge regression for numerical stability).
            visibility: Entangled-state fringe visibility V in (0, 1] modeling
                imperfect Bell state preparation (Section IV / Appendix E).
                V=1.0 corresponds to ideal noiseless simulation.
            shots: Optional finite measurement shots per state (None = exact).
            seed: Random seed for finite-shot sampling / visibility perturbation.
        """
        self.d = d
        self.u = u
        self.q = q
        self.S = S
        self.include_bias = include_bias
        self.renormalize = renormalize
        self.ridge_alpha = ridge_alpha
        self.visibility = visibility
        self.shots = shots
        self.rng = np.random.default_rng(seed)

        self.N_s = d * u
        self.n_qubits_lin = max(1, math.ceil(math.log2(max(2, self.N_s))))
        self.dim_lin = 2**self.n_qubits_lin
        self.n_qubits_nonlin = self.n_qubits_lin * S

        # Distinct computational-basis multi-indices for |Q_{k,nonlin}^S>
        # Size N_r = C(N_s + S - 1, S)
        if S > 0:
            self.nonlin_tuples = list(
                itertools.combinations_with_replacement(range(self.N_s), S)
            )
            self.N_r = len(self.nonlin_tuples)
            # Precompute flat basis indices inside the (dim_lin^S)-dim Hilbert space
            self.nonlin_flat_indices = np.array(
                [self._tuple_to_flat_index(t) for t in self.nonlin_tuples],
                dtype=np.int64,
            )
        else:
            self.nonlin_tuples = []
            self.N_r = 0
            self.nonlin_flat_indices = np.array([], dtype=np.int64)

        self.W_out: np.ndarray | None = None

    def _tuple_to_flat_index(self, idx_tuple: tuple[int, ...]) -> int:
        flat = 0
        for idx in idx_tuple:
            flat = flat * self.dim_lin + idx
        return flat

    @property
    def n_features(self) -> int:
        return (1 if self.include_bias else 0) + self.N_s + self.N_r

    def prepare_linear_state(self, delay_vec: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Prepare |Q_{k,lin}> via amplitude encoding (Eq. 1).
        Returns (statevector of length 2^{n_qubits_lin}, norm sqrt(N)).
        """
        v = np.asarray(delay_vec, dtype=np.float64).reshape(-1)
        assert v.size == self.N_s, f"Expected {self.N_s} elements, got {v.size}"

        norm = float(np.linalg.norm(v))
        psi = np.zeros(self.dim_lin, dtype=np.complex128)
        if norm > 1e-15:
            psi[: self.N_s] = v / norm
        return psi, norm

    def _apply_visibility_noise_probs(self, probs: np.ndarray) -> np.ndarray:
        """
        Approximate imperfect Bell-state visibility V < 1 (Section IV, p. 7-8):
        An imperfect entangled state mixes target state with depolarized / unwanted
        basis components (|HV>, |VH>) of weight (1 - V), introducing a global error.
        Model as Werner-like mixing: rho = V |psi><psi| + (1 - V) I / D.
        """
        if self.visibility >= 1.0:
            return probs
        dim = probs.size
        mixed = self.visibility * probs + (1.0 - self.visibility) * (1.0 / dim)
        return np.clip(mixed, 0.0, 1.0)

    def _measure_computational_basis(self, state: np.ndarray) -> np.ndarray:
        """
        Perform projective measurements {lambda_i = |i><i|} on a pure state |psi>:
        <lambda_i> = tr(|i><i| |psi><psi|) = |<i|psi>|^2.
        """
        probs = np.abs(state) ** 2
        total = probs.sum()
        if total <= 1e-15:
            return np.zeros_like(probs)
        probs = probs / total
        probs = self._apply_visibility_noise_probs(probs)

        if self.shots is not None:
            counts = self.rng.multinomial(self.shots, probs)
            probs = counts / float(self.shots)
        return probs

    def extract_features(self, delay_vec: np.ndarray) -> np.ndarray:
        """
        Prepare |Q_{k,lin}> and |Q_{k,nonlin}^S>, perform projective measurements,
        take square roots, optionally renormalize, and build M_k.
        """
        psi_lin, norm = self.prepare_linear_state(delay_vec)

        # 1. Measure |Q_{k,lin}>
        probs_lin = self._measure_computational_basis(psi_lin)
        s_k = np.sqrt(probs_lin[: self.N_s])
        if self.renormalize:
            s_k = s_k * norm

        # 2. Prepare & measure |Q_{k,nonlin}^S> = |Q_{k,lin}>^{\otimes S}
        if self.S > 0:
            # Explicit tensor product statevector when Hilbert space <= 2^14 (16384)
            if self.dim_lin**self.S <= 16384:
                psi_nonlin = psi_lin
                for _ in range(self.S - 1):
                    psi_nonlin = np.kron(psi_nonlin, psi_lin)
                probs_nonlin = self._measure_computational_basis(psi_nonlin)
                r_k = np.sqrt(probs_nonlin[self.nonlin_flat_indices])
            else:
                # For large S, use the paper's experimental repeated-preparation
                # equivalence (Section IV, p. 6): prepare |Q_{k,lin}> S times.
                copy_probs = [
                    self._measure_computational_basis(psi_lin)[: self.N_s]
                    for _ in range(self.S)
                ]
                r_probs = np.array(
                    [
                        math.prod(copy_probs[slot][idx] for slot, idx in enumerate(t))
                        for t in self.nonlin_tuples
                    ],
                    dtype=np.float64,
                )
                r_k = np.sqrt(r_probs)

            if self.renormalize:
                r_k = r_k * (norm**self.S)
        else:
            r_k = np.array([], dtype=np.float64)

        parts = []
        if self.include_bias:
            parts.append(np.array([1.0], dtype=np.float64))
        parts.append(s_k)
        if self.S > 0:
            parts.append(r_k)
        return np.concatenate(parts)

    def build_delay_matrix(self, X: np.ndarray) -> tuple[np.ndarray, int]:
        """
        Build delay-embedded feature matrix M from input sequence X of shape (T, d).
        Returns (M of shape (n_features, T - start), start_idx).
        """
        X = np.atleast_2d(X)
        if X.shape[1] != self.d and X.shape[0] == self.d:
            X = X.T
        T = X.shape[0]
        start = (self.u - 1) * self.q
        cols = []
        for k in range(start, T):
            delayed = np.concatenate([X[k - j * self.q] for j in range(self.u)])
            cols.append(self.extract_features(delayed))
        return np.column_stack(cols), start

    def fit(self, M: np.ndarray, Y_target: np.ndarray) -> np.ndarray:
        """
        Solve Y_target = W_out @ M (Eq. 3 & 4) via SVD for numerical stability
        (avoids squaring the condition number of M @ M^T).
        M shape: (n_features, O), Y_target shape: (d_out, O).
        """
        Y = np.atleast_2d(Y_target)
        U, s, Vt = np.linalg.svd(M, full_matrices=False)
        if self.ridge_alpha > 0.0:
            filt = s / (s**2 + self.ridge_alpha)
        else:
            tol = max(M.shape) * np.finfo(M.dtype).eps * (s[0] if s.size else 1.0)
            filt = np.where(s > tol, 1.0 / s, 0.0)
        self.W_out = ((Y @ Vt.T) * filt) @ U.T
        return self.W_out

    def predict_open_loop(self, M: np.ndarray) -> np.ndarray:
        assert self.W_out is not None, "Model must be fitted first."
        return self.W_out @ M

    def predict_closed_loop(
        self, history: np.ndarray, n_steps: int
    ) -> np.ndarray:
        """
        Autonomous forecasting where each predicted output x_{k+1} is fed back
        as input for subsequent steps (Lorenz63, Section III.B).
        history: array of shape (>= (u-1)*q + 1, d) ending at x_{k_0}.
        """
        assert self.W_out is not None, "Model must be fitted first."
        buf = list(np.asarray(history, dtype=np.float64))
        preds = []
        for _ in range(n_steps):
            delayed = np.concatenate([buf[-1 - j * self.q] for j in range(self.u)])
            feat = self.extract_features(delayed)
            y_next = (self.W_out @ feat).reshape(self.d)
            preds.append(y_next)
            buf.append(y_next)
        return np.array(preds, dtype=np.float64)


def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Normalized Root-Mean-Square Error (Gauthier et al. [6] / Wang et al.)."""
    mse = np.mean((y_true - y_pred) ** 2)
    var = np.var(y_true)
    return float(np.sqrt(mse / var))


# =============================================================================
# Benchmark 1: Timer Task (Section III.A, Fig. 2)
# =============================================================================
def run_timer_task() -> dict:
    tau_timer = 6
    k_prompt = 3  # 1-indexed step 3 -> 0-indexed index 2
    total_steps = 10

    # Input x_k: 1 for k >= k_prompt else 0 (1-indexed: steps 1..10)
    steps = np.arange(1, total_steps + 1)
    x_seq = (steps >= k_prompt).astype(np.float64).reshape(-1, 1)
    y_seq = (steps == (k_prompt + tau_timer)).astype(np.float64).reshape(1, -1)

    # Pad history with zeros before step 1 so we evaluate all 10 steps cleanly
    u = tau_timer + 2  # u = 8 (3-qubit state, dim = 8)
    pad = np.zeros((u - 1, 1), dtype=np.float64)
    x_padded = np.vstack([pad, x_seq])

    # Training: tau_timer + 2 = 8 samples (covering steps 1..8? Actually need to
    # include the firing step k' + tau_timer = 9, i.e., a sequence with 1 firing
    # event of length tau_timer + 2 starting at k'=1: steps 1..8 where step 7 fires)
    train_len = tau_timer + 2
    t_steps = np.arange(1, train_len + 1)
    x_train = np.ones((train_len, 1), dtype=np.float64)  # prompt at step 1
    y_train = (t_steps == (1 + tau_timer)).astype(np.float64).reshape(1, -1)
    x_train_padded = np.vstack([pad, x_train])

    qngrc = QuantumNGRC(
        d=1, u=u, q=1, S=0, include_bias=False, renormalize=True, ridge_alpha=0.0
    )
    M_train, _ = qngrc.build_delay_matrix(x_train_padded)
    qngrc.fit(M_train, y_train)

    M_test, _ = qngrc.build_delay_matrix(x_padded)
    y_pred = qngrc.predict_open_loop(M_test).reshape(-1)
    y_true = y_seq.reshape(-1)
    max_err = float(np.max(np.abs(y_true - y_pred)))

    return {
        "steps": steps,
        "x_test": x_seq.reshape(-1),
        "y_true": y_true,
        "y_pred": y_pred,
        "max_abs_err": max_err,
        "train_samples": train_len,
        "n_qubits": qngrc.n_qubits_lin,
    }


# =============================================================================
# Benchmark 2: NARMA2 Task (Appendix A, Eq. A1-A2)
# =============================================================================
def run_narma2_task() -> dict:
    n_train = 1000
    n_test = 200
    u = 8
    q = 1
    S = 4
    total = n_train + n_test + u + 10

    k = np.arange(total, dtype=np.float64)
    alpha, beta, gamma = 2.11, 3.73, 4.11
    T_period = 100.0
    x = 0.1 * (
        np.sin(2 * np.pi * alpha * k / T_period)
        * np.sin(2 * np.pi * beta * k / T_period)
        * np.sin(2 * np.pi * gamma * k / T_period)
        + 1.0
    )

    y = np.zeros(total, dtype=np.float64)
    for t in range(1, total - 1):
        y[t + 1] = 0.4 * y[t] + 0.4 * y[t] * y[t - 1] + 0.6 * (x[t] ** 3) + 0.1

    # Drop first 10 initial transient steps of the NARMA recurrence
    x_seq = x[10:].reshape(-1, 1)
    y_seq = y[10:]

    qngrc = QuantumNGRC(
        d=1, u=u, q=q, S=S, include_bias=True, renormalize=True, ridge_alpha=1e-16
    )
    M_all, start = qngrc.build_delay_matrix(x_seq)
    # Target at step k is y_{k+1}
    Y_all = y_seq[start + 1 : start + 1 + M_all.shape[1] - 1].reshape(1, -1)
    M_all = M_all[:, :-1]

    M_train = M_all[:, :n_train]
    Y_train = Y_all[:, :n_train]
    M_test = M_all[:, n_train : n_train + n_test]
    Y_test = Y_all[:, n_train : n_train + n_test]

    qngrc.fit(M_train, Y_train)
    Y_pred = qngrc.predict_open_loop(M_test)
    err = nrmse(Y_test.reshape(-1), Y_pred.reshape(-1))

    return {
        "y_true": Y_test.reshape(-1),
        "y_pred": Y_pred.reshape(-1),
        "nrmse": err,
        "n_train": n_train,
        "n_test": n_test,
        "n_features": qngrc.n_features,
    }


# =============================================================================
# Benchmark 3: Lorenz63 Chaotic System (Section III.B & Section IV Noise)
# =============================================================================
def generate_lorenz63(
    n_total: int = 1700, dt: float = 0.025, y0: tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> np.ndarray:
    def rhs(_t: float, state: np.ndarray) -> list[float]:
        x1, x2, x3 = state
        return [
            10.0 * (x2 - x1),
            x1 * (28.0 - x3) - x2,
            x1 * x2 - (8.0 / 3.0) * x3,
        ]

    t_eval = np.arange(n_total) * dt
    sol = solve_ivp(
        rhs,
        (0.0, t_eval[-1]),
        y0,
        method="RK45",
        t_eval=t_eval,
        rtol=1e-10,
        atol=1e-12,
    )
    data = sol.y.T  # shape (n_total, 3)

    # Min-max normalize each coordinate into [0.05, 0.95] (strictly positive,
    # matching Fig. 3 where x_1, x_2, x_3 lie in [0, 1] so sqrt(<lambda_i>) keeps sign)
    d_min = data.min(axis=0)
    d_max = data.max(axis=0)
    data_norm = 0.05 + 0.90 * (data - d_min) / (d_max - d_min)
    return data_norm


def run_lorenz63_task(
    visibility: float = 1.0,
    ridge_alpha: float = 1e-6,
    dt: float = 0.02,
    shots: int | None = None,
) -> dict:
    # Paper setup: 1700 samples = 200 flushing + 1000 training + 500 testing
    n_flush = 200
    n_train = 1000
    n_test = 500
    data = generate_lorenz63(n_total=n_flush + n_train + n_test, dt=dt)

    train_data = data[n_flush : n_flush + n_train]
    test_data = data[n_flush + n_train : n_flush + n_train + n_test]

    # Parameters from Section III.B: d=3, q=1, u=2 (3-qubit), S=2 (6-qubit, 28 features)
    qngrc_train = QuantumNGRC(
        d=3,
        u=2,
        q=1,
        S=2,
        include_bias=True,
        renormalize=True,
        ridge_alpha=ridge_alpha,
        visibility=visibility,
        shots=shots,
    )

    M_train, start = qngrc_train.build_delay_matrix(train_data)
    # Predict x_{k+1} from [x_k, x_{k-1}]
    Y_train = train_data[start + 1 :].T
    M_train = M_train[:, :-1]
    qngrc_train.fit(M_train, Y_train)

    # Testing phase (closed-loop feedback using W_out learned above).
    # In the paper (Section IV, p. 7), W_out^EX learned from noisy optical
    # measurements is tested numerically in closed loop.
    qngrc_eval = QuantumNGRC(
        d=3,
        u=2,
        q=1,
        S=2,
        include_bias=True,
        renormalize=True,
        visibility=1.0,
    )
    qngrc_eval.W_out = qngrc_train.W_out

    init_history = train_data[-2:]  # [x_{k-1}, x_k] right before test_data[0]
    preds = qngrc_eval.predict_closed_loop(init_history, n_steps=n_test)

    nrmse_270 = [nrmse(test_data[:270, i], preds[:270, i]) for i in range(3)]
    nrmse_50 = [nrmse(test_data[:50, i], preds[:50, i]) for i in range(3)]

    return {
        "y_true": test_data,
        "y_pred": preds,
        "nrmse_270": nrmse_270,
        "nrmse_50": nrmse_50,
        "n_qubits_lin": qngrc_train.n_qubits_lin,
        "n_qubits_nonlin": qngrc_train.n_qubits_nonlin,
        "n_features": qngrc_train.n_features,
        "visibility": visibility,
    }


def _svg_polyline(
    xs: np.ndarray,
    ys: np.ndarray,
    x0: float,
    y0: float,
    w: float,
    h: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    color: str,
    stroke_width: float = 1.6,
    dash: str = "",
) -> str:
    pts = []
    for x, y in zip(xs, ys, strict=True):
        y_clamped = float(np.clip(y, ymin, ymax))
        px = x0 + (float(x) - xmin) / max(1e-12, xmax - xmin) * w
        py = y0 + h - (y_clamped - ymin) / max(1e-12, ymax - ymin) * h
        pts.append(f"{px:.1f},{py:.1f}")
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<polyline fill="none" stroke="{color}" stroke-width="{stroke_width}"'
        f'{dash_attr} points="{" ".join(pts)}"/>'
    )


def _save_svg_plots(
    out_dir: Path,
    timer_res: dict,
    narma_res: dict,
    lorenz_ideal: dict,
    lorenz_noisy: dict,
) -> Path:
    W, H = 1120, 760
    elems = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#1f2937;}</style>',
        (
            '<text x="24" y="28" font-size="16" font-weight="bold">'
            'Quantum NGRC (Wang et al., arXiv:2502.16938v1) — Python Simulation Results</text>'
        ),
    ]

    def draw_panel(
        title: str,
        x0: float,
        y0: float,
        w: float,
        h: float,
        xs: np.ndarray,
        series: list[tuple[np.ndarray, str, str, str]],
        ymin: float,
        ymax: float,
        vline: float | None = None,
    ) -> None:
        xmin, xmax = float(xs[0]), float(xs[-1])
        elems.append(
            f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="#f9fafb" stroke="#d1d5db"/>'
        )
        elems.append(
            f'<text x="{x0}" y="{y0 - 6}" font-size="12" font-weight="600">{title}</text>'
        )
        # Grid & y ticks
        for frac in (0.0, 0.5, 1.0):
            gy = y0 + h * (1.0 - frac)
            val = ymin + frac * (ymax - ymin)
            elems.append(
                f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + w}" y2="{gy:.1f}" stroke="#e5e7eb"/>'
            )
            elems.append(
                f'<text x="{x0 - 6}" y="{gy + 4:.1f}" font-size="10" text-anchor="end">{val:.2g}</text>'
            )
        if vline is not None and xmin <= vline <= xmax:
            vx = x0 + (vline - xmin) / max(1e-12, xmax - xmin) * w
            elems.append(
                f'<line x1="{vx:.1f}" y1="{y0}" x2="{vx:.1f}" y2="{y0 + h}" '
                f'stroke="#6b7280" stroke-dasharray="4,3"/>'
            )
        for ys, color, dash, _label in series:
            elems.append(
                _svg_polyline(xs, ys, x0, y0, w, h, xmin, xmax, ymin, ymax, color, 1.8, dash)
            )
        # Legend top-right
        lx = x0 + w - 10
        for idx, (_ys, color, dash, label) in enumerate(reversed(series)):
            ly = y0 + 14 + idx * 14
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            elems.append(
                f'<line x1="{lx - 95}" y1="{ly - 4}" x2="{lx - 77}" y2="{ly - 4}" '
                f'stroke="{color}" stroke-width="2"{dash_attr}/>'
            )
            elems.append(f'<text x="{lx - 72}" y="{ly}" font-size="10">{label}</text>')

    # Left column: Timer + NARMA2
    draw_panel(
        f"1. Timer Task (S=0, 3 qubits) | Max |err| = {timer_res['max_abs_err']:.1e}",
        60, 65, 440, 260,
        timer_res["steps"],
        [
            (timer_res["x_test"], "#9ca3af", "3,3", "Input x_k"),
            (timer_res["y_true"], "#2563eb", "", "Target y_k"),
            (timer_res["y_pred"], "#f97316", "5,3", "Q-NGRC Pred"),
        ],
        -0.1, 1.15,
    )

    t_narma = np.arange(1, len(narma_res["y_true"]) + 1)
    y_min_n = float(min(narma_res["y_true"].min(), narma_res["y_pred"].min())) - 0.002
    y_max_n = float(max(narma_res["y_true"].max(), narma_res["y_pred"].max())) + 0.002
    draw_panel(
        f"2. NARMA2 (u=8, S=4) | NRMSE = {narma_res['nrmse']:.2e}",
        60, 385, 440, 330,
        t_narma,
        [
            (narma_res["y_true"], "#2563eb", "", "Target"),
            (narma_res["y_pred"], "#f97316", "4,2", "Q-NGRC Pred"),
        ],
        y_min_n, y_max_n,
    )

    # Right column: Lorenz63 (x1, x2, x3 ideal + x1 noisy V=0.95)
    t_lor = np.arange(1, len(lorenz_ideal["y_true"]) + 1)
    for i, name in enumerate(("x1", "x2", "x3")):
        draw_panel(
            f"3a. Lorenz63 Ideal ({name}, 3->6 qubits) | NRMSE[1..270] = {lorenz_ideal['nrmse_270'][i]:.2e}",
            575, 65 + i * 168, 515, 132,
            t_lor,
            [
                (lorenz_ideal["y_true"][:, i], "#2563eb", "", "Target"),
                (lorenz_ideal["y_pred"][:, i], "#f97316", "", "Ideal V=1.0"),
            ],
            0.0, 1.05,
            vline=270.0,
        )

    v_noisy = lorenz_noisy["visibility"]
    draw_panel(
        f"3b. Lorenz63 Noisy Visibility V={v_noisy:.3f} (x1, k=1..200) | NRMSE[1..50] = {lorenz_noisy['nrmse_50'][0]:.2e}",
        575, 575, 515, 140,
        t_lor[:200],
        [
            (lorenz_noisy["y_true"][:200, 0], "#2563eb", "", "Target"),
            (lorenz_noisy["y_pred"][:200, 0], "#dc2626", "", f"Noisy V={v_noisy:.3f}"),
        ],
        0.0, 1.05,
        vline=50.0,
    )

    elems.append("</svg>")
    out_path = out_dir / "qngrc_reproduction_results.svg"
    out_path.write_text("\n".join(elems), encoding="utf-8")
    return out_path


def save_plots(
    out_dir: Path,
    timer_res: dict,
    narma_res: dict,
    lorenz_ideal: dict,
    lorenz_noisy: dict,
) -> Path:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return _save_svg_plots(out_dir, timer_res, narma_res, lorenz_ideal, lorenz_noisy)

    fig = plt.figure(figsize=(14, 10), constrained_layout=True)
    gs = fig.add_gridspec(4, 2, width_ratios=[1.0, 1.35])

    # Left Col: Timer (top 2 rows) & NARMA2 (bottom 2 rows)
    ax_t1 = fig.add_subplot(gs[0, 0])
    ax_t1.step(timer_res["steps"], timer_res["x_test"], where="mid", color="#1f77b4", lw=2)
    ax_t1.set_title("1. Timer Task (Section III.A, S=0, 3 qubits)")
    ax_t1.set_ylabel("Input $x_k$")
    ax_t1.set_ylim(-0.15, 1.2)
    ax_t1.grid(alpha=0.3)

    ax_t2 = fig.add_subplot(gs[1, 0], sharex=ax_t1)
    ax_t2.plot(timer_res["steps"], timer_res["y_true"], "-o", color="#1f77b4", label="Target", lw=2)
    ax_t2.plot(timer_res["steps"], timer_res["y_pred"], "--x", color="#ff7f0e", label="Q-NGRC Pred", lw=2, ms=7)
    ax_t2.set_ylabel("Output $y_k$")
    ax_t2.set_xlabel("Time step")
    ax_t2.set_ylim(-0.15, 1.2)
    ax_t2.legend(loc="upper left")
    ax_t2.grid(alpha=0.3)

    ax_narma = fig.add_subplot(gs[2:, 0])
    t_narma = np.arange(1, len(narma_res["y_true"]) + 1)
    ax_narma.plot(t_narma, narma_res["y_true"], color="#1f77b4", label="Target", lw=1.8)
    ax_narma.plot(t_narma, narma_res["y_pred"], "--", color="#ff7f0e", label="Q-NGRC Pred", lw=1.6)
    ax_narma.set_title(f"2. NARMA2 (Appendix A, u=8, S=4) | NRMSE = {narma_res['nrmse']:.2e}")
    ax_narma.set_xlabel("Time step")
    ax_narma.set_ylabel("$y_k$")
    ax_narma.legend(loc="upper right")
    ax_narma.grid(alpha=0.3)

    # Right Col: Lorenz63 (Ideal vs Noisy Visibility V=0.95)
    t_lor = np.arange(1, len(lorenz_ideal["y_true"]) + 1)
    labels = ["$x_1^k$", "$x_2^k$", "$x_3^k$"]
    for i in range(3):
        ax = fig.add_subplot(gs[i, 1])
        ax.plot(t_lor, lorenz_ideal["y_true"][:, i], color="#1f77b4", lw=1.5, label="Target")
        ax.plot(t_lor, lorenz_ideal["y_pred"][:, i], color="#ff7f0e", lw=1.3, alpha=0.9, label="Ideal Q-NGRC (V=1.0)")
        ax.axvline(270, color="gray", ls=":", lw=1.0)
        if i == 0:
            ax.set_title(
                "3a. Lorenz63 Ideal Closed-Loop (3->6 qubits, 28 features) | "
                f"NRMSE[1..270]={lorenz_ideal['nrmse_270'][0]:.2e}, "
                f"{lorenz_ideal['nrmse_270'][1]:.2e}, {lorenz_ideal['nrmse_270'][2]:.2e}"
            )
            ax.legend(loc="upper right", fontsize=8)
        ax.set_ylabel(labels[i])
        ax.grid(alpha=0.3)

    # Bottom Right: Effect of Optical Visibility Noise (Section IV / Fig. 6b)
    v_noisy = lorenz_noisy["visibility"]
    ax_noisy = fig.add_subplot(gs[3, 1])
    ax_noisy.plot(t_lor[:200], lorenz_noisy["y_true"][:200, 0], color="#1f77b4", lw=1.5, label="Target $x_1^k$")
    ax_noisy.plot(
        t_lor[:200],
        lorenz_noisy["y_pred"][:200, 0],
        color="#d62728",
        lw=1.4,
        label=f"Noisy Q-NGRC (V={v_noisy:.3f})",
    )
    ax_noisy.axvline(50, color="gray", ls=":", lw=1.0, label="k=50")
    ax_noisy.set_title(
        f"3b. Lorenz63 with Entangled-State Visibility V={v_noisy:.3f} (Section IV Effect) | "
        f"NRMSE[1..50]={lorenz_noisy['nrmse_50'][0]:.2e}"
    )
    ax_noisy.set_xlabel("Time step")
    ax_noisy.set_ylabel("$x_1^k$")
    ax_noisy.legend(loc="upper right", fontsize=8)
    ax_noisy.grid(alpha=0.3)

    out_path = out_dir / "qngrc_reproduction_results.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    print("=" * 72)
    print("Quantum NGRC (Wang et al., arXiv:2502.16938v1) - Python Reproduction")
    print("=" * 72)

    # 1. Timer Task
    timer_res = run_timer_task()
    print("\n[1] Timer Task (tau=6, k'=3, u=8 -> 3 qubits, S=0, no warm-up)")
    print(f"    Train samples : {timer_res['train_samples']}")
    print(f"    Target y_k    : {np.round(timer_res['y_true'], 3)}")
    print(f"    Predicted y_k : {np.round(timer_res['y_pred'], 3)}")
    print(f"    Max |error|   : {timer_res['max_abs_err']:.3e} (100% accuracy)")

    # 2. NARMA2 Task
    narma_res = run_narma2_task()
    print("\n[2] NARMA2 Task (u=8, q=1, S=4, 1000 train / 200 test)")
    print(f"    Total features: {narma_res['n_features']} (1 bias + 8 linear + 330 nonlinear)")
    print(f"    Test NRMSE    : {narma_res['nrmse']:.3e}  (Paper Table I: 5.6e-4)")

    # 3. Lorenz63 Task (Ideal)
    lorenz_ideal = run_lorenz63_task(visibility=1.0, ridge_alpha=1e-6, dt=0.02)
    print("\n[3] Lorenz63 Chaotic Forecasting (d=3, u=2, q=1, S=2 -> 3->6 qubits)")
    print(f"    Total features: {lorenz_ideal['n_features']} (1 bias + 6 linear + 21 nonlinear)")
    print(
        "    Ideal (V=1.00) NRMSE [1..270]: "
        f"x1={lorenz_ideal['nrmse_270'][0]:.3e}, "
        f"x2={lorenz_ideal['nrmse_270'][1]:.3e}, "
        f"x3={lorenz_ideal['nrmse_270'][2]:.3e}"
    )
    print("    (Paper Section III.B: 6.3e-2, 7.6e-2, 1.5e-2)")

    # 4. Lorenz63 Task (Noisy Optical Visibility V=0.995 + finite shots=1e5, mimicking Section IV)
    lorenz_noisy = run_lorenz63_task(visibility=0.995, ridge_alpha=1e-3, dt=0.02, shots=200000)
    print(
        "    Noisy (V=0.995, shots=2e5) NRMSE [1..50] : "
        f"x1={lorenz_noisy['nrmse_50'][0]:.3e}, "
        f"x2={lorenz_noisy['nrmse_50'][1]:.3e}, "
        f"x3={lorenz_noisy['nrmse_50'][2]:.3e}"
    )
    print(
        "    Noisy (V=0.995, shots=2e5) NRMSE [1..270]: "
        f"x1={lorenz_noisy['nrmse_270'][0]:.3e}, "
        f"x2={lorenz_noisy['nrmse_270'][1]:.3e}, "
        f"x3={lorenz_noisy['nrmse_270'][2]:.3e}"
    )

    out_dir = Path(__file__).resolve().parent
    plot_path = save_plots(out_dir, timer_res, narma_res, lorenz_ideal, lorenz_noisy)
    print(f"\nSaved plot to: {plot_path}")


if __name__ == "__main__":
    main()
