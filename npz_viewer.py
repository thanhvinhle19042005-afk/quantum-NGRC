"""
NPZ Viewer (GUI + CLI) dành cho các bộ dữ liệu mmWave-ARoF và tập tin NumPy `.npz`.

Chức năng chính:
    - Chế độ CLI (`--cli`): In nhanh danh sách khóa (keys), kích thước (shape),
      kiểu dữ liệu (dtype), thống kê I/Q và xem trước các phần tử đầu.
    - Chế độ GUI (mặc định): Tự động quét các tập tin `.npz` trong `datasets/`,
      hiển thị bảng dữ liệu I/Q, vẽ chòm sao (Constellation), dạng sóng (Waveform),
      biểu đồ tần suất (Histogram) và hỗ trợ xuất ra CSV.

Usage:
    # Mở giao diện đồ họa (tự động quét các file .npz trong workspace)
    python npz_viewer.py

    # Mở trực tiếp một file cụ thể
    python npz_viewer.py datasets/10km_64QAM_28_7.npz

    # Xem nhanh trên terminal (CLI)
    python npz_viewer.py --cli datasets/10km_64QAM_28_7.npz
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


def summarize_array(arr: np.ndarray) -> str:
    lines = [
        f"Shape : {arr.shape}",
        f"Dtype : {arr.dtype}",
        f"Size  : {arr.size:,} elements ({arr.nbytes / 1024:.2f} KB)",
    ]
    if arr.size == 0:
        lines.append("Value : <empty>")
        return "\n".join(lines)

    if arr.ndim == 0:
        val = arr.item()
        text = str(val)
        if len(text) > 500:
            text = text[:500] + " ... (truncated)"
        lines.append(f"Value : {text}")
        return "\n".join(lines)

    if np.iscomplexobj(arr):
        re = arr.real
        im = arr.imag
        mag = np.abs(arr)
        lines.append(
            f"Real (I): min={re.min():.6g}, max={re.max():.6g}, mean={re.mean():.6g}, std={re.std():.6g}"
        )
        lines.append(
            f"Imag (Q): min={im.min():.6g}, max={im.max():.6g}, mean={im.mean():.6g}, std={im.std():.6g}"
        )
        lines.append(
            f"Mag |z| : min={mag.min():.6g}, max={mag.max():.6g}, mean={mag.mean():.6g}, rms={np.sqrt(np.mean(mag**2)):.6g}"
        )
    elif np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_):
        vals = arr.astype(np.float64, copy=False)
        lines.append(
            f"Stats : min={np.nanmin(vals):.6g}, max={np.nanmax(vals):.6g}, "
            f"mean={np.nanmean(vals):.6g}, std={np.nanstd(vals):.6g}"
        )
        if arr.dtype == np.uint8 and arr.max() <= 1:
            ones = int(np.sum(arr == 1))
            zeros = int(np.sum(arr == 0))
            lines.append(f"Bits  : 0 -> {zeros:,} ({zeros/arr.size*100:.2f}%), 1 -> {ones:,} ({ones/arr.size*100:.2f}%)")
    else:
        lines.append(f"Sample: {arr.flat[0]!r}")

    return "\n".join(lines)


def inspect_cli(npz_path: Path, preview_n: int = 8) -> None:
    if not npz_path.exists():
        print(f"File not found: {npz_path}", file=sys.stderr)
        sys.exit(1)

    print("=" * 80)
    print(f"NPZ File: {npz_path.resolve()}  ({npz_path.stat().st_size / 1024:.1f} KB)")
    print("=" * 80)
    with np.load(npz_path, allow_pickle=True) as data:
        print(f"Keys ({len(data.files)}): {', '.join(data.files)}\n")
        for key in data.files:
            arr = data[key]
            print(f"[{key}]")
            for line in summarize_array(arr).splitlines():
                print(f"  {line}")
            if arr.ndim >= 1 and arr.size > 0:
                flat = arr.reshape(-1)
                sample = flat[: min(preview_n, flat.size)]
                print(f"  First {len(sample)}: {sample}")
            print()


def find_workspace_npz(root: Path) -> list[Path]:
    found: list[Path] = []
    for p in sorted(root.rglob("*.npz")):
        if ".venv" in p.parts or ".git" in p.parts:
            continue
        found.append(p)
    return found


def launch_gui(initial_file: Path | None = None) -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    from matplotlib.figure import Figure

    class NPZViewerApp(tk.Tk):
        def __init__(self, start_file: Path | None) -> None:
            super().__init__()
            self.title("NPZ Viewer — NumPy & mmWave I/Q Inspector")
            self.geometry("1180x740")
            self.minsize(900, 580)

            self.workspace_root = Path(__file__).resolve().parent
            self.npz_files = find_workspace_npz(self.workspace_root)
            self.current_path: Path | None = None
            self.arrays: dict[str, np.ndarray] = {}
            self.current_key: str | None = None

            self._build_ui()

            if start_file and start_file.exists():
                self.load_file(start_file)
            elif self.npz_files:
                self.load_file(self.npz_files[0])

        def _build_ui(self) -> None:
            # Top toolbar
            top = ttk.Frame(self, padding=(10, 8))
            top.pack(fill=tk.X)

            ttk.Button(top, text="Open .npz...", command=self._open_dialog).pack(side=tk.LEFT)

            ttk.Label(top, text="  Workspace .npz:").pack(side=tk.LEFT)
            rel_names = [str(p.relative_to(self.workspace_root)) for p in self.npz_files]
            self.file_var = tk.StringVar(value=rel_names[0] if rel_names else "")
            self.file_combo = ttk.Combobox(top, textvariable=self.file_var, values=rel_names, width=56, state="readonly")
            self.file_combo.pack(side=tk.LEFT, padx=(6, 10))
            self.file_combo.bind("<<ComboboxSelected>>", self._on_combo_select)

            ttk.Button(top, text="Export Key to CSV...", command=self._export_csv).pack(side=tk.RIGHT)

            self.status_var = tk.StringVar(value="Ready")
            ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W, padding=(8, 3)).pack(
                side=tk.BOTTOM, fill=tk.X
            )

            # Main split pane
            paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
            paned.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 8))

            # Left: keys list
            left = ttk.LabelFrame(paned, text="Arrays in NPZ", padding=6)
            paned.add(left, weight=1)

            self.key_tree = ttk.Treeview(left, columns=("shape", "dtype"), show="tree headings", selectmode="browse")
            self.key_tree.heading("#0", text="Key")
            self.key_tree.heading("shape", text="Shape")
            self.key_tree.heading("dtype", text="Dtype")
            self.key_tree.column("#0", width=130)
            self.key_tree.column("shape", width=95)
            self.key_tree.column("dtype", width=85)
            self.key_tree.pack(fill=tk.BOTH, expand=True)
            self.key_tree.bind("<<TreeviewSelect>>", self._on_key_select)

            # Right: notebook (Data & Stats | Plot)
            right = ttk.Frame(paned)
            paned.add(right, weight=3)

            # Summary box
            summary_frame = ttk.LabelFrame(right, text="Array Summary", padding=6)
            summary_frame.pack(fill=tk.X, pady=(0, 6))
            self.summary_text = tk.Text(summary_frame, height=6, font=("Consolas", 10), bg="#f8fafc", relief=tk.FLAT)
            self.summary_text.pack(fill=tk.X)
            self.summary_text.configure(state=tk.DISABLED)

            # Tabs
            self.nb = ttk.Notebook(right)
            self.nb.pack(fill=tk.BOTH, expand=True)

            # Tab 1: Data Table
            tab_table = ttk.Frame(self.nb, padding=6)
            self.nb.add(tab_table, text="Data Table")

            ctrl = ttk.Frame(tab_table)
            ctrl.pack(fill=tk.X, pady=(0, 6))
            ttk.Label(ctrl, text="Start index:").pack(side=tk.LEFT)
            self.start_var = tk.StringVar(value="0")
            ttk.Entry(ctrl, textvariable=self.start_var, width=10).pack(side=tk.LEFT, padx=(4, 10))
            ttk.Label(ctrl, text="Rows to show:").pack(side=tk.LEFT)
            self.count_var = tk.StringVar(value="200")
            ttk.Entry(ctrl, textvariable=self.count_var, width=8).pack(side=tk.LEFT, padx=(4, 10))
            ttk.Button(ctrl, text="Refresh Slice", command=self._refresh_table).pack(side=tk.LEFT)

            table_wrap = ttk.Frame(tab_table)
            table_wrap.pack(fill=tk.BOTH, expand=True)

            self.data_tree = ttk.Treeview(table_wrap, show="headings")
            ysb = ttk.Scrollbar(table_wrap, orient=tk.VERTICAL, command=self.data_tree.yview)
            xsb = ttk.Scrollbar(table_wrap, orient=tk.HORIZONTAL, command=self.data_tree.xview)
            self.data_tree.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
            self.data_tree.grid(row=0, column=0, sticky="nsew")
            ysb.grid(row=0, column=1, sticky="ns")
            xsb.grid(row=1, column=0, sticky="ew")
            table_wrap.rowconfigure(0, weight=1)
            table_wrap.columnconfigure(0, weight=1)

            # Tab 2: Plot / Constellation
            tab_plot = ttk.Frame(self.nb, padding=6)
            self.nb.add(tab_plot, text="Plot / Constellation")

            pctrl = ttk.Frame(tab_plot)
            pctrl.pack(fill=tk.X, pady=(0, 4))
            ttk.Label(pctrl, text="Plot Mode:").pack(side=tk.LEFT)
            self.plot_mode = tk.StringVar(value="Auto")
            mode_box = ttk.Combobox(
                pctrl,
                textvariable=self.plot_mode,
                values=["Auto", "Constellation (I/Q)", "Waveform (First 500)", "Histogram"],
                width=22,
                state="readonly",
            )
            mode_box.pack(side=tk.LEFT, padx=6)
            mode_box.bind("<<ComboboxSelected>>", lambda _e: self._refresh_plot())

            ttk.Label(pctrl, text="Max points:").pack(side=tk.LEFT, padx=(10, 0))
            self.max_pts_var = tk.StringVar(value="5000")
            ttk.Entry(pctrl, textvariable=self.max_pts_var, width=8).pack(side=tk.LEFT, padx=6)
            ttk.Button(pctrl, text="Redraw", command=self._refresh_plot).pack(side=tk.LEFT)

            self.fig = Figure(figsize=(7, 4.5), dpi=100)
            self.ax = self.fig.add_subplot(111)
            self.canvas = FigureCanvasTkAgg(self.fig, master=tab_plot)
            self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            toolbar = NavigationToolbar2Tk(self.canvas, tab_plot)
            toolbar.update()

        def _open_dialog(self) -> None:
            path_str = filedialog.askopenfilename(
                title="Select a NumPy .npz file",
                initialdir=str(self.workspace_root),
                filetypes=[("NumPy NPZ files", "*.npz"), ("All files", "*.*")],
            )
            if path_str:
                self.load_file(Path(path_str))

        def _on_combo_select(self, _event: object) -> None:
            rel = self.file_var.get()
            if rel:
                self.load_file(self.workspace_root / rel)

        def load_file(self, path: Path) -> None:
            try:
                with np.load(path, allow_pickle=True) as data:
                    self.arrays = {k: data[k] for k in data.files}
            except Exception as exc:
                messagebox.showerror("Load Error", f"Could not load {path}:\n{exc}")
                return

            self.current_path = path
            try:
                self.file_var.set(str(path.relative_to(self.workspace_root)))
            except ValueError:
                self.file_var.set(str(path))

            self.key_tree.delete(*self.key_tree.get_children())
            for k, arr in self.arrays.items():
                self.key_tree.insert("", tk.END, iid=k, text=k, values=(str(arr.shape), str(arr.dtype)))

            self.status_var.set(
                f"Loaded: {path}  |  {len(self.arrays)} arrays  |  {path.stat().st_size / 1024:.1f} KB"
            )
            if self.arrays:
                first_key = next(iter(self.arrays))
                self.key_tree.selection_set(first_key)
                self._select_key(first_key)

        def _on_key_select(self, _event: object) -> None:
            sel = self.key_tree.selection()
            if sel:
                self._select_key(sel[0])

        def _select_key(self, key: str) -> None:
            self.current_key = key
            arr = self.arrays[key]
            self.summary_text.configure(state=tk.NORMAL)
            self.summary_text.delete("1.0", tk.END)
            self.summary_text.insert("1.0", f"Key   : {key}\n" + summarize_array(arr))
            self.summary_text.configure(state=tk.DISABLED)

            self.start_var.set("0")
            self._refresh_table()
            self._refresh_plot()

        def _refresh_table(self) -> None:
            if self.current_key is None:
                return
            arr = self.arrays[self.current_key]
            self.data_tree.delete(*self.data_tree.get_children())

            try:
                start = max(0, int(self.start_var.get()))
                count = max(1, min(2000, int(self.count_var.get())))
            except ValueError:
                start, count = 0, 200

            if arr.ndim == 0:
                cols = ("Value",)
                self.data_tree["columns"] = cols
                self.data_tree.heading("Value", text="Scalar Value")
                self.data_tree.column("Value", width=600)
                self.data_tree.insert("", tk.END, values=(str(arr.item()),))
                return

            if np.iscomplexobj(arr) and (arr.ndim == 1 or (arr.ndim == 2 and arr.shape[1] == 1)):
                flat = arr.reshape(-1)
                end = min(flat.size, start + count)
                cols = ("Index", "Real (I)", "Imag (Q)", "Mag |z|", "Phase (deg)")
                self.data_tree["columns"] = cols
                for c, w in zip(cols, (80, 150, 150, 130, 120)):
                    self.data_tree.heading(c, text=c)
                    self.data_tree.column(c, width=w, anchor=tk.E)
                for idx in range(start, end):
                    z = flat[idx]
                    self.data_tree.insert(
                        "",
                        tk.END,
                        values=(
                            idx,
                            f"{z.real:+.6f}",
                            f"{z.imag:+.6f}",
                            f"{abs(z):.6f}",
                            f"{np.degrees(np.angle(z)):+.2f}",
                        ),
                    )
                return

            if arr.ndim == 1:
                end = min(arr.size, start + count)
                cols = ("Index", "Value")
                self.data_tree["columns"] = cols
                self.data_tree.heading("Index", text="Index")
                self.data_tree.heading("Value", text="Value")
                self.data_tree.column("Index", width=90, anchor=tk.E)
                self.data_tree.column("Value", width=260, anchor=tk.E)
                for idx in range(start, end):
                    self.data_tree.insert("", tk.END, values=(idx, str(arr[idx])))
                return

            # General 2D+ array (view first 2 dimensions, max 12 columns)
            mat = arr.reshape(arr.shape[0], -1)
            n_cols = min(mat.shape[1], 12)
            end = min(mat.shape[0], start + count)
            cols = ("Row",) + tuple(f"Col {j}" for j in range(n_cols))
            self.data_tree["columns"] = cols
            self.data_tree.heading("Row", text="Row")
            self.data_tree.column("Row", width=70, anchor=tk.E)
            for j in range(n_cols):
                c = f"Col {j}"
                self.data_tree.heading(c, text=c)
                self.data_tree.column(c, width=120, anchor=tk.E)
            for r in range(start, end):
                vals = [r] + [f"{mat[r, j]}" for j in range(n_cols)]
                self.data_tree.insert("", tk.END, values=vals)

        def _refresh_plot(self) -> None:
            if self.current_key is None:
                return
            arr = self.arrays[self.current_key]
            self.ax.clear()

            try:
                max_pts = max(100, int(self.max_pts_var.get()))
            except ValueError:
                max_pts = 5000

            mode = self.plot_mode.get()

            if arr.ndim == 0 or not (np.iscomplexobj(arr) or np.issubdtype(arr.dtype, np.number)):
                self.ax.text(0.5, 0.5, "Scalar / non-numeric array\n(See Summary & Table tab)", ha="center", va="center")
                self.ax.set_axis_off()
                self.canvas.draw()
                return

            self.ax.set_axis_on()
            flat = arr.reshape(-1)

            if mode == "Constellation (I/Q)" or (mode == "Auto" and np.iscomplexobj(arr)):
                if not np.iscomplexobj(arr):
                    self.ax.text(0.5, 0.5, "Array is real-valued (not complex I/Q)", ha="center", va="center")
                else:
                    step = max(1, flat.size // max_pts)
                    pts = flat[::step]
                    self.ax.scatter(pts.real, pts.imag, s=6, alpha=0.45, color="#2563eb", edgecolors="none")
                    self.ax.axhline(0, color="#cbd5e1", linewidth=0.8)
                    self.ax.axvline(0, color="#cbd5e1", linewidth=0.8)
                    self.ax.set_aspect("equal", adjustable="datalim")
                    self.ax.set_xlabel("In-Phase (I)")
                    self.ax.set_ylabel("Quadrature (Q)")
                    self.ax.set_title(f"{self.current_key} — I/Q Constellation ({len(pts):,} pts)")
                    self.ax.grid(True, linestyle=":", alpha=0.5)
            elif mode == "Auto" and arr.ndim == 2 and min(arr.shape) > 1:
                im = self.ax.imshow(arr.real if np.iscomplexobj(arr) else arr, aspect="auto", cmap="viridis")
                self.ax.set_title(f"{self.current_key} — 2D Heatmap {arr.shape}")
                self.ax.set_xlabel("Column")
                self.ax.set_ylabel("Row")
            elif mode == "Histogram":
                vals = np.abs(flat) if np.iscomplexobj(arr) else flat.astype(np.float64)
                self.ax.hist(vals, bins=60, color="#059669", alpha=0.8)
                self.ax.set_title(f"{self.current_key} — Histogram" + (" (|z|)" if np.iscomplexobj(arr) else ""))
                self.ax.set_xlabel("Value")
                self.ax.set_ylabel("Count")
                self.ax.grid(True, linestyle=":", alpha=0.5)
            else:
                n_show = min(500, flat.size)
                x = np.arange(n_show)
                if np.iscomplexobj(arr):
                    self.ax.plot(x, flat[:n_show].real, label="Real (I)", linewidth=1.0)
                    self.ax.plot(x, flat[:n_show].imag, label="Imag (Q)", linewidth=1.0, alpha=0.85)
                    self.ax.legend()
                else:
                    self.ax.plot(x, flat[:n_show], linewidth=1.0, color="#2563eb")
                self.ax.set_title(f"{self.current_key} — First {n_show} samples")
                self.ax.set_xlabel("Sample Index")
                self.ax.set_ylabel("Amplitude")
                self.ax.grid(True, linestyle=":", alpha=0.5)

            self.fig.tight_layout()
            self.canvas.draw()

        def _export_csv(self) -> None:
            if self.current_key is None or self.current_path is None:
                return
            arr = self.arrays[self.current_key]
            out_str = filedialog.asksaveasfilename(
                title="Export array to CSV",
                initialfile=f"{self.current_path.stem}_{self.current_key}.csv",
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv")],
            )
            if not out_str:
                return
            try:
                with open(out_str, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    if arr.ndim == 0:
                        writer.writerow([self.current_key])
                        writer.writerow([arr.item()])
                    elif np.iscomplexobj(arr):
                        flat = arr.reshape(-1)
                        writer.writerow(["index", "real_I", "imag_Q", "magnitude"])
                        for i, z in enumerate(flat):
                            writer.writerow([i, z.real, z.imag, abs(z)])
                    elif arr.ndim == 1:
                        writer.writerow(["index", self.current_key])
                        for i, v in enumerate(arr):
                            writer.writerow([i, v])
                    else:
                        mat = arr.reshape(arr.shape[0], -1)
                        writer.writerow([f"col_{j}" for j in range(mat.shape[1])])
                        for row in mat:
                            writer.writerow(row.tolist())
                self.status_var.set(f"Exported '{self.current_key}' to {out_str}")
            except Exception as exc:
                messagebox.showerror("Export Error", str(exc))

    app = NPZViewerApp(initial_file)
    app.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and visualize NumPy .npz files (GUI or CLI).")
    parser.add_argument("file", nargs="?", type=Path, help="Optional .npz file to open.")
    parser.add_argument("--cli", action="store_true", help="Print summary in terminal instead of opening GUI.")
    parser.add_argument("--preview", type=int, default=8, help="Number of elements to preview in --cli mode.")
    args = parser.parse_args()

    if args.cli:
        if args.file is None:
            print("Please pass a .npz file path with --cli.", file=sys.stderr)
            sys.exit(1)
        inspect_cli(args.file, preview_n=args.preview)
    else:
        launch_gui(args.file)


if __name__ == "__main__":
    main()
