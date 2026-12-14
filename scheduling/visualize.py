"""Vẽ biểu đồ bằng matplotlib: Gantt, đường hội tụ, biểu đồ so sánh."""

from __future__ import annotations

from typing import List, Optional, Sequence

from matplotlib.axes import Axes
from matplotlib.patches import Patch

from .problem import Instance, Schedule

_PALETTE = [
    "#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F", "#EDC948", "#B07AA1",
    "#FF9DA7", "#9C755F", "#BAB0AC", "#1F77B4", "#2CA02C", "#D62728", "#9467BD",
    "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF", "#AEC7E8",
]


def job_color(j: int) -> str:
    return _PALETTE[j % len(_PALETTE)]


def plot_gantt(ax: Axes, inst: Instance, sched: Optional[Schedule], title: str = "",
               placeholder: str = "Chưa có lời giải") -> None:
    ax.clear()
    if sched is None or not sched.ops:
        ax.text(0.5, 0.5, placeholder, ha="center", va="center", transform=ax.transAxes,
                fontsize=11, color="#555", linespacing=1.8)
        ax.set_axis_off()
        return
    ax.set_axis_on()
    for o in sched.ops:
        ax.barh(o.machine, o.end - o.start, left=o.start, height=0.6,
                color=job_color(o.job), edgecolor="black", linewidth=0.6)
        if o.end - o.start >= max(1, sched.makespan / 40):
            ax.text((o.start + o.end) / 2, o.machine, f"J{o.job}", ha="center", va="center",
                    fontsize=7, color="white", fontweight="bold")
    ax.axvline(sched.makespan, color="red", linestyle="--", linewidth=1)
    ax.text(sched.makespan, inst.n_machines - 0.4, f" Cmax={sched.makespan}", color="red",
            fontsize=8, va="bottom")
    ax.set_yticks(range(inst.n_machines))
    ax.set_yticklabels([f"M{m}" for m in range(inst.n_machines)])
    ax.invert_yaxis()
    ax.set_xlabel("Thời gian")
    ax.set_title(title or f"Biểu đồ Gantt - Cmax = {sched.makespan}", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    if inst.n_jobs <= 20:
        handles = [Patch(color=job_color(j), label=f"J{j}") for j in range(inst.n_jobs)]
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7,
                  frameon=False)


def plot_convergence(ax: Axes, histories_best: Sequence[Sequence[float]],
                     history_mean: Optional[Sequence[float]] = None,
                     ref_value: Optional[float] = None, ref_label: str = "A*",
                     title: str = "Đường hội tụ CSA") -> None:
    ax.clear()
    ax.set_axis_on()
    for i, h in enumerate(histories_best):
        ax.plot(range(len(h)), h, linewidth=1.4 if len(histories_best) == 1 else 0.9,
                alpha=1.0 if len(histories_best) == 1 else 0.7,
                label="Tốt nhất (best)" if len(histories_best) == 1 else f"Lần chạy {i + 1}")
    if history_mean is not None:
        ax.plot(range(len(history_mean)), history_mean, linestyle=":", color="gray",
                label="Trung bình bộ nhớ đàn")
    if ref_value is not None:
        ax.axhline(ref_value, color="red", linestyle="--", linewidth=1, label=f"{ref_label} = {ref_value:g}")
    ax.set_xlabel("Vòng lặp")
    ax.set_ylabel("Makespan")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)


def plot_compare_bars(ax_ms: Axes, ax_time: Axes, rows: List[dict]) -> None:
    """rows: kết quả từ compare.run_comparison."""
    import numpy as np

    ax_ms.clear()
    ax_time.clear()
    names = [r["instance_short"] for r in rows]
    x = np.arange(len(names))
    w = 0.27
    a_ms = [r["astar_makespan"] or 0 for r in rows]
    c_best = [r["csa_best"] for r in rows]
    c_mean = [r["csa_mean"] for r in rows]
    lb = [r["lower_bound"] for r in rows]
    ax_ms.bar(x - w, a_ms, w, label="A*", color="#4E79A7")
    ax_ms.bar(x, c_best, w, label="CSA (tốt nhất)", color="#F28E2B")
    ax_ms.bar(x + w, c_mean, w, label="CSA (trung bình)", color="#FFBE7D")
    ax_ms.scatter(x, lb, marker="_", s=600, color="red", zorder=3, label="Cận dưới")
    ax_ms.set_xticks(x)
    ax_ms.set_xticklabels(names, rotation=20, fontsize=7)
    ax_ms.set_ylabel("Makespan (nhỏ hơn = tốt hơn)")
    ax_ms.set_title("So sánh chất lượng lời giải", fontsize=10)
    ax_ms.set_xlim(-0.6, len(names) - 0.4)
    ax_ms.set_ylim(0, max(a_ms + c_mean + lb) * 1.28)  # chừa chỗ cho chú thích
    ax_ms.legend(fontsize=7, ncol=2, loc="upper left")
    ax_ms.grid(axis="y", alpha=0.3)

    a_t = [r["astar_time"] for r in rows]
    c_t = [r["csa_time_mean"] for r in rows]
    ax_time.bar(x - w / 2, a_t, w, label="A*", color="#4E79A7")
    ax_time.bar(x + w / 2, c_t, w, label="CSA (TB 1 lần chạy)", color="#F28E2B")
    ax_time.set_xticks(x)
    ax_time.set_xticklabels(names, rotation=20, fontsize=7)
    ax_time.set_xlim(-0.6, len(names) - 0.4)
    ax_time.set_ylabel("Thời gian (giây)")
    ax_time.set_title("So sánh thời gian chạy", fontsize=10)
    ax_time.legend(fontsize=7)
    ax_time.grid(axis="y", alpha=0.3)

def plot_heuristic_bars(ax: Axes, rows: List[tuple], title: str = "") -> None:
    """rows: (tên heuristic, số nút mở rộng, đã chứng minh tối ưu?, Cmax) - trục y dạng log."""
    ax.clear()
    ax.set_axis_on()
    ax.legend_ = None
    names = [r[0] for r in rows]
    nodes = [max(1, r[1]) for r in rows]
    colors = ["#59A14F" if r[2] else "#E15759" for r in rows]
    bars = ax.bar(range(len(rows)), nodes, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_yscale("log")
    for b, r in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.15,
                f"{r[1]:,} nút\nCmax={r[3]}" + ("" if r[2] else "\n(chưa TƯ)"),
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(1, max(nodes) * 30)
    ax.set_ylabel("Số nút mở rộng (thang log)")
    ax.set_title(title or "So sánh heuristic của A*", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(handles=[Patch(color="#59A14F", label="Đã chứng minh tối ưu"),
                       Patch(color="#E15759", label="Chưa (hết giới hạn)")], fontsize=8, loc="upper right")
