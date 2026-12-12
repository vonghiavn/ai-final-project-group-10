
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
