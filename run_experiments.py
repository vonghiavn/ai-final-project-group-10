"""
Chạy thực nghiệm so sánh A* và CSA từ dòng lệnh (không cần giao diện).
Kết quả lưu vào thư mục results/: bảng CSV + các hình PNG để đưa vào báo cáo.

    python run_experiments.py            # bộ thực nghiệm đầy đủ
    python run_experiments.py --quick    # chạy nhanh (ít bộ dữ liệu, ít lần chạy)
    python run_experiments.py --no-main --seeds   # chỉ chạy thực nghiệm độ vững (nhiều seed)
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scheduling.compare import AStarConfig, format_table, run_comparison, save_csv  # noqa: E402
from scheduling.csa import CSAParams, solve_csa  # noqa: E402
from scheduling.instances import benchmark_set, random_instance  # noqa: E402
from scheduling.visualize import plot_compare_bars, plot_convergence, plot_gantt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    # Mặc định ghi vào results/ CẠNH file này (chạy từ thư mục nào cũng đúng chỗ)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(args.out, exist_ok=True)


    a_cfg = AStarConfig(weight=1.0, max_nodes=300_000, time_limit=30.0)
    c_params = CSAParams(n_crows=30, max_iter=150 if args.quick else 300, seed=0)
    runs = 3 if args.quick else 10

    rows = run_comparison(benchmark_set(args.quick), a_cfg, c_params, runs, progress=print)
    print()
    print(format_table(rows))
    save_csv(rows, os.path.join(args.out, "compare.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    plot_compare_bars(ax1, ax2, rows)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "compare_bars.png"), dpi=150)
    plt.close(fig)

    for i, r in enumerate(rows):
        a, c = r["_astar"], r["_csa_best"]
        inst_name = r["instance_short"].replace("/", "_").replace(" ", "_")
        fig, axes = plt.subplots(3, 1, figsize=(11, 11))
        plot_gantt(axes[0], r["_instance"], a.schedule, f"A* - Cmax = {a.makespan}"
                   + (" (tối ưu)" if a.optimal else " (chưa chứng minh tối ưu)"))
        plot_gantt(axes[1], r["_instance"], c.schedule, f"CSA - Cmax = {c.makespan}")
        plot_convergence(axes[2], [x.history_best for x in r["_csa"]], None, a.makespan,
                         "A*" + (" tối ưu" if a.optimal else ""),
                         f"Hội tụ CSA ({r['csa_runs']} lần chạy) - {r['instance']}")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"{i + 1:02d}_{inst_name}.png"), dpi=120)
        plt.close(fig)

    print(f"\nĐã lưu kết quả vào thư mục: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
