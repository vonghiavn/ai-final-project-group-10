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


def experiment_parameters(out_dir: str, quick: bool) -> None:
    """Thực nghiệm phụ: ảnh hưởng của tham số AP và fl lên CSA (dùng cho phần phân tích)."""
    inst = random_instance(10, 10, 1, 20, seed=1)
    runs = 2 if quick else 5
    lines = ["Ảnh hưởng tham số CSA trên " + inst.name, f"{'fl':>5}{'AP':>6}{'best':>7}{'mean':>8}"]
    for fl in (0.5, 1.0, 1.5, 2.0, 2.5):
        for ap in (0.01, 0.05, 0.1, 0.2, 0.4):
            ms = [solve_csa(inst, CSAParams(fl=fl, ap=ap, seed=s, max_iter=150 if quick else 300)).makespan
                  for s in range(runs)]
            lines.append(f"{fl:>5}{ap:>6}{min(ms):>7}{sum(ms) / len(ms):>8.1f}")
            print(lines[-1], flush=True)
    with open(os.path.join(out_dir, "csa_parameters.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--params", action="store_true", help="chạy thêm thực nghiệm tham số CSA")
    ap.add_argument("--no-main", action="store_true",
                    help="bỏ qua so sánh chính (chỉ chạy các thực nghiệm phụ --seeds/--params/--heuristics)")
    # Mặc định ghi vào results/ CẠNH file này (chạy từ thư mục nào cũng đúng chỗ)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(args.out, exist_ok=True)

    if args.no_main:
        if args.params:
            experiment_parameters(args.out, args.quick)
        print(f"\nĐã lưu kết quả vào thư mục: {os.path.abspath(args.out)}")
        return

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

    if args.params:
        experiment_parameters(args.out, args.quick)
    print(f"\nĐã lưu kết quả vào thư mục: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
