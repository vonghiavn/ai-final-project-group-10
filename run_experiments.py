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


def experiment_multi_seed(out_dir: str, quick: bool) -> None:
    """Thực nghiệm độ vững: mỗi kích thước chạy thêm NHIỀU bài ngẫu nhiên khác (seed 2, 3, 4),
    để không kết luận chỉ từ một bộ dữ liệu (bộ chính chỉ dùng seed = 1)."""
    import csv
    import statistics

    from scheduling.compare import compare_one

    sizes = [(8, 8), (10, 5)] if quick else [(8, 8), (10, 10), (15, 10), (15, 5), (20, 5)]
    seeds = (2,) if quick else (2, 3, 4)
    a_cfg = AStarConfig(weight=1.0, max_nodes=300_000, time_limit=30.0)
    c_params = CSAParams(n_crows=30, max_iter=150 if quick else 300, seed=0)
    runs = 2 if quick else 5
    lines = [f"Độ vững của kết luận: mỗi kích thước chạy thêm các bài ngẫu nhiên seed {', '.join(map(str, seeds))} "
             f"(thời gian xử lý 1..20; A*: 300.000 nút / 30 s; CSA: N=30, {c_params.max_iter} vòng, {runs} lần chạy)",
             "'TƯ?' = A* đã chứng minh tối ưu; 'CSA=LB' = số lần CSA đạt đúng cận dưới (tức chắc chắn tối ưu)", ""]
    head = (f"{'Bài':<8}{'seed':>5}{'LB':>6}{'A*':>6}{'TƯ?':>6}{'t A*(s)':>9}"
            f"{'CSA best':>9}{'CSA TB':>8}{'std':>6}{'t CSA(s)':>9}{'CSA=LB':>8}  Tốt hơn (A* vs CSA TB)")
    lines += [head, "-" * len(head)]
    table = []
    for n, m in sizes:
        for s in seeds:
            r = compare_one(random_instance(n, m, 1, 20, seed=s), a_cfg, c_params, runs)
            ms = [c.makespan for c in r["_csa"]]
            hit_lb = sum(x == r["lower_bound"] for x in ms)
            a, cm = r["astar_makespan"], r["csa_mean"]
            win = "A*" if a < cm - 1e-9 else ("CSA" if cm < a - 1e-9 else "hòa")
            table.append((f"{n}x{m}", s, r, hit_lb, win))
            lines.append(f"{n}x{m:<6}{s:>5}{r['lower_bound']:>6}{a:>6}{('có' if r['astar_optimal'] else 'chưa'):>6}"
                         f"{r['astar_time']:>9.2f}{r['csa_best']:>9}{cm:>8.1f}{r['csa_std']:>6.1f}"
                         f"{r['csa_time_mean']:>9.2f}{f'{hit_lb}/{runs}':>8}  {win}")
            print(lines[-1], flush=True)
    lines.append("")
    for size in dict.fromkeys(t[0] for t in table):
        rows = [t for t in table if t[0] == size]
        lines.append(f"{size}: A* chứng minh tối ưu {sum(t[2]['astar_optimal'] for t in rows)}/{len(rows)} bài; "
                     f"CSA tốt hơn A* {sum(t[4] == 'CSA' for t in rows)}/{len(rows)}, hòa {sum(t[4] == 'hòa' for t in rows)}, "
                     f"A* tốt hơn {sum(t[4] == 'A*' for t in rows)}; gap TB của CSA so với LB = "
                     f"{statistics.mean(100 * (t[2]['csa_mean'] - t[2]['lower_bound']) / t[2]['lower_bound'] for t in rows):.1f}%")
    with open(os.path.join(out_dir, "multi_seed.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "multi_seed.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["size", "seed", "LB", "astar_makespan", "astar_optimal", "astar_time", "astar_expanded",
                     "csa_best", "csa_mean", "csa_std", "csa_time_mean", "csa_hit_LB", "csa_runs", "better"])
        for size, s, r, hit_lb, win in table:
            wr.writerow([size, s, r["lower_bound"], r["astar_makespan"], r["astar_optimal"], round(r["astar_time"], 3),
                         r["astar_expanded"], r["csa_best"], round(r["csa_mean"], 2), round(r["csa_std"], 3),
                         round(r["csa_time_mean"], 3), hit_lb, runs, win])
    print("\n".join(lines[-len(dict.fromkeys(t[0] for t in table)):]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--params", action="store_true", help="chạy thêm thực nghiệm tham số CSA")
    ap.add_argument("--seeds", action="store_true", help="kiểm tra độ vững: thêm nhiều bài ngẫu nhiên (seed 2-4)")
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
        if args.seeds:
            experiment_multi_seed(args.out, args.quick)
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
    if args.seeds:
        experiment_multi_seed(args.out, args.quick)
    print(f"\nĐã lưu kết quả vào thư mục: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
