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


ASTAR_VARIANTS = [
    # (tên, w, dùng cận trên UB)
    ("A* thuần", 1.0, False),
    ("A* + UB", 1.0, True),
    ("WA* w=1.3", 1.3, True),
    ("WA* w=1.5", 1.5, True),
]


def experiment_astar_variants(rows, out_dir: str) -> None:
    """
    So sánh KỸ CSA với thuật toán bắt buộc A* (theo ghi chú (*) của thầy):
    chạy nhiều biến thể của chính A* trên cùng bộ dữ liệu, so với CSA.
    Chỉ tiêu: Cmax, gap% so với cận dưới LB, thời gian, số nút mở rộng.
    """
    import csv

    import numpy as np

    from scheduling.astar import solve_astar

    table = []
    for r in rows:
        inst, lb = r["_instance"], r["lower_bound"]
        entry = {"instance": r["instance_short"], "size": r["size"], "LB": lb, "methods": {}}
        for name, w, ub in ASTAR_VARIANTS:
            if name == "A* + UB":
                a = r["_astar"]  # đã chạy ở phần so sánh chính (cùng cấu hình)
            else:
                print(f"  {r['instance']}: {name} ...", flush=True)
                a = solve_astar(inst, weight=w, max_nodes=300_000, time_limit=30.0, use_upper_bound=ub)
            lb = max(lb, a.lower_bound)
            entry["methods"][name] = (a.makespan, a.time_sec, a.nodes_expanded, a.optimal)
        entry["methods"]["CSA (TB)"] = (r["csa_mean"], r["csa_time_mean"], None, False)
        entry["methods"]["CSA (best)"] = (r["csa_best"], r["csa_time_mean"], None, False)
        entry["LB"] = lb
        table.append(entry)

    names = [v[0] for v in ASTAR_VARIANTS] + ["CSA (TB)", "CSA (best)"]
    lines = ["So sánh CSA với các biến thể của A* (giới hạn A*: 300.000 nút / 30 s).",
             "Ô = Cmax / gap% so với cận dưới LB / thời gian (s); '*' = đã chứng minh tối ưu", ""]
    head = f"{'Bộ dữ liệu':<18}{'Cỡ':>6}{'LB':>5} | " + " | ".join(f"{n:^20}" for n in names)
    lines += [head, "-" * len(head)]
    with open(os.path.join(out_dir, "astar_variants.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["instance", "size", "LB", "method", "makespan", "gap_percent", "time_s",
                     "nodes_expanded", "proven_optimal"])
        for e in table:
            cells = []
            for n in names:
                ms, t, nodes, opt = e["methods"][n]
                gap = 100.0 * (ms - e["LB"]) / e["LB"]
                cells.append(f"{ms:>6.1f}{'*' if opt else ' '} {gap:>5.1f}% {t:>5.2f}s")
                wr.writerow([e["instance"], e["size"], e["LB"], n, round(ms, 2), round(gap, 2),
                             round(t, 3), nodes if nodes is not None else "", opt])
            lines.append(f"{e['instance'][:17]:<18}{e['size']:>6}{e['LB']:>5} | " + " | ".join(cells))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out_dir, "astar_variants.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")

    # Biểu đồ gap% theo từng phương pháp
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(table))
    wbar = 0.8 / len(names)
    for k, n in enumerate(names):
        gaps = [100.0 * (e["methods"][n][0] - e["LB"]) / e["LB"] for e in table]
        ax.bar(x - 0.4 + wbar * (k + 0.5), gaps, wbar, label=n)
    ax.set_xticks(x)
    ax.set_xticklabels([e["instance"] for e in table], rotation=20, fontsize=8)
    ax.set_ylabel("Gap % so với cận dưới (0 = tối ưu)")
    ax.set_title("So sánh CSA với các biến thể của A*", fontsize=11)
    ax.legend(fontsize=8, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "astar_variants.png"), dpi=150)
    plt.close(fig)


def experiment_heuristics(out_dir: str, quick: bool) -> None:
    """
    Khai thác triệt để A*: so sánh 4 heuristic (h=0/UCS, theo job, theo máy, kết hợp)
    trên cùng bộ dữ liệu, KHÔNG dùng cận trên UB để thấy rõ vai trò của h.
    """
    import csv

    from scheduling.astar import HEURISTICS, solve_astar
    from scheduling.instances import PRESETS
    from scheduling.visualize import plot_heuristic_bars

    SHORT = {"combined": "Kết hợp job + máy", "job": "Chỉ theo job", "machine": "Chỉ theo máy",
             "zero": "h = 0 (UCS)"}
    insts = [fn() for fn in PRESETS.values()]
    insts += [random_instance(n, m, 1, 20, seed=1) for n, m in ([(6, 4)] if quick else [(6, 4), (7, 5), (8, 5)])]
    limit = 100_000 if quick else 300_000
    lines = [f"So sánh heuristic của A* (w = 1, không dùng UB, tối đa {limit:,} nút / 30 s)",
             "Ô = số nút mở rộng / thời gian (s); '*' = đã chứng minh tối ưu, '!' = hết giới hạn", ""]
    head = f"{'Bộ dữ liệu':<24}{'Cmax TƯ':>8} | " + " | ".join(f"{SHORT[h]:^24}" for h in HEURISTICS)
    lines += [head, "-" * len(head)]
    results = []
    with open(os.path.join(out_dir, "heuristics.csv"), "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["instance", "heuristic", "makespan", "proven_optimal", "nodes_expanded", "time_s"])
        for inst in insts:
            print(f"  Heuristic trên {inst.name} ...", flush=True)
            rs = {h: solve_astar(inst, max_nodes=limit, time_limit=30.0, use_upper_bound=False, heuristic=h)
                  for h in HEURISTICS}
            opt = rs["combined"].makespan if rs["combined"].optimal else "?"
            cells = []
            for h, r in rs.items():
                cells.append(f"{r.nodes_expanded:>9,}{'*' if r.optimal else '!'} {r.time_sec:>7.2f}s".center(24))
                wr.writerow([inst.name, h, r.makespan, r.optimal, r.nodes_expanded, round(r.time_sec, 3)])
            lines.append(f"{inst.name[:23]:<24}{str(opt):>8} | " + " | ".join(cells))
            results.append((inst, rs))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out_dir, "heuristics.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")

    # Hình minh họa cho ft06 (bộ benchmark) - đưa vào báo cáo
    for inst, rs in results:
        if inst.name.startswith("ft06"):
            fig, ax = plt.subplots(figsize=(9, 5))
            plot_heuristic_bars(ax, [(HEURISTICS[h], r.nodes_expanded, r.optimal, r.makespan)
                                     for h, r in rs.items()], f"Số nút A* phải mở rộng theo heuristic - {inst.name}")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "heuristics_ft06.png"), dpi=150)
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--params", action="store_true", help="chạy thêm thực nghiệm tham số CSA")
    ap.add_argument("--variants", action="store_true", help="so sánh CSA với các biến thể của A*")
    ap.add_argument("--heuristics", action="store_true", help="so sánh 4 heuristic của A*")
    ap.add_argument("--seeds", action="store_true", help="kiểm tra độ vững: thêm nhiều bài ngẫu nhiên (seed 2-4)")
    ap.add_argument("--no-main", action="store_true",
                    help="bỏ qua so sánh chính (chỉ chạy các thực nghiệm phụ --seeds/--params/--heuristics)")
    ap.add_argument("--all", action="store_true", help="chạy tất cả thực nghiệm phụ")
    # Mặc định ghi vào results/ CẠNH file này (chạy từ thư mục nào cũng đúng chỗ)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(args.out, exist_ok=True)

    if args.all:
        args.params = args.heuristics = args.seeds = True
        # --variants cần kết quả so sánh chính nên chỉ bật khi không có --no-main
        args.variants = args.variants or not args.no_main
    if args.no_main:
        if args.variants:
            ap.error("--variants cần kết quả so sánh chính, không dùng chung với --no-main")
        if args.heuristics:
            experiment_heuristics(args.out, args.quick)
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

    if args.heuristics:
        experiment_heuristics(args.out, args.quick)
    if args.variants:
        experiment_astar_variants(rows, args.out)
    if args.params:
        experiment_parameters(args.out, args.quick)
    if args.seeds:
        experiment_multi_seed(args.out, args.quick)
    print(f"\nĐã lưu kết quả vào thư mục: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
