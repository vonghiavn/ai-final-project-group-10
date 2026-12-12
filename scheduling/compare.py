"""So sánh hiệu năng A* và CSA trên nhiều bộ dữ liệu (dùng chung cho GUI và dòng lệnh)."""

from __future__ import annotations

import csv
import statistics
from dataclasses import asdict, dataclass
from typing import Callable, List, Optional

from .astar import solve_astar
from .csa import CSAParams, solve_csa
from .instances import KNOWN_OPTIMUM
from .problem import Instance, validate_schedule


@dataclass
class AStarConfig:
    weight: float = 1.0
    max_nodes: int = 300_000
    time_limit: float = 30.0
    use_upper_bound: bool = True
    heuristic: str = "combined"


def short_name(name: str) -> str:
    """Tên ngắn để ghi trên trục biểu đồ."""
    if name.startswith("Ngẫu nhiên "):  # "Ngẫu nhiên 10x5 (seed=1)" -> "R10x5/s1"
        return "R" + name[len("Ngẫu nhiên "):].replace(" (seed=", "/s").rstrip(")")
    return name.split(" (")[0]


def compare_one(inst: Instance, a_cfg: AStarConfig, c_params: CSAParams, csa_runs: int = 5,
                should_stop: Optional[Callable[[], bool]] = None) -> dict:
    a = solve_astar(inst, a_cfg.weight, a_cfg.max_nodes, a_cfg.time_limit, a_cfg.use_upper_bound,
                    should_stop=should_stop, heuristic=a_cfg.heuristic)
    assert a.schedule is None or not validate_schedule(inst, a.schedule)

    csa_results = []
    base_seed = c_params.seed if c_params.seed is not None else 0
    for r in range(csa_runs):
        p = CSAParams(**{**asdict(c_params), "seed": base_seed + r})
        c = solve_csa(inst, p, should_stop=should_stop)
        assert not validate_schedule(inst, c.schedule)
        csa_results.append(c)
        if should_stop and should_stop():
            break

    ms = [c.makespan for c in csa_results]
    ts = [c.time_sec for c in csa_results]
    best_c = min(csa_results, key=lambda c: c.makespan)
    lb = a.lower_bound
    # Mốc tham chiếu ("Đạt tốt nhất"): tối ưu đã biết / tối ưu do A* chứng minh / nếu chưa có thì là
    # Cmax tốt nhất mà chính A* và CSA tìm được (KHÔNG phải BKS trong tài liệu).
    ref = KNOWN_OPTIMUM.get(inst.name)
    if ref is None:
        ref = a.makespan if a.optimal else min([m for m in [a.makespan, min(ms)] if m is not None])
    return {
        "instance": inst.name,
        "instance_short": short_name(inst.name),
        "size": f"{inst.n_jobs}x{inst.n_machines}",
        "n_ops": inst.n_operations,
        "lower_bound": lb,
        "reference": ref,
        "astar_makespan": a.makespan,
        "astar_optimal": a.optimal,
        "astar_time": a.time_sec,
        "astar_expanded": a.nodes_expanded,
        "astar_max_open": a.max_open,
        "astar_status": a.status,
        "csa_best": min(ms),
        "csa_mean": statistics.mean(ms),
        "csa_worst": max(ms),
        "csa_std": statistics.pstdev(ms) if len(ms) > 1 else 0.0,
        "csa_time_mean": statistics.mean(ts),
        "csa_evals_mean": statistics.mean(c.evaluations for c in csa_results),
        "csa_hit_ref": sum(m <= ref for m in ms),
        "csa_runs": len(ms),
        "csa_gap_best": 100.0 * (min(ms) - ref) / ref,
        "astar_gap": (100.0 * (a.makespan - ref) / ref) if a.makespan else None,
        # dữ liệu để vẽ
        "_instance": inst,
        "_astar": a,
        "_csa": csa_results,
        "_csa_best": best_c,
    }


def run_comparison(instances: List[Instance], a_cfg: AStarConfig, c_params: CSAParams,
                   csa_runs: int = 5, progress: Optional[Callable[[str], None]] = None,
                   should_stop: Optional[Callable[[], bool]] = None) -> List[dict]:
    rows = []
    for i, inst in enumerate(instances, 1):
        if progress:
            progress(f"[{i}/{len(instances)}] Đang chạy {inst.name} ...")
        rows.append(compare_one(inst, a_cfg, c_params, csa_runs, should_stop))
        if should_stop and should_stop():
            break
    return rows


CSV_COLUMNS = [
    "instance", "size", "n_ops", "lower_bound", "reference",
    "astar_makespan", "astar_optimal", "astar_gap", "astar_time", "astar_expanded", "astar_max_open",
    "csa_best", "csa_mean", "csa_worst", "csa_std", "csa_gap_best", "csa_hit_ref", "csa_runs",
    "csa_time_mean", "csa_evals_mean", "astar_status",
]


def save_csv(rows: List[dict], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()
                        if k in CSV_COLUMNS})


def format_table(rows: List[dict]) -> str:
    head = (f"{'Bộ dữ liệu':<26}{'Cỡ':>7}{'LB':>6}{'A*':>7}{'CMTƯ':>5}{'t A*(s)':>9}{'Nút A*':>9}"
            f"{'CSA best':>9}{'CSA TB':>8}{'std':>6}{'t CSA(s)':>9}{'Đạt tốt nhất':>13}")
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(
            f"{r['instance'][:25]:<26}{r['size']:>7}{r['lower_bound']:>6}"
            f"{(r['astar_makespan'] or '-'):>7}{('có' if r['astar_optimal'] else 'chưa'):>5}"
            f"{r['astar_time']:>9.2f}{r['astar_expanded']:>9}"
            f"{r['csa_best']:>9}{r['csa_mean']:>8.1f}{r['csa_std']:>6.1f}{r['csa_time_mean']:>9.2f}"
            f"{str(r['csa_hit_ref']) + '/' + str(r['csa_runs']):>13}"
        )
    return "\n".join(lines)
