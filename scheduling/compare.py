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
