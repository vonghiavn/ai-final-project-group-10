"""
Tạo / đọc / ghi dữ liệu bài toán JSSP.

Định dạng file văn bản (giống định dạng chuẩn của bộ benchmark OR-Library):
    Dòng 1:  <số job> <số máy>
    Mỗi dòng tiếp theo là 1 job: cặp "máy thời_gian" lặp lại theo thứ tự công đoạn
    Dòng bắt đầu bằng '#' là chú thích.

Ví dụ:
    # 3 job, 3 máy
    3 3
    0 3  1 2  2 2
    0 2  2 1  1 4
    1 4  2 3
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional

from .problem import Instance


# ----------------------------------------------------------------------------
# Bộ dữ liệu mẫu có sẵn
# ----------------------------------------------------------------------------
def _ex_3x3() -> Instance:
    # Ví dụ nhỏ: 3 công việc, 3 máy (job 2 chỉ có 2 công đoạn). Tối ưu Cmax = 11
    jobs = [
        [(0, 3), (1, 2), (2, 2)],
        [(0, 2), (2, 1), (1, 4)],
        [(1, 4), (2, 3)],
    ]
    return Instance("Ví dụ 3x3", jobs, 3)


def _ex_workshop_4x3() -> Instance:
    # Tình huống: xưởng cơ khí có 3 máy (M0 Tiện, M1 Phay, M2 Khoan), 4 đơn hàng
    jobs = [
        [(0, 5), (1, 4), (2, 2)],
        [(1, 3), (0, 6), (2, 3)],
        [(2, 4), (0, 2), (1, 5)],
        [(0, 3), (2, 4), (1, 3)],
    ]
    return Instance("Xưởng cơ khí 4x3", jobs, 3)


def _ex_5x4() -> Instance:
    jobs = [
        [(0, 4), (1, 3), (2, 6), (3, 2)],
        [(1, 5), (0, 2), (3, 4), (2, 3)],
        [(2, 3), (3, 5), (0, 3), (1, 4)],
        [(3, 2), (2, 4), (1, 5), (0, 3)],
        [(0, 3), (2, 2), (3, 3), (1, 6)],
    ]
    return Instance("Ví dụ 5x4", jobs, 4)


def _ft06() -> Instance:
    # Benchmark kinh điển Fisher & Thompson (1963) 6x6, tối ưu đã biết Cmax = 55
    raw = [
        [2, 1, 0, 3, 1, 6, 3, 7, 5, 3, 4, 6],
        [1, 8, 2, 5, 4, 10, 5, 10, 0, 10, 3, 4],
        [2, 5, 3, 4, 5, 8, 0, 9, 1, 1, 4, 7],
        [1, 5, 0, 5, 2, 5, 3, 3, 4, 8, 5, 9],
        [2, 9, 1, 3, 4, 5, 5, 4, 0, 3, 3, 1],
        [1, 3, 3, 3, 5, 9, 0, 10, 4, 4, 2, 1],
    ]
    jobs = [[(r[i], r[i + 1]) for i in range(0, len(r), 2)] for r in raw]
    return Instance("ft06 (6x6, tối ưu 55)", jobs, 6)


PRESETS = {
    "Ví dụ 3x3": _ex_3x3,
    "Xưởng cơ khí 4x3": _ex_workshop_4x3,
    "Ví dụ 5x4": _ex_5x4,
    "ft06 (6x6, tối ưu 55)": _ft06,
}

# Giá trị tối ưu đã biết (để đối chiếu khi so sánh)
KNOWN_OPTIMUM: Dict[str, int] = {"ft06 (6x6, tối ưu 55)": 55}


def get_preset(name: str) -> Instance:
    return PRESETS[name]()


# Bộ thực nghiệm chuẩn: các ví dụ có sẵn + các bài ngẫu nhiên kích thước tăng dần
BENCHMARK_SIZES_QUICK = [(8, 5), (10, 5)]
BENCHMARK_SIZES_FULL = [(8, 5), (8, 8), (10, 5), (10, 10), (15, 5), (15, 10), (20, 5), (20, 10)]


def benchmark_set(quick: bool = False) -> List[Instance]:
    insts = [fn() for fn in PRESETS.values()]
    sizes = BENCHMARK_SIZES_QUICK if quick else BENCHMARK_SIZES_FULL
    insts += [random_instance(n, m, 1, 20, seed=1) for n, m in sizes]
    return insts


# ----------------------------------------------------------------------------
# Sinh ngẫu nhiên
# ----------------------------------------------------------------------------
def random_instance(
    n_jobs: int,
    n_machines: int,
    p_min: int = 1,
    p_max: int = 10,
    seed: Optional[int] = None,
    full_route: bool = True,
) -> Instance:
    """
    Sinh ngẫu nhiên một bài toán JSSP.
    full_route=True : mỗi job đi qua TẤT CẢ các máy theo một hoán vị ngẫu nhiên (JSSP chuẩn).
    full_route=False: mỗi job đi qua một tập con ngẫu nhiên các máy (1..m công đoạn).
    """
    if n_jobs < 1 or n_machines < 1:
        raise ValueError("Số job và số máy phải >= 1")
    if p_min < 1 or p_max < p_min:
        raise ValueError("Khoảng thời gian xử lý không hợp lệ (1 <= pmin <= pmax)")
    rng = random.Random(seed)
    jobs = []
    for _ in range(n_jobs):
        machines = list(range(n_machines))
        rng.shuffle(machines)
        if not full_route:
            machines = machines[: rng.randint(1, n_machines)]
        jobs.append([(m, rng.randint(p_min, p_max)) for m in machines])
    name = f"Ngẫu nhiên {n_jobs}x{n_machines} (seed={seed})"
    return Instance(name, jobs, n_machines)


# ----------------------------------------------------------------------------
# Đọc / ghi văn bản
# ----------------------------------------------------------------------------
def parse_instance(text: str, name: str = "Dữ liệu nhập") -> Instance:
    text = text.lstrip("\ufeff")  # bỏ BOM nếu file được lưu dạng UTF-8 có BOM (vd. Notepad)
    lines = [ln.split("#", 1)[0].strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines:
        raise ValueError("Dữ liệu rỗng")
    try:
        header = [int(x) for x in lines[0].split()]
    except ValueError:
        raise ValueError("Dòng đầu phải là: <số job> <số máy>")
    if len(header) != 2:
        raise ValueError("Dòng đầu phải là: <số job> <số máy>")
    n_jobs, n_machines = header
    body = lines[1:]
    if len(body) != n_jobs:
        raise ValueError(f"Khai báo {n_jobs} job nhưng có {len(body)} dòng dữ liệu job")
    jobs = []
    for j, ln in enumerate(body):
        try:
            nums = [int(x) for x in ln.split()]
        except ValueError:
            raise ValueError(f"Dòng job {j}: chỉ được chứa số nguyên")
        if len(nums) % 2 != 0 or not nums:
            raise ValueError(f"Dòng job {j}: phải là các cặp 'máy thời_gian'")
        jobs.append([(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)])
    return Instance(name, jobs, n_machines)


def instance_to_text(inst: Instance) -> str:
    out: List[str] = [f"# {inst.name}", "# Mỗi dòng: cặp (máy thời_gian) theo thứ tự công đoạn",
                      f"{inst.n_jobs} {inst.n_machines}"]
    for ops in inst.jobs:
        out.append("  ".join(f"{m} {p}" for m, p in ops))
    return "\n".join(out) + "\n"


def load_instance(path: str) -> Instance:
    import os

    with open(path, encoding="utf-8") as f:
        return parse_instance(f.read(), name=os.path.splitext(os.path.basename(path))[0])


def save_instance(inst: Instance, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(instance_to_text(inst))
