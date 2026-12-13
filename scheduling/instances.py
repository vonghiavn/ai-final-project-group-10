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
