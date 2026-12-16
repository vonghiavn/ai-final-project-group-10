"""
Thuật toán tìm kiếm Quạ - Crow Search Algorithm (CSA) cho JSSP - cài đặt từ đầu.
Tài liệu gốc: A. Askarzadeh, "A novel metaheuristic method for solving constrained
engineering optimization problems: Crow search algorithm", Computers & Structures, 2016.

1) Ý TƯỞNG SINH HỌC
   - Quạ giấu thức ăn ở một chỗ và NHỚ vị trí đó (memory).
   - Quạ hay bám theo con khác để ăn trộm thức ăn.
   - Nếu con bị theo dõi PHÁT HIỆN (xác suất AP), nó bay đi chỗ khác để đánh lừa.

2) CÔNG THỨC CẬP NHẬT (với mỗi quạ i, chọn ngẫu nhiên quạ j để bám theo)
       nếu rand >= AP:  x_i(t+1) = x_i(t) + r_i * fl * (m_j(t) - x_i(t))
       ngược lại:       x_i(t+1) = một vị trí ngẫu nhiên
       nếu f(x_i(t+1)) tốt hơn f(m_i):  m_i = x_i(t+1)
   - fl (flight length): độ dài bước bay. fl nhỏ -> tìm kiếm cục bộ, fl lớn (>1) -> toàn cục.
   - AP (awareness probability): cân bằng khai thác (AP nhỏ) và khám phá (AP lớn).
   - HAI ĐIỀU CHỈNH CỦA NHÓM so với bài báo gốc:
       (a) Bài gốc: r_i là MỘT số ngẫu nhiên trong [0,1] cho mỗi quạ.
           Ở đây (mặc định): r_i là VECTOR, mỗi chiều một số ngẫu nhiên riêng (per_dim_random=True);
           đặt per_dim_random=False để quay về đúng bản gốc. Thử trên R10x10, 10 lần chạy:
           vector -> Cmax TB 175.8, một số -> Cmax TB 182.5.
       (b) Bài gốc: nếu vị trí mới ra ngoài miền thì giữ vị trí cũ.
           Ở đây: kẹp (clip) vị trí mới về [0,1] để luôn hợp lệ với mã hóa Random-Key.

3) BIỂU DIỄN LỜI GIẢI CHO JSSP (Random-Key)
   - CSA làm việc trên không gian LIÊN TỤC, còn lịch là RỜI RẠC.
   - Mỗi quạ là vector x thuộc [0,1]^D, D = tổng số công đoạn.
   - Giải mã: sắp xếp x tăng dần -> lấy hoán vị chỉ số -> ánh xạ sang dãy job có lặp
         base = [0,0,0, 1,1,1, 2,2,2]  (job j lặp len(job j) lần)
         seq  = base[argsort(x)]
     rồi dùng decode_operation_sequence() để xếp lịch (chèn vào khe trống sớm nhất).
   - Hàm mục tiêu (fitness) = makespan của lịch giải mã được (càng nhỏ càng tốt).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .problem import Instance, Schedule, decode_operation_sequence


@dataclass
class CSAParams:
    n_crows: int = 30  # kích thước đàn (N)
    max_iter: int = 300  # số vòng lặp tối đa
    fl: float = 1.5  # độ dài bước bay (flight length)
    ap: float = 0.05  # xác suất nhận biết (awareness probability)
    seed: Optional[int] = None
    insertion: bool = True  # giải mã có chèn khe trống (active) hay không (semi-active)
    per_dim_random: bool = True  # r_i là vector ngẫu nhiên theo từng chiều (True) hay 1 số (False)
    time_limit: float = 120.0
    trace_iters: int = 0  # > 0: ghi diễn giải chi tiết của bấy nhiêu vòng lặp đầu (res.steps)

    def validate(self) -> None:
        if self.n_crows < 2:
            raise ValueError("Số quạ phải >= 2")
        if self.max_iter < 1:
            raise ValueError("Số vòng lặp phải >= 1")
        if self.fl <= 0:
            raise ValueError("fl phải > 0")
        if not (0.0 <= self.ap <= 1.0):
            raise ValueError("AP phải nằm trong [0, 1]")
        if self.trace_iters < 0:
            raise ValueError("Số vòng ghi diễn giải phải >= 0")


@dataclass
class CSAResult:
    schedule: Schedule
    makespan: int
    best_keys: np.ndarray
    history_best: List[int] = field(default_factory=list)  # makespan tốt nhất theo vòng lặp
    history_mean: List[float] = field(default_factory=list)  # trung bình bộ nhớ đàn
    iter_found: int = 0  # vòng lặp tìm ra lời giải tốt nhất
    evaluations: int = 0
    iterations: int = 0
    time_sec: float = 0.0
    status: str = ""
    steps: List[str] = field(default_factory=list)  # diễn giải từng bước (nếu bật ghi)


class _Decoder:
    """Ánh xạ vector random-key -> lịch, kèm bộ nhớ đệm (cache) để không giải mã lại."""

    def __init__(self, inst: Instance, insertion: bool):
        self.inst = inst
        self.insertion = insertion
        self.base = np.array([j for j, ops in enumerate(inst.jobs) for _ in ops], dtype=np.int64)
        self.cache: dict = {}
        self.evaluations = 0

    def sequence(self, keys: np.ndarray) -> np.ndarray:
        return self.base[np.argsort(keys, kind="stable")]

    def fitness(self, keys: np.ndarray) -> int:
        seq = self.sequence(keys)
        k = seq.tobytes()
        v = self.cache.get(k)
        if v is None:
            self.evaluations += 1
            v = decode_operation_sequence(self.inst, seq.tolist(), self.insertion).makespan
            if len(self.cache) < 200_000:
                self.cache[k] = v
        return v

    def schedule(self, keys: np.ndarray) -> Schedule:
        return decode_operation_sequence(self.inst, self.sequence(keys).tolist(), self.insertion)

    def explain(self, keys: np.ndarray, limit: int = 16) -> List[str]:
        """Diễn giải cách giải mã random-key -> dãy công đoạn -> lịch (cho chế độ từng bước)."""
        D = len(keys)
        show = min(D, limit)
        more = " ..." if D > show else ""
        order = np.argsort(keys, kind="stable")
        seq = self.base[order]
        counter = [0] * self.inst.n_jobs
        ops = []
        for jj in seq[:show]:
            ops.append(f"O({jj},{counter[jj]})")
            counter[jj] += 1
        return [
            "  Vị trí (số thực) : " + " ".join(f"{v:.2f}" for v in keys[:show]) + more,
            "  Gắn với job      : " + " ".join(f"J{b:<3}" for b in self.base[:show]) + more,
            "  Sắp tăng dần     : " + " ".join(f"{keys[o]:.2f}" for o in order[:show]) + more,
            "  -> dãy job       : " + " ".join(f"J{b:<3}" for b in seq[:show]) + more,
            "  -> thứ tự xếp    : " + " ".join(ops) + more,
            f"  -> xếp lần lượt vào khe trống sớm nhất trên máy -> lịch có Cmax = "
            f"{self.schedule(keys).makespan}",
        ]
