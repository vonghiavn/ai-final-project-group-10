"""
Mô hình bài toán lập lịch Job Shop (JSSP - Job Shop Scheduling Problem).

Bài toán:
    - Có n công việc (job) và m máy (machine).
    - Mỗi job j gồm một chuỗi công đoạn (operation) PHẢI làm theo đúng thứ tự:
          O(j,0) -> O(j,1) -> ... -> O(j,k)
      Mỗi công đoạn O(j,k) chạy trên một máy xác định M(j,k) trong thời gian p(j,k).
    - Ràng buộc:
        (1) Thứ tự công nghệ: O(j,k+1) chỉ bắt đầu khi O(j,k) đã xong.
        (2) Tài nguyên: mỗi máy tại một thời điểm chỉ xử lý 1 công đoạn.
        (3) Không ngắt quãng (non-preemptive): đã chạy thì chạy đến hết.
    - Mục tiêu: cực tiểu makespan Cmax = thời điểm hoàn thành công đoạn cuối cùng.

Module này chỉ chứa CẤU TRÚC DỮ LIỆU + HÀM DÙNG CHUNG cho cả A* và CSA:
    - Instance          : dữ liệu đầu vào
    - ScheduledOp, Schedule : lời giải (lịch)
    - decode_operation_sequence : giải mã 1 dãy job -> lịch (dùng cho CSA)
    - validate_schedule : kiểm tra lịch hợp lệ (dùng để kiểm thử)
    - trivial_lower_bound : cận dưới đơn giản của Cmax
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

Operation = Tuple[int, int]  # (máy, thời gian xử lý)


# ----------------------------------------------------------------------------
# Dữ liệu đầu vào
# ----------------------------------------------------------------------------
@dataclass
class Instance:
    """Một bộ dữ liệu JSSP."""

    name: str
    jobs: List[List[Operation]]  # jobs[j][k] = (machine, duration)
    n_machines: int
    # Các mảng tính sẵn để thuật toán chạy nhanh hơn
    remaining: List[List[int]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.validate()
        # remaining[j][k] = tổng thời gian các công đoạn từ k đến hết của job j
        self.remaining = []
        for ops in self.jobs:
            rem = [0] * (len(ops) + 1)
            for k in range(len(ops) - 1, -1, -1):
                rem[k] = rem[k + 1] + ops[k][1]
            self.remaining.append(rem)

    # ---- thuộc tính tiện dụng ----
    @property
    def n_jobs(self) -> int:
        return len(self.jobs)

    @property
    def n_operations(self) -> int:
        return sum(len(ops) for ops in self.jobs)

    def machine_loads(self) -> List[int]:
        loads = [0] * self.n_machines
        for ops in self.jobs:
            for m, p in ops:
                loads[m] += p
        return loads

    def validate(self) -> None:
        """Kiểm tra dữ liệu hợp lệ, ném ValueError nếu sai."""
        if self.n_machines <= 0:
            raise ValueError("Số máy phải > 0")
        if not self.jobs:
            raise ValueError("Phải có ít nhất 1 công việc")
        for j, ops in enumerate(self.jobs):
            if not ops:
                raise ValueError(f"Công việc J{j} không có công đoạn nào")
            for k, (m, p) in enumerate(ops):
                if not (0 <= m < self.n_machines):
                    raise ValueError(
                        f"J{j} công đoạn {k}: máy M{m} không tồn tại (0..{self.n_machines - 1})"
                    )
                if p <= 0:
                    raise ValueError(f"J{j} công đoạn {k}: thời gian phải > 0")

    def summary(self) -> str:
        return (
            f"{self.name}: {self.n_jobs} công việc x {self.n_machines} máy, "
            f"{self.n_operations} công đoạn, cận dưới LB = {trivial_lower_bound(self)}"
        )


# ----------------------------------------------------------------------------
# Lời giải
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class ScheduledOp:
    job: int
    index: int  # thứ tự công đoạn trong job
    machine: int
    start: int
    end: int


@dataclass
class Schedule:
    ops: List[ScheduledOp]

    @property
    def makespan(self) -> int:
        return max((o.end for o in self.ops), default=0)

    def by_machine(self, n_machines: int) -> List[List[ScheduledOp]]:
        res: List[List[ScheduledOp]] = [[] for _ in range(n_machines)]
        for o in self.ops:
            res[o.machine].append(o)
        for lst in res:
            lst.sort(key=lambda o: o.start)
        return res

    def to_text(self, n_machines: int) -> str:
        lines = []
        for m, lst in enumerate(self.by_machine(n_machines)):
            seq = "  ".join(f"J{o.job}[{o.start}-{o.end}]" for o in lst)
            lines.append(f"M{m}: {seq}")
        lines.append(f"Makespan = {self.makespan}")
        return "\n".join(lines)


# ----------------------------------------------------------------------------
# Hàm dùng chung
# ----------------------------------------------------------------------------
def trivial_lower_bound(inst: Instance) -> int:
    """Cận dưới của Cmax: max(job dài nhất, máy bận nhất)."""
    lb_job = max(rem[0] for rem in inst.remaining)
    lb_machine = max(inst.machine_loads())
    return max(lb_job, lb_machine)


def decode_operation_sequence(inst: Instance, seq: Sequence[int], insertion: bool = True) -> Schedule:
    """
    Giải mã một "dãy công việc có lặp" (operation-based representation) thành lịch.

    seq là dãy chỉ số job, job j xuất hiện đúng len(jobs[j]) lần.
    Lần xuất hiện thứ k của j tương ứng công đoạn O(j,k).

    Ví dụ (3 job, mỗi job 2 công đoạn):  seq = [1, 0, 0, 2, 1, 2]
        -> lần lượt xếp O(1,0), O(0,0), O(0,1), O(2,0), O(1,1), O(2,1)

    insertion=True : mỗi công đoạn được chèn vào KHE TRỐNG sớm nhất trên máy
                     (tạo lịch "active" -> chất lượng tốt hơn).
    insertion=False: chỉ xếp sau công đoạn cuối trên máy (lịch semi-active).
    """
    next_op = [0] * inst.n_jobs
    job_ready = [0] * inst.n_jobs
    # Với mỗi máy lưu danh sách khoảng bận đã sắp xếp theo thời điểm bắt đầu
    busy_starts: List[List[int]] = [[] for _ in range(inst.n_machines)]
    busy_ends: List[List[int]] = [[] for _ in range(inst.n_machines)]
    result: List[ScheduledOp] = []

    for j in seq:
        k = next_op[j]
        if k >= len(inst.jobs[j]):
            raise ValueError(f"Dãy giải mã sai: job {j} xuất hiện quá số công đoạn")
        m, p = inst.jobs[j][k]
        starts, ends = busy_starts[m], busy_ends[m]
        earliest = job_ready[j]

        if insertion:
            # Tìm khe trống đầu tiên [prev_end, next_start) chứa được [t, t+p)
            t = earliest
            pos = 0
            placed = False
            prev_end = 0
            for pos in range(len(starts)):
                t = max(earliest, prev_end)
                if t + p <= starts[pos]:
                    placed = True
                    break
                prev_end = ends[pos]
            if not placed:
                pos = len(starts)
                t = max(earliest, prev_end)
        else:
            t = max(earliest, ends[-1] if ends else 0)
            pos = len(starts)

        starts.insert(pos, t)
        ends.insert(pos, t + p)
        result.append(ScheduledOp(j, k, m, t, t + p))
        next_op[j] = k + 1
        job_ready[j] = t + p

    if len(result) != inst.n_operations:
        raise ValueError("Dãy giải mã thiếu công đoạn")
    return Schedule(result)


def validate_schedule(inst: Instance, sched: Schedule) -> List[str]:
    """Trả về danh sách lỗi (rỗng nếu lịch hợp lệ)."""
    errors: List[str] = []
    seen = {(o.job, o.index): o for o in sched.ops}
    if len(seen) != inst.n_operations or len(sched.ops) != inst.n_operations:
        errors.append("Số công đoạn trong lịch không khớp dữ liệu")
    for j, ops in enumerate(inst.jobs):
        prev_end = 0
        for k, (m, p) in enumerate(ops):
            o = seen.get((j, k))
            if o is None:
                errors.append(f"Thiếu công đoạn O({j},{k})")
                continue
            if o.machine != m or o.end - o.start != p:
                errors.append(f"O({j},{k}) sai máy hoặc sai thời gian")
            if o.start < prev_end:
                errors.append(f"O({j},{k}) bắt đầu trước khi công đoạn trước xong")
            prev_end = o.end
    for m, lst in enumerate(sched.by_machine(inst.n_machines)):
        for a, b in zip(lst, lst[1:]):
            if b.start < a.end:
                errors.append(f"Máy M{m}: J{a.job} và J{b.job} chồng lấn thời gian")
    return errors


def schedule_from_ops(ops: List[ScheduledOp]) -> Schedule:
    return Schedule(sorted(ops, key=lambda o: (o.start, o.machine)))


__all__ = [
    "Operation",
    "Instance",
    "ScheduledOp",
    "Schedule",
    "trivial_lower_bound",
    "decode_operation_sequence",
    "validate_schedule",
    "schedule_from_ops",
]
