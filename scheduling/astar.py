"""
Thuật toán A* (A-Star) cho bài toán Job Shop Scheduling - cài đặt từ đầu.

1) KHÔNG GIAN TRẠNG THÁI
   Một nút (node) = một LỊCH DANG DỞ, mô tả bởi:
       next_op[j]   : công đoạn tiếp theo cần xếp của job j
       job_free[j]  : thời điểm job j rảnh (công đoạn trước của nó xong)
       mach_free[m] : thời điểm máy m rảnh
   - Nút gốc: chưa xếp công đoạn nào.
   - Nút đích: đã xếp đủ tất cả công đoạn.

2) PHÉP MỞ RỘNG (sinh nút con) - quy tắc Giffler & Thompson (1960)
   - Xét các công đoạn "có thể xếp" (công đoạn tiếp theo của mỗi job).
   - Tính thời điểm hoàn thành sớm nhất C* trong số đó, ứng với máy m*.
   - Tập xung đột = các công đoạn trên m* có thể bắt đầu trước C*.
   - Mỗi công đoạn trong tập xung đột sinh ra 1 nút con.
   => Chỉ sinh các lịch "active". Tập lịch active luôn chứa lịch tối ưu,
      nên A* vẫn tìm được tối ưu nhưng số nhánh ít hơn rất nhiều.

3) HÀM ĐÁNH GIÁ  f(n) = g(n) + w * h(n)
   - g(n)  = makespan của lịch dang dở (thời điểm xong muộn nhất hiện tại).
   - LB(n) = cận dưới của makespan của MỌI lịch đầy đủ mở rộng từ n:
         LB_job(j)  = job_free[j] + tổng thời gian còn lại của job j
         LB_máy(m)  = max(mach_free[m], head nhỏ nhất) + tải còn lại của m + tail nhỏ nhất
         LB(n)      = max(g(n), max_j LB_job, max_m LB_máy)
   - h(n)  = LB(n) - g(n) >= 0  (ước lượng chi phí còn lại)
   - Vì LB(n) không vượt quá makespan tốt nhất có thể => h ADMISSIBLE
     => với w = 1, nút đích đầu tiên được lấy ra khỏi OPEN là TỐI ƯU.
   - w > 1 : Weighted A* - nhanh hơn, không đảm bảo tối ưu (dùng cho bài toán lớn).

4) CÁC CẢI TIẾN THỰC TẾ (có thể bật/tắt để so sánh)
   - Danh sách CLOSED (tập trạng thái đã duyệt) để loại trùng lặp.
   - Cận trên UB: tạo một lịch tham lam ban đầu; nút có LB >= UB bị tỉa
     (không làm mất tính tối ưu).
   - Giới hạn số nút / thời gian: nếu vượt, trả về lời giải tốt nhất đã có
     (hoàn thiện nút tốt nhất trong OPEN bằng quy tắc tham lam) kèm cận dưới.
"""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from .problem import Instance, Schedule, ScheduledOp, schedule_from_ops, trivial_lower_bound

INF = float("inf")


# ----------------------------------------------------------------------------
# Cấu trúc nút
# ----------------------------------------------------------------------------
class Node:
    __slots__ = ("next_op", "job_free", "mach_free", "g", "lb", "f", "depth", "parent", "op")

    def __init__(self, next_op, job_free, mach_free, g, depth, parent, op):
        self.next_op: Tuple[int, ...] = next_op
        self.job_free: Tuple[int, ...] = job_free
        self.mach_free: Tuple[int, ...] = mach_free
        self.g: int = g
        self.depth: int = depth
        self.parent: Optional["Node"] = parent
        self.op: Optional[ScheduledOp] = op  # công đoạn vừa xếp để tạo ra nút này
        self.lb: int = 0
        self.f: float = 0.0

    def key(self):
        # (next_op, job_free, mach_free) xác định hoàn toàn tương lai của nút
        return (self.next_op, self.job_free, self.mach_free)


@dataclass
class AStarResult:
    schedule: Optional[Schedule]
    makespan: Optional[int]
    optimal: bool  # đã CHỨNG MINH tối ưu hay chưa
    lower_bound: int  # cận dưới chứng minh được
    status: str
    nodes_expanded: int = 0
    nodes_generated: int = 0
    nodes_pruned: int = 0
    duplicates: int = 0
    max_open: int = 0
    time_sec: float = 0.0
    initial_ub: Optional[int] = None
    trace: List[Tuple[int, int]] = field(default_factory=list)  # (số nút đã mở, f hiện tại)
    heuristic: str = "combined"
    steps: List[str] = field(default_factory=list)  # diễn giải từng bước (nếu bật ghi)

    @property
    def gap_percent(self) -> float:
        if not self.makespan or not self.lower_bound:
            return 0.0
        return 100.0 * (self.makespan - self.lower_bound) / self.lower_bound


# ----------------------------------------------------------------------------
# Các hàm thành phần
# ----------------------------------------------------------------------------
# Các heuristic có thể chọn (để "khai thác triệt để" A*: so sánh độ mạnh của heuristic)
#   - "zero"    : h(n) = 0               -> A* suy biến thành UCS (tìm kiếm mù theo chi phí)
#   - "job"     : chỉ dùng cận theo job
#   - "machine" : chỉ dùng cận theo máy
#   - "combined": max(cận job, cận máy) -> mạnh nhất (mặc định)
# Cả 4 đều ADMISSIBLE (không vượt quá giá trị thật) nên A* với w=1 vẫn cho lời giải tối ưu;
# heuristic càng "sát" thì số nút phải mở rộng càng ít.
HEURISTICS = {
    "combined": "Kết hợp job + máy (mạnh nhất)",
    "job": "Chỉ cận theo job",
    "machine": "Chỉ cận theo máy",
    "zero": "h = 0 (UCS - tìm kiếm mù)",
}


def lower_bound(inst: Instance, node: Node, heuristic: str = "combined") -> int:
    """Cận dưới LB(n) - xem giải thích ở đầu file. h(n) = LB(n) - g(n)."""
    if heuristic not in HEURISTICS:
        raise ValueError(f"Heuristic không hợp lệ: {heuristic}")
    if heuristic == "zero":
        return node.g
    use_job = heuristic in ("combined", "job")
    use_machine = heuristic in ("combined", "machine")
    M = inst.n_machines
    lb = node.g
    rem_load = [0] * M
    min_head = [INF] * M
    min_tail = [INF] * M
    for j, ops in enumerate(inst.jobs):
        k = node.next_op[j]
        if k >= len(ops):
            continue
        rem = inst.remaining[j]
        t = node.job_free[j]
        # Cận theo job: job j còn phải làm rem[k] đơn vị thời gian nữa
        if use_job and t + rem[k] > lb:
            lb = t + rem[k]
        for kk in range(k, len(ops)):
            m, p = ops[kk]
            if t < min_head[m]:
                min_head[m] = t  # head: sớm nhất công đoạn này có thể bắt đầu
            tail = rem[kk + 1]  # tail: thời gian job còn phải làm sau công đoạn này
            if tail < min_tail[m]:
                min_tail[m] = tail
            rem_load[m] += p
            t += p
    # Cận theo máy: máy m còn phải xử lý rem_load[m]
    if not use_machine:
        return int(lb)
    for m in range(M):
        if rem_load[m]:
            v = max(node.mach_free[m], min_head[m]) + rem_load[m] + min_tail[m]
            if v > lb:
                lb = v
    return int(lb)


def conflict_set(inst: Instance, node: Node) -> List[Tuple[int, int, int, int, int]]:
    """Tập xung đột Giffler-Thompson: danh sách (job, k, máy, start, p)."""
    cands = []
    best_end, best_m = INF, -1
    for j, ops in enumerate(inst.jobs):
        k = node.next_op[j]
        if k < len(ops):
            m, p = ops[k]
            est = max(node.job_free[j], node.mach_free[m])
            cands.append((j, k, m, est, p))
            if est + p < best_end:
                best_end, best_m = est + p, m
    return [c for c in cands if c[2] == best_m and c[3] < best_end]


def make_child(node: Node, j: int, k: int, m: int, start: int, p: int) -> Node:
    end = start + p
    next_op = list(node.next_op)
    next_op[j] = k + 1
    job_free = list(node.job_free)
    job_free[j] = end
    mach_free = list(node.mach_free)
    mach_free[m] = end
    return Node(tuple(next_op), tuple(job_free), tuple(mach_free), max(node.g, end),
                node.depth + 1, node, ScheduledOp(j, k, m, start, end))


def describe_node(node: Node, n_ops: int) -> str:
    """Mô tả ngắn gọn một nút (dùng cho chế độ diễn giải từng bước)."""
    made_by = (f"vừa xếp O({node.op.job},{node.op.index}) lên M{node.op.machine} "
               f"[{node.op.start}-{node.op.end}]" if node.op else "nút gốc")
    return (f"Nút: {made_by}; đã xếp {node.depth}/{n_ops} công đoạn | g = {node.g}, "
            f"LB = {node.lb}, h = {node.lb - node.g}, f = {node.f:g} | job rảnh lúc {list(node.job_free)}, "
            f"máy rảnh lúc {list(node.mach_free)}")


def reconstruct(node: Node) -> Schedule:
    ops = []
    while node is not None and node.op is not None:
        ops.append(node.op)
        node = node.parent
    return schedule_from_ops(ops)


def complete_greedily(inst: Instance, node: Node) -> Node:
    """
    Hoàn thiện một lịch dang dở bằng quy tắc ưu tiên MWKR
    (Most Work Remaining - job còn nhiều việc nhất được ưu tiên) trên tập xung đột.
    Dùng để tạo cận trên UB ban đầu và lời giải dự phòng khi A* hết giới hạn.
    """
    while node.depth < inst.n_operations:
        cs = conflict_set(inst, node)
        j, k, m, s, p = max(cs, key=lambda c: (inst.remaining[c[0]][c[1]], -c[3]))
        node = make_child(node, j, k, m, s, p)
    return node


# ----------------------------------------------------------------------------
# Thuật toán A*
# ----------------------------------------------------------------------------
def solve_astar(
    inst: Instance,
    weight: float = 1.0,
    max_nodes: int = 300_000,
    time_limit: float = 60.0,
    use_upper_bound: bool = True,
    progress: Optional[Callable[[dict], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    heuristic: str = "combined",
    max_trace_steps: int = 0,
) -> AStarResult:
    """
    weight          : hệ số w của Weighted A* (1.0 = A* chuẩn, đảm bảo tối ưu)
    max_nodes       : số nút tối đa được mở rộng
    time_limit      : giới hạn thời gian (giây)
    use_upper_bound : dùng cận trên từ lời giải tham lam để tỉa nhánh
    progress        : hàm callback báo tiến độ (cho giao diện)
    should_stop     : hàm trả về True nếu người dùng bấm Dừng
    heuristic       : "combined" | "job" | "machine" | "zero" (xem HEURISTICS)
    max_trace_steps : > 0 thì ghi lại diễn giải chi tiết của bấy nhiêu bước đầu (res.steps)
    """
    if weight < 1.0:
        raise ValueError("Hệ số w phải >= 1")
    t0 = time.perf_counter()
    n_ops = inst.n_operations
    counter = itertools.count()

    root = Node(tuple([0] * inst.n_jobs), tuple([0] * inst.n_jobs),
                tuple([0] * inst.n_machines), 0, 0, None, None)
    root.lb = lower_bound(inst, root, heuristic)
    root.f = root.lb

    # Cận trên ban đầu (lời giải tham lam)
    incumbent: Optional[Node] = None
    ub = INF
    if use_upper_bound:
        incumbent = complete_greedily(inst, root)
        ub = incumbent.g
    res = AStarResult(None, None, False, root.lb, "", initial_ub=None if ub == INF else int(ub),
                      heuristic=heuristic)
    steps = res.steps
    if max_trace_steps > 0:
        steps += [
            "DIỄN GIẢI TỪNG BƯỚC THUẬT TOÁN A*",
            f"Dữ liệu: {inst.name}  |  Heuristic: {HEURISTICS[heuristic]}  |  w = {weight:g}",
            "Ký hiệu: O(j,k) = công đoạn thứ k của job j (đếm từ 0); [s-e] = bắt đầu - kết thúc",
            "         g = makespan của lịch dang dở; LB = cận dưới; h = LB - g; f = g + w*h",
            "         OPEN = các nút chờ xét (hàng đợi ưu tiên theo f); CLOSED = các nút đã mở rộng",
            (f"Cận trên ban đầu UB = {int(ub)} (lịch tham lam MWKR) - nút con có LB >= UB sẽ bị tỉa"
             if use_upper_bound else "Không dùng cận trên UB"),
            "",
            f"Khởi tạo: nút gốc (chưa xếp công đoạn nào), g = 0, h = {root.lb}, f = {root.f:g}. OPEN = {{gốc}}",
            "",
        ]

    # OPEN: hàng đợi ưu tiên theo (f, -độ sâu, thứ tự chèn)
    #   -độ sâu: khi f bằng nhau ưu tiên nút sâu hơn -> tới đích nhanh hơn
    open_heap: List[Tuple[float, int, int, Node]] = [(root.f, 0, next(counter), root)]
    closed = set()  # CLOSED: các trạng thái đã mở rộng

    def finish(status: str, best: Optional[Node], optimal: bool, lb: int) -> AStarResult:
        res.status = status
        res.optimal = optimal
        res.time_sec = time.perf_counter() - t0
        # Cận dưới báo ra không bao giờ yếu hơn LB đơn giản (job dài nhất / máy bận nhất),
        # kể cả khi dùng heuristic yếu ("job", "zero") mà dừng sớm vì hết giới hạn
        proven = max(lb, root.lb, trivial_lower_bound(inst))
        if best is not None:
            res.schedule = reconstruct(best)
            res.makespan = best.g
            res.lower_bound = min(proven, best.g)
            if not optimal and best.g <= proven:
                res.optimal = True
                note = "(lời giải đạt cận dưới đơn giản nên tối ưu)"
                res.status = (status.replace("(chưa chứng minh tối ưu)", note)
                              if "(chưa chứng minh tối ưu)" in status else f"{status} {note}")
        else:
            res.lower_bound = proven
        return res

    while open_heap:
        f, _, _, node = heapq.heappop(open_heap)

        key = node.key()
        if key in closed:
            res.duplicates += 1
            continue

        # Kiểm tra đích
        if node.depth == n_ops:
            if max_trace_steps > 0:
                steps.append(f"Bước cuối: lấy ra nút có f = {f:g} - đây là nút ĐÍCH (đã xếp đủ {n_ops} "
                             f"công đoạn) -> DỪNG. Cmax = g = {node.g}.")
                if weight == 1.0:
                    steps.append("  Vì h admissible nên mọi nút còn trong OPEN có f >= Cmax này "
                                 "-> lời giải TỐI ƯU.")
            exact = weight == 1.0
            if exact:
                return finish("Tìm thấy lời giải tối ưu (A*)", node, True, node.g)
            # Weighted A*: cận dưới = LB nhỏ nhất còn trong OPEN; Cmax <= w * tối ưu
            proven = min([node.lb] + [n.lb for _, _, _, n in open_heap])
            return finish(f"Tìm thấy lời giải (Weighted A*, w={weight:g}, "
                          f"đảm bảo Cmax <= {weight:g} x tối ưu)", node, node.g <= proven, proven)

        # Nút có LB >= UB thì không thể cho lời giải tốt hơn UB (UB có thể đã giảm sau khi nút vào OPEN)
        if node.lb >= ub:
            if weight > 1.0:
                # Weighted A*: OPEN xếp theo f = g + w*h chứ không theo LB, nên các nút còn lại
                # trong OPEN vẫn có thể có LB < UB -> chỉ bỏ nút này rồi duyệt tiếp, KHÔNG dừng.
                res.nodes_pruned += 1
                if max_trace_steps > 0 and res.nodes_expanded < max_trace_steps:
                    steps.append(f"Lấy ra nút có LB = {node.lb} >= UB = {int(ub)} -> TỈA (bỏ nút này, "
                                 "duyệt tiếp vì với w > 1 OPEN không xếp theo LB)")
                    steps.append("")
                continue
            # A* chuẩn (w = 1): f = LB nên nút lấy ra có LB nhỏ nhất trong OPEN
            # -> mọi nút còn lại đều có LB >= UB -> lời giải UB là tối ưu.
            if max_trace_steps > 0:
                steps.append(f"Bước cuối: nút tốt nhất trong OPEN có LB = {node.lb} >= UB = {int(ub)} "
                             "-> không nhánh nào tốt hơn UB -> lời giải UB là tối ưu. DỪNG.")
            return finish("Lời giải tốt nhất hiện có (cận trên UB) đã là tối ưu (được A* chứng minh)",
                          incumbent, True, int(ub))

        closed.add(key)
        res.nodes_expanded += 1

        # Kiểm tra giới hạn tài nguyên
        if res.nodes_expanded % 500 == 0:
            elapsed = time.perf_counter() - t0
            res.trace.append((res.nodes_expanded, int(f)))
            if progress:
                progress({"expanded": res.nodes_expanded, "open": len(open_heap),
                          "f": f, "ub": ub, "time": elapsed})
            stop_reason = None
            if should_stop and should_stop():
                stop_reason = "Người dùng dừng"
            elif elapsed > time_limit:
                stop_reason = f"Hết thời gian ({time_limit:g}s)"
            if stop_reason:
                return _fallback(inst, res, open_heap, node, incumbent, root, finish, stop_reason)
        if res.nodes_expanded >= max_nodes:
            return _fallback(inst, res, open_heap, node, incumbent, root, finish,
                             f"Vượt giới hạn {max_nodes} nút")

        # Mở rộng nút
        cs = conflict_set(inst, node)
        tracing = res.nodes_expanded <= max_trace_steps
        if tracing:
            c_star = min(s + p for _, _, _, s, p in cs)
            steps.append(f"Bước {res.nodes_expanded}: lấy khỏi OPEN nút có f nhỏ nhất (f = {f:g}), "
                         "đưa vào CLOSED")
            steps.append("  " + describe_node(node, n_ops))
            steps.append(f"  Tập xung đột Giffler-Thompson: máy M{cs[0][2]}, thời điểm xong sớm nhất "
                         f"C* = {c_star} -> {len(cs)} lựa chọn: "
                         + ", ".join(f"O({j},{k})" for j, k, _, _, _ in cs))
        for j, k, m, s, p in cs:
            child = make_child(node, j, k, m, s, p)
            child.lb = lower_bound(inst, child, heuristic)
            what = f"xếp O({j},{k}) lên M{m} [{s}-{s + p}]"
            if child.lb >= ub:  # tỉa nhánh bằng cận trên
                res.nodes_pruned += 1
                if tracing:
                    steps.append(f"    -> {what}: LB = {child.lb} >= UB = {int(ub)} -> TỈA (bỏ nhánh)")
                continue
            if child.key() in closed:
                res.duplicates += 1
                if tracing:
                    steps.append(f"    -> {what}: trạng thái đã có trong CLOSED -> bỏ qua")
                continue
            child.f = child.g + weight * (child.lb - child.g)
            # Nút con là lời giải đầy đủ -> cập nhật cận trên
            if child.depth == n_ops and use_upper_bound and child.g < ub:
                ub, incumbent = child.g, child
            heapq.heappush(open_heap, (child.f, -child.depth, next(counter), child))
            res.nodes_generated += 1
            if tracing:
                steps.append(f"    -> {what}: g = {child.g}, h = {child.lb - child.g}, "
                             f"f = {child.f:g} -> thêm vào OPEN")
        if len(open_heap) > res.max_open:
            res.max_open = len(open_heap)
        if tracing:
            steps.append(f"  Sau bước này: |OPEN| = {len(open_heap)}, |CLOSED| = {len(closed)}")
            steps.append("")
            if res.nodes_expanded == max_trace_steps:
                steps.append(f"... (chỉ ghi {max_trace_steps} bước đầu; thuật toán vẫn chạy tiếp) ...")
                steps.append("")

    # OPEN rỗng: mọi nhánh còn lại đều bị tỉa vì LB >= UB (tỉa này chính xác với mọi w)
    # -> lời giải tốt nhất (incumbent) là tối ưu.
    if max_trace_steps > 0:
        steps.append("Bước cuối: OPEN rỗng - mọi nhánh còn lại đều bị tỉa vì không thể tốt hơn UB -> DỪNG. "
                     f"Lời giải tốt nhất: Cmax = {incumbent.g if incumbent else '-'}.")
    if incumbent is not None:
        return finish("Đã duyệt hết không gian: lời giải tốt nhất là tối ưu",
                      incumbent, True, int(ub))
    return finish("Không tìm được lời giải", None, False, root.lb)


def _fallback(inst, res, open_heap, current, incumbent, root, finish, reason) -> AStarResult:
    """Khi hết giới hạn: hoàn thiện nút tốt nhất bằng tham lam, so với incumbent."""
    best_partial = current
    proven_lb = min([current.lb] + [n.lb for _, _, _, n in open_heap])
    candidate = complete_greedily(inst, best_partial)
    if res.steps:
        res.steps.append(f"DỪNG: {reason}. Hoàn thiện nút tốt nhất bằng tham lam -> Cmax = {candidate.g}; "
                         f"cận dưới chứng minh được = {proven_lb}.")
    best = candidate
    if incumbent is not None and incumbent.g <= candidate.g:
        best = incumbent
    # Khi tắt UB, lời giải đầy đủ không được ghi làm incumbent mà vẫn nằm trong OPEN -> xét cả chúng
    n_ops = inst.n_operations
    for _, _, _, n in open_heap:
        if n.depth == n_ops and n.g < best.g:
            best = n
    optimal = best.g <= proven_lb
    return finish(f"{reason} - trả về lời giải tốt nhất tìm được (chưa chứng minh tối ưu)"
                  if not optimal else f"{reason} - nhưng lời giải đạt cận dưới nên tối ưu",
                  best, optimal, proven_lb)
