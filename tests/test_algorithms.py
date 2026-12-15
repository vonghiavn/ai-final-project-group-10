"""
Kiểm thử tự động. Chạy:  python -m unittest discover -s tests -v

Ý tưởng kiểm thử quan trọng nhất: với bài toán NHỎ, liệt kê TOÀN BỘ các dãy công đoạn
(brute-force) để tìm makespan tối ưu thật sự, rồi đối chiếu với A* -> chứng minh A* đúng.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scheduling.astar import solve_astar  # noqa: E402
from scheduling.csa import CSAParams, solve_csa  # noqa: E402
from scheduling.instances import (get_preset, instance_to_text, parse_instance,  # noqa: E402
                                  random_instance)
from scheduling.problem import (Instance, decode_operation_sequence, trivial_lower_bound,  # noqa: E402
                                validate_schedule)


def brute_force_optimum(inst: Instance) -> int:
    """Duyệt mọi hoán vị (có lặp) của dãy job, giải mã có chèn khe -> sinh mọi lịch active."""
    remain = [len(ops) for ops in inst.jobs]
    total = sum(remain)
    best = [float("inf")]
    seq = []

    def gen():  # sinh mọi dãy job có lặp KHÁC NHAU (hoán vị của đa tập)
        if len(seq) == total:
            best[0] = min(best[0], decode_operation_sequence(inst, seq, insertion=True).makespan)
            return
        for j in range(len(remain)):
            if remain[j]:
                remain[j] -= 1
                seq.append(j)
                gen()
                seq.pop()
                remain[j] += 1

    gen()
    return best[0]


class TestProblem(unittest.TestCase):
    def test_decode_valid(self):
        inst = get_preset("ft06 (6x6, tối ưu 55)")
        seq = [j for j in range(6) for _ in range(6)]
        for ins in (True, False):
            s = decode_operation_sequence(inst, seq, ins)
            self.assertEqual(validate_schedule(inst, s), [])

    def test_parse_roundtrip(self):
        inst = random_instance(5, 3, seed=7, full_route=False)
        again = parse_instance(instance_to_text(inst))
        self.assertEqual(inst.jobs, again.jobs)

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            parse_instance("2 2\n0 3 1 2\n")  # thiếu dòng job
        with self.assertRaises(ValueError):
            parse_instance("1 2\n0 3 5 2\n")  # máy 5 không tồn tại
        with self.assertRaises(ValueError):
            parse_instance("1 2\n0 3 1\n")  # lẻ số
        with self.assertRaises(ValueError):
            parse_instance("1 2\n0 0\n")  # thời gian = 0


class TestAStar(unittest.TestCase):
    def test_against_brute_force(self):
        cases = [get_preset("Ví dụ 3x3")] + [random_instance(3, 3, 1, 9, seed=s) for s in range(6)] \
                + [random_instance(4, 2, 1, 9, seed=s) for s in range(4)]
        for inst in cases:
            opt = brute_force_optimum(inst)
            for ub in (True, False):
                r = solve_astar(inst, use_upper_bound=ub)
                self.assertTrue(r.optimal, inst.name)
                self.assertEqual(r.makespan, opt, f"{inst.name} UB={ub}")
                self.assertEqual(validate_schedule(inst, r.schedule), [])

    def test_all_heuristics_admissible(self):
        """Mọi heuristic đều admissible -> đều cho đúng tối ưu; heuristic mạnh mở rộng ít nút hơn h=0."""
        from scheduling.astar import HEURISTICS
        for inst in [get_preset("Ví dụ 3x3"), random_instance(3, 3, 1, 9, seed=2),
                     random_instance(3, 3, 1, 9, seed=5)]:
            opt = brute_force_optimum(inst)
            nodes = {}
            for h in HEURISTICS:
                r = solve_astar(inst, use_upper_bound=False, heuristic=h)
                self.assertTrue(r.optimal, f"{inst.name} {h}")
                self.assertEqual(r.makespan, opt, f"{inst.name} {h}")
                nodes[h] = r.nodes_expanded
            self.assertLessEqual(nodes["combined"], nodes["zero"])

    def test_heuristic_admissible_every_node(self):
        """Kiểm chứng TRỰC TIẾP định nghĩa admissible: tại MỌI nút n trong cây tìm kiếm (bài nhỏ),
        LB(n) <= Cmax tốt nhất có thể đạt được khi hoàn thiện lịch từ n (tính chính xác bằng duyệt hết).
        Đồng thời g(n) <= LB(n), tức h(n) = LB(n) - g(n) >= 0."""
        from scheduling.astar import HEURISTICS, Node, conflict_set, lower_bound, make_child
        for inst in [random_instance(3, 3, 1, 9, seed=s) for s in range(4)] + \
                    [random_instance(4, 3, 1, 9, seed=s) for s in range(2)] + [get_preset("Ví dụ 3x3")]:
            n_ops = inst.n_operations
            memo = {}

            def best_completion(node):
                key = node.key()
                if key not in memo:
                    if node.depth == n_ops:
                        memo[key] = node.g
                    else:
                        memo[key] = min(best_completion(make_child(node, *c)) for c in conflict_set(inst, node))
                return memo[key]

            seen = set()

            def visit(node):
                if node.key() in seen:  # trạng thái trùng: LB chỉ phụ thuộc trạng thái -> không cần xét lại
                    return
                seen.add(node.key())
                best = best_completion(node)
                for h in HEURISTICS:
                    lb = lower_bound(inst, node, h)
                    self.assertLessEqual(lb, best, f"{inst.name} heuristic={h}: LB vượt quá giá trị thật")
                    self.assertGreaterEqual(lb, node.g)
                if node.depth < n_ops:
                    for c in conflict_set(inst, node):
                        visit(make_child(node, *c))

            root = Node(tuple([0] * inst.n_jobs), tuple([0] * inst.n_jobs), tuple([0] * inst.n_machines),
                        0, 0, None, None)
            visit(root)
            self.assertEqual(best_completion(root), brute_force_optimum(inst))

    def test_reported_makespan_matches_schedule(self):
        """Cmax báo ra = Cmax tính lại từ lịch, lịch hợp lệ (cả A* lẫn CSA, kể cả khi A* hết giới hạn)."""
        for inst in [get_preset("ft06 (6x6, tối ưu 55)"), random_instance(10, 10, 1, 20, seed=1)]:
            for r in (solve_astar(inst), solve_astar(inst, max_nodes=500), solve_astar(inst, weight=1.5)):
                self.assertEqual(r.makespan, r.schedule.makespan)
                self.assertEqual(validate_schedule(inst, r.schedule), [])
                self.assertLessEqual(r.lower_bound, r.makespan)
            c = solve_csa(inst, CSAParams(n_crows=10, max_iter=20, seed=3))
            self.assertEqual(c.makespan, c.schedule.makespan)
            self.assertEqual(validate_schedule(inst, c.schedule), [])
        # Hết giới hạn nút -> phải báo CHƯA chứng minh tối ưu (trừ khi lời giải chạm cận dưới)
        r = solve_astar(random_instance(10, 10, 1, 20, seed=1), max_nodes=500)
        self.assertFalse(r.optimal)
        self.assertIn("chưa chứng minh tối ưu", r.status)

    def test_trace_steps(self):
        inst = get_preset("Ví dụ 3x3")
        plain = solve_astar(inst)
        traced = solve_astar(inst, max_trace_steps=5)
        self.assertEqual(plain.steps, [])
        self.assertTrue(any(s.startswith("Bước 1:") for s in traced.steps))
        self.assertTrue(any("DỪNG" in s for s in traced.steps))
        self.assertEqual(plain.makespan, traced.makespan)  # ghi diễn giải không đổi kết quả

    def test_ft06_known_optimum(self):
        r = solve_astar(get_preset("ft06 (6x6, tối ưu 55)"))
        self.assertTrue(r.optimal)
        self.assertEqual(r.makespan, 55)

    def test_weighted_bound(self):
        inst = random_instance(6, 4, 1, 20, seed=11)
        opt = solve_astar(inst).makespan
        for w in (1.2, 1.5, 2.0):
            r = solve_astar(inst, weight=w)
            self.assertLessEqual(r.makespan, w * opt + 1e-9)
            self.assertGreaterEqual(r.makespan, opt)
            self.assertLessEqual(r.lower_bound, opt)

    def test_weighted_bound_many_instances(self):
        """Weighted A* (w > 1): Cmax <= w * tối ưu, cận dưới báo ra không vượt quá tối ưu,
        và nếu báo 'tối ưu' thì phải đúng là tối ưu (kiểm tra nhánh LB >= UB khi w > 1)."""
        for nj, nm in [(4, 3), (5, 4), (6, 3)]:
            for s in range(15):
                inst = random_instance(nj, nm, 1, 10, seed=s)
                opt = solve_astar(inst).makespan
                for w in (1.3, 1.5, 2.0):
                    r = solve_astar(inst, weight=w)
                    self.assertLessEqual(r.makespan, w * opt + 1e-9, f"{inst.name} w={w}")
                    self.assertLessEqual(r.lower_bound, opt, f"{inst.name} w={w}")
                    if r.optimal:
                        self.assertEqual(r.makespan, opt, f"{inst.name} w={w}")

    def test_node_limit_returns_valid(self):
        inst = random_instance(10, 10, 1, 20, seed=1)
        r = solve_astar(inst, max_nodes=2000)
        self.assertIsNotNone(r.schedule)
        self.assertEqual(validate_schedule(inst, r.schedule), [])
        self.assertLessEqual(r.lower_bound, r.makespan)
        self.assertGreaterEqual(r.lower_bound, trivial_lower_bound(inst))


class TestCSA(unittest.TestCase):
    def test_valid_and_reproducible(self):
        inst = random_instance(6, 5, seed=2)
        p = CSAParams(n_crows=10, max_iter=30, seed=42)
        a, b = solve_csa(inst, p), solve_csa(inst, p)
        self.assertEqual(validate_schedule(inst, a.schedule), [])
        self.assertEqual(a.makespan, b.makespan)
        self.assertEqual(a.makespan, a.history_best[-1])
        # Đường hội tụ không tăng (bộ nhớ chỉ được thay bằng lời giải tốt hơn)
        self.assertTrue(all(x >= y for x, y in zip(a.history_best, a.history_best[1:])))

    def test_trace_does_not_change_result(self):
        inst = random_instance(5, 4, seed=4)
        a = solve_csa(inst, CSAParams(n_crows=8, max_iter=25, seed=3))
        b = solve_csa(inst, CSAParams(n_crows=8, max_iter=25, seed=3, trace_iters=2))
        self.assertEqual(a.history_best, b.history_best)
        self.assertEqual(a.steps, [])
        self.assertTrue(any(s.startswith("VÒNG LẶP 2") for s in b.steps))
        self.assertFalse(any(s.startswith("VÒNG LẶP 3") for s in b.steps))

    def test_not_better_than_optimum(self):
        inst = get_preset("ft06 (6x6, tối ưu 55)")
        r = solve_csa(inst, CSAParams(max_iter=100, seed=0))
        self.assertGreaterEqual(r.makespan, 55)

    def test_invalid_params(self):
        for bad in (CSAParams(n_crows=1), CSAParams(ap=1.5), CSAParams(fl=0), CSAParams(max_iter=0)):
            with self.assertRaises(ValueError):
                bad.validate()


if __name__ == "__main__":
    unittest.main()
