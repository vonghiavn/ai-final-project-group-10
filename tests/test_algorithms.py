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


if __name__ == "__main__":
    unittest.main()
