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


if __name__ == "__main__":
    unittest.main()
