"""
Giao diện đồ họa (Tkinter + matplotlib) cho đồ án:
    "Ứng dụng thuật toán A* và Crow Search Algorithm cho bài toán lập lịch"

Các tab:
    1. Dữ liệu      : chọn ví dụ có sẵn / sinh ngẫu nhiên / mở - lưu file / sửa trực tiếp
    2. A*           : chạy A*, xem thống kê và biểu đồ Gantt
    3. CSA          : chạy CSA, xem Gantt + đường hội tụ
    4. So sánh      : chạy cả hai trên 1 hoặc nhiều bộ dữ liệu, bảng + biểu đồ
    5. Giới thiệu   : tóm tắt bài toán và thuật toán

Các thuật toán chạy trong luồng (thread) riêng để giao diện không bị treo.
"""

from __future__ import annotations

import ctypes 
import logging
import queue
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import warnings
from tkinter import filedialog, messagebox, ttk

import matplotlib
from cycler import cycler

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from scheduling.astar import HEURISTICS, solve_astar  # noqa: E402
from scheduling.compare import AStarConfig, CSV_COLUMNS, compare_one, save_csv  # noqa: E402
from scheduling.csa import CSAParams, solve_csa  # noqa: E402
from scheduling.instances import (PRESETS, benchmark_set, get_preset, instance_to_text,  # noqa: E402
                                  load_instance, parse_instance, random_instance, save_instance)
from scheduling.problem import Instance, validate_schedule  # noqa: E402
from scheduling.visualize import (plot_compare_bars, plot_convergence, plot_gantt,  # noqa: E402
                                  plot_heuristic_bars)

# ------------------------------------------------------------------ Bảng màu / font (CHỈ phần trình bày)
# Tông navy - xanh dương - trắng - xanh ngọc. Đổi giá trị ở đây là đổi màu toàn bộ giao diện.
THEME = {
    "navy": "#0F2747", "navy2": "#1B3A63", "blue": "#2563EB", "blue_dark": "#1D4ED8", "blue_press": "#1E40AF",
    "teal": "#0D9488", "teal_dark": "#0F766E", "teal_press": "#115E59", "teal_soft": "#A7E3DF",
    # Nút xanh ngọc dùng tông đậm để chữ trắng đủ tương phản (5.5:1, đạt chuẩn WCAG AA)
    "teal_btn": "#0F766E", "teal_btn_hover": "#115E59", "teal_btn_press": "#134E4A",
    "bg": "#EEF2F7", "surface": "#FFFFFF", "soft": "#F5F8FC", "border": "#D5DEEA", "field_border": "#C3CFDF",
    "text": "#1E293B", "muted": "#64748B", "tab": "#E1E8F1", "tab_hover": "#EAF0F7",
    "btn": "#EEF3F9", "btn_hover": "#DCE8F5", "btn_press": "#C8DAF0", "select": "#DBEAFE",
    "disabled_bg": "#B4C0D0", "disabled_fg": "#F1F5F9",
    "danger": "#B42318", "danger_bg": "#FEF3F2", "danger_hover": "#FCE4E1", "danger_press": "#F9D7D3", "danger_border": "#F0B8B2",
    "status": "#E4EAF2",
}
UI_FONT = "Segoe UI"

# Biểu đồ trong cửa sổ ứng dụng: chỉ đổi font/màu khung trục cho đồng bộ giao diện, KHÔNG đổi dữ liệu.
# (Chỉ áp dụng trong tiến trình GUI; ảnh kết quả do run_experiments.py xuất ra không bị ảnh hưởng.)
matplotlib.rcParams.update({
    # Liệt kê trực tiếp để matplotlib tự lấy ký tự còn thiếu (▶ ■) từ font sau
    "font.family": [UI_FONT, "Segoe UI Symbol", "DejaVu Sans"],
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": "#94A3B8", "axes.linewidth": 0.8, "axes.labelcolor": "#334155",
    "axes.titlecolor": THEME["navy"], "axes.titleweight": "bold", "axes.titlepad": 8,
    "xtick.color": "#475569", "ytick.color": "#475569", "grid.color": "#E2E8F0",
    "axes.axisbelow": True,  # đường lưới nằm DƯỚI cột / thanh Gantt, không vạch đè lên dữ liệu
    "legend.edgecolor": THEME["border"], "legend.framealpha": 0.95,
    "axes.prop_cycle": cycler(color=[THEME["blue"], THEME["teal"], "#F59E0B", "#7C3AED", "#DB2777", "#64748B"]),
})


logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # bỏ thông báo "Segoe UI Symbol không có bản đậm"
warnings.filterwarnings("ignore", message="Tight layout not applied")  # cửa sổ rất nhỏ: chỉ giữ bố cục cũ


def _enable_crisp_text() -> None:
    """Windows: báo hệ điều hành rằng ứng dụng tự co giãn theo DPI -> chữ SẮC NÉT trên màn hình
    đặt tỉ lệ 125-200% (nếu không, Windows phóng to ảnh cửa sổ khiến chữ bị mờ). Chỉ ảnh hưởng hiển thị."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except (AttributeError, OSError):
            pass


TRACE_STEPS = 200  # số bước A* được ghi diễn giải
TRACE_ITERS = 3  # số vòng CSA được ghi diễn giải

APP_TITLE = "Ứng dụng thuật toán A* (A-Star) và thuật toán tìm kiếm quạ Crow Search Algorithm (CSA) cho bài toán lập lịch (Scheduling Problem)"

INTRO_TEXT = """\
BÀI TOÁN LẬP LỊCH JOB SHOP (JSSP)
  • n công việc (job), m máy. Mỗi job là một chuỗi công đoạn có thứ tự cố định,
    mỗi công đoạn chạy trên 1 máy xác định trong một khoảng thời gian xác định.
  • Ràng buộc: đúng thứ tự công đoạn trong job; mỗi máy chỉ làm 1 việc tại một thời điểm;
    không ngắt quãng.
  • Mục tiêu: cực tiểu makespan Cmax (thời điểm hoàn thành công việc cuối cùng).
  • JSSP là bài toán NP-khó → không gian tìm kiếm bùng nổ theo kích thước.

THUẬT TOÁN A* (tìm kiếm có thông tin, cho lời giải TỐI ƯU)
  • Nút = lịch dang dở. Sinh nút con theo quy tắc Giffler–Thompson (chỉ sinh lịch active).
  • f(n) = g(n) + w·h(n); g = makespan hiện tại, h = LB(n) − g(n), LB là cận dưới theo job và máy.
  • h admissible ⇒ với w = 1, A* đảm bảo tối ưu. w > 1 (Weighted A*): đảm bảo Cmax ≤ w × tối ưu; nhanh hơn ở một số bài nhưng không phải bài nào cũng vậy.
  • Có danh sách CLOSED, tỉa nhánh bằng cận trên (UB), giới hạn số nút / thời gian.
  • Chọn được 4 heuristic (h = 0 / theo job / theo máy / kết hợp) - nút "So sánh 4 heuristic"
    cho thấy heuristic càng sát thì số nút mở rộng càng ít.

THUẬT TOÁN TÌM KIẾM QUẠ - CROW SEARCH ALGORITHM (Askarzadeh, 2016)
  • Mỗi con quạ có vị trí x và bộ nhớ m (chỗ giấu thức ăn tốt nhất).
  • Quạ i bám theo quạ j ngẫu nhiên:
        nếu rand ≥ AP : x_i ← x_i + r·fl·(m_j − x_i)      (khai thác)
        ngược lại    : x_i ← vị trí ngẫu nhiên             (khám phá)
    cập nhật m_i nếu vị trí mới tốt hơn.
  • Mã hóa Random-Key: x ∈ [0,1]^D → sắp xếp → dãy job có lặp → giải mã thành lịch
    (chèn công đoạn vào khe trống sớm nhất).

XEM THUẬT TOÁN CHẠY TỪNG BƯỚC
  • Tab A*: tích "Ghi diễn giải từng bước" → ▶ Chạy A* → cửa sổ diễn giải hiện ra
    (nút lấy khỏi OPEN, tập xung đột, g/h/f của từng nút con, nhánh bị tỉa, OPEN/CLOSED).
  • Tab CSA: tích "Ghi diễn giải các vòng đầu" → ▶ Chạy CSA → xem từng con quạ bám theo ai,
    rand so với AP, Cmax vị trí mới, có cập nhật bộ nhớ không; kèm ví dụ giải mã Random-Key.
  • Nên dùng dữ liệu nhỏ ("Ví dụ 3x3") để dễ theo dõi.

ĐỊNH DẠNG FILE DỮ LIỆU
    dòng 1: <số job> <số máy>
    mỗi dòng sau: các cặp "máy thời_gian" theo thứ tự công đoạn của job (máy đánh số từ 0)
"""
