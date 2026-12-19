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
import math
import queue
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import warnings
from dataclasses import replace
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
from scheduling.problem import Instance, trivial_lower_bound, validate_schedule  # noqa: E402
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
NOT_PRESET = "(đang dùng dữ liệu khác)"  # hiện ở ô "Ví dụ có sẵn" khi dữ liệu không phải ví dụ có sẵn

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
  • Hai điều chỉnh của nhóm so với bài gốc:
      (a) r là VECTOR ngẫu nhiên trong [0,1]^D (mỗi chiều một số riêng), bài gốc r là một số;
      (b) vị trí mới được kẹp (clip) về [0,1] để luôn là random-key hợp lệ,
          bài gốc giữ nguyên vị trí cũ nếu vị trí mới ra ngoài miền.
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


class App(tk.Tk):
    def __init__(self) -> None:
        _enable_crisp_text()  # phải gọi TRƯỚC khi tạo cửa sổ Tk
        super().__init__()
        self.title(APP_TITLE)
        # Hệ số co giãn theo DPI: mọi kích thước tính bằng pixel đều nhân với hệ số này (qua self._px)
        self._scale = max(1.0, self.winfo_fpixels("1i") / 96.0)
        px = self._px
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(px(1280), sw - px(40))}x{min(px(820), sh - px(80))}+{px(10)}+{px(10)}")
        self.minsize(min(px(1000), sw - px(40)), min(px(640), sh - px(80)))
        try:
            self.state("zoomed")  # Windows: mở toàn màn hình
        except tk.TclError:
            pass

        self.instance: Instance = get_preset("ft06 (6x6, tối ưu 55)")
        self.astar_result = None
        self.csa_result = None
        self.compare_rows: list = []

        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._busy = False
        # CHỐNG TREO GIAO DIỆN: thuật toán chạy ở luồng nền nhưng vẫn dùng chung khóa GIL của Python
        # với luồng giao diện. Mặc định Python chỉ đổi lượt mỗi 5 ms; đo thực tế khi A* chạy bài 20x10
        # giao diện bị đứng 12-14 giây. Giảm xuống 0.5 ms + cho thuật toán chủ động nhường (xem
        # _should_stop) thì giao diện phản hồi bình thường (trễ ~0.1 s), thuật toán chậm đi không đáng kể.
        sys.setswitchinterval(0.0005)
        self._last_yield = 0.0

        self._build_style()
        self._build_header()
        # Thanh trạng thái phải pack TRƯỚC Notebook: Notebook có expand=True sẽ chiếm hết chỗ,
        # nếu pack sau thì thanh trạng thái bị che mất khi cửa sổ nhỏ.
        self.status = tk.StringVar(value="Sẵn sàng.")
        self._build_status_bar()
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=px(12), pady=(px(8), px(6)))
        self._build_tab_data()
        self._build_tab_astar()
        self._build_tab_csa()
        self._build_tab_compare()
        self._build_tab_intro()

        self._load_instance(self.instance)
        self.after(100, self._poll_queue)

    # ------------------------------------------------------------------ UI chung
    def _px(self, n: float) -> int:
        """Đổi kích thước thiết kế (pixel ở 100%) sang pixel thật theo DPI màn hình."""
        return int(round(n * self._scale))

    def _build_style(self) -> None:
        T, px = THEME, self._px
        self.configure(background=T["bg"])
        families = set(tkfont.families(self))
        self._mono = "Cascadia Mono" if "Cascadia Mono" in families else "Consolas"
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
            try:
                tkfont.nametofont(name, root=self).configure(family=UI_FONT, size=10)
            except tk.TclError:
                pass
        # Danh sách thả xuống của Combobox (là widget tk thường, phải đặt qua option database)
        self.option_add("*TCombobox*Listbox.background", T["surface"])
        self.option_add("*TCombobox*Listbox.foreground", T["text"])
        self.option_add("*TCombobox*Listbox.selectBackground", T["select"])
        self.option_add("*TCombobox*Listbox.selectForeground", T["navy"])
        self.option_add("*TCombobox*Listbox.font", (UI_FONT, 10))

        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass
        st.configure(".", background=T["surface"], foreground=T["text"], font=(UI_FONT, 10),
                     bordercolor=T["border"], lightcolor=T["surface"], darkcolor=T["surface"],
                     troughcolor=T["soft"], focuscolor=T["teal"], selectbackground=T["select"],
                     selectforeground=T["navy"], insertcolor=T["navy"])
        # --- Khung / nhãn
        st.configure("TFrame", background=T["surface"])
        st.configure("Card.TFrame", background=T["surface"], bordercolor=T["border"], relief="solid",
                     borderwidth=1)
        st.configure("TLabel", background=T["surface"], foreground=T["text"])
        st.configure("Sub.TLabel", font=(UI_FONT, 9), foreground=T["muted"])
        st.configure("Section.TLabel", font=(UI_FONT, 10, "bold"), foreground=T["navy"])
        st.configure("Info.TLabel", font=(UI_FONT, 10), foreground=T["navy2"])
        st.configure("TLabelframe", background=T["surface"], bordercolor=T["border"], relief="solid",
                     borderwidth=1, padding=(px(8), px(4), px(8), px(6)))
        st.configure("TLabelframe.Label", background=T["surface"], foreground=T["navy"],
                     font=(UI_FONT, 10, "bold"))
        # --- Tab
        st.configure("TNotebook", background=T["bg"], borderwidth=0, bordercolor=T["border"],
                     lightcolor=T["surface"], darkcolor=T["border"], tabmargins=(0, 0, 0, 0))
        st.configure("TNotebook.Tab", background=T["tab"], foreground="#475569", font=(UI_FONT, 10),
                     padding=(px(16), px(6)), bordercolor=T["border"], lightcolor=T["tab"], darkcolor=T["tab"])
        st.map("TNotebook.Tab",
               background=[("selected", T["surface"]), ("active", T["tab_hover"])],
               foreground=[("selected", T["navy"]), ("active", T["navy"])],
               lightcolor=[("selected", T["teal"])],
               font=[("selected", (UI_FONT, 10, "bold"))])

        # --- Nút bấm: mặc định (nhạt), Run (xanh dương), Accent (xanh ngọc), Stop (viền đỏ nhạt)
        def button(name, bg, fg, hover, press, border, bold=False):
            st.configure(name, background=bg, foreground=fg, bordercolor=border, lightcolor=bg, darkcolor=bg,
                         focuscolor=fg, focusthickness=0, relief="flat", anchor="center",
                         padding=(px(12), px(6)), font=(UI_FONT, 10, "bold" if bold else "normal"))
            st.map(name,
                   background=[("disabled", T["disabled_bg"]), ("pressed", press), ("active", hover)],
                   foreground=[("disabled", T["disabled_fg"])],
                   lightcolor=[("disabled", T["disabled_bg"]), ("pressed", press), ("active", hover)],
                   darkcolor=[("disabled", T["disabled_bg"]), ("pressed", press), ("active", hover)],
                   bordercolor=[("disabled", T["disabled_bg"]), ("focus", T["teal"])])

        button("TButton", T["btn"], T["navy"], T["btn_hover"], T["btn_press"], T["field_border"])
        button("Run.TButton", T["blue"], "white", T["blue_dark"], T["blue_press"], T["blue"], bold=True)
        button("Accent.TButton", T["teal_btn"], "white", T["teal_btn_hover"], T["teal_btn_press"], T["teal_btn"],
               bold=True)
        button("Stop.TButton", T["danger_bg"], T["danger"], T["danger_hover"], T["danger_press"],
               T["danger_border"], bold=True)
        # --- Ô nhập
        for name in ("TEntry", "TCombobox"):
            st.configure(name, fieldbackground="white", foreground=T["text"], bordercolor=T["field_border"],
                         lightcolor="white", darkcolor="white", padding=(px(6), px(3)), insertcolor=T["navy"],
                         arrowcolor=T["navy"], background=T["btn"])
            st.map(name, bordercolor=[("focus", T["teal"])], lightcolor=[("focus", T["teal"])],
                   fieldbackground=[("readonly", "white"), ("disabled", T["soft"])],
                   selectbackground=[("readonly", "white")], selectforeground=[("readonly", T["text"])],
                   background=[("active", T["btn_hover"])])
        for name in ("TCheckbutton", "TRadiobutton"):
            st.configure(name, background=T["surface"], foreground=T["text"], indicatorbackground="white",
                         indicatorforeground="white", upperbordercolor="#94A3B8", lowerbordercolor="#94A3B8",
                         indicatormargin=(0, 0, px(6), 0), focuscolor=T["surface"], padding=(px(2), px(3)))
            st.map(name, background=[("active", T["surface"])],
                   indicatorbackground=[("selected", T["teal"]), ("active", T["soft"])],
                   upperbordercolor=[("selected", T["teal"]), ("active", T["teal"])],
                   lowerbordercolor=[("selected", T["teal"]), ("active", T["teal"])])
        # --- Bảng
        st.configure("Treeview", background=T["surface"], fieldbackground=T["surface"], foreground=T["text"],
                     rowheight=px(25), font=(UI_FONT, 10), bordercolor=T["border"],
                     lightcolor=T["border"], darkcolor=T["border"], borderwidth=1)
        st.map("Treeview", background=[("selected", T["select"])], foreground=[("selected", T["navy"])])
        st.configure("Treeview.Heading", background=T["navy"], foreground="white", font=(UI_FONT, 10, "bold"),
                     relief="flat", padding=(px(6), px(5)), bordercolor=T["navy2"],
                     lightcolor=T["navy"], darkcolor=T["navy"])
        st.map("Treeview.Heading", background=[("active", T["navy2"])],
               lightcolor=[("active", T["navy2"])], darkcolor=[("active", T["navy2"])])
        # --- Thanh tiến trình, thanh cuộn
        st.configure("Horizontal.TProgressbar", background=T["teal"], troughcolor="#E2E8F0",
                     bordercolor="#E2E8F0", lightcolor=T["teal"], darkcolor=T["teal"], thickness=px(10))
        st.configure("TScrollbar", background=T["btn"], troughcolor=T["soft"], bordercolor=T["border"],
                     lightcolor=T["btn"], darkcolor=T["btn"], arrowcolor=T["navy"], gripcount=0)
        st.map("TScrollbar", background=[("active", T["btn_hover"])])

    def _build_header(self) -> None:
        T, px = THEME, self._px
        bar = tk.Frame(self, bg=T["navy"])
        bar.pack(fill="x")
        inner = tk.Frame(bar, bg=T["navy"])
        inner.pack(fill="x", padx=px(18), pady=(px(8), px(7)))
        tk.Frame(inner, bg=T["teal"], width=px(5)).pack(side="left", fill="y", padx=(0, px(12)))
        texts = tk.Frame(inner, bg=T["navy"])
        texts.pack(side="left", fill="x", expand=True)
        title = tk.Label(texts, text=APP_TITLE, bg=T["navy"], fg="white", font=(UI_FONT, 14, "bold"),
                         justify="left", anchor="w")
        title.pack(fill="x")
        self._autowrap(title)  # tiêu đề dài: tự xuống dòng thay vì bị cắt
        self.inst_label = tk.StringVar()
        tk.Label(texts, textvariable=self.inst_label, bg=T["navy"], fg=T["teal_soft"], font=(UI_FONT, 10),
                 anchor="w").pack(fill="x", pady=(px(2), 0))
        tk.Frame(self, bg=T["teal"], height=px(3)).pack(fill="x")

    def _build_status_bar(self) -> None:
        T, px = THEME, self._px
        sb = tk.Frame(self, bg=T["status"])
        sb.pack(fill="x", side="bottom")
        tk.Frame(sb, bg=T["border"], height=1).pack(fill="x", side="top")
        self._status_dot = tk.Label(sb, text="●", bg=T["status"], fg=T["teal"], font=(UI_FONT, 10))
        self._status_dot.pack(side="left", padx=(px(12), px(4)), pady=px(3))
        tk.Label(sb, textvariable=self.status, bg=T["status"], fg="#334155", font=(UI_FONT, 9),
                 anchor="w").pack(side="left", fill="x", expand=True)

    @staticmethod
    def _autowrap(label, margin: int = 4) -> None:
        """Nhãn tự xuống dòng theo bề rộng hiện có (không đổi nội dung chữ)."""
        label.bind("<Configure>", lambda e: label.configure(wraplength=max(e.width - margin, 100)))

    def _style_text(self, txt: tk.Text) -> None:
        """Kiểu chung cho các ô văn bản: nền trắng, viền mảnh, viền xanh ngọc khi đang gõ."""
        T, px = THEME, self._px
        txt.configure(background="white", foreground=T["text"], relief="flat", borderwidth=0,
                      highlightthickness=1, highlightbackground=T["border"], highlightcolor=T["teal"],
                      insertbackground=T["navy"], selectbackground="#BFDBFE", selectforeground=T["navy"],
                      padx=px(8), pady=px(6))

    @staticmethod
    def _style_toolbar(tb) -> None:
        """Thanh công cụ của matplotlib (phóng to, lưu hình...): nền trắng cho đồng bộ."""
        tb.configure(background=THEME["surface"])
        for w in tb.winfo_children():
            for opt, val in (("background", THEME["surface"]), ("activebackground", THEME["btn_hover"]),
                             ("selectcolor", THEME["select"]), ("foreground", THEME["muted"])):
                try:
                    w.configure(**{opt: val})
                except tk.TclError:
                    pass

    def _entry(self, parent, label: str, var: tk.Variable, row: int, width: int = 10, tip: str = "") -> None:
        px = self._px
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=px(4), pady=px(3))
        ttk.Entry(parent, textvariable=var, width=width).grid(row=row, column=1, sticky="w", padx=px(4),
                                                             pady=px(3))
        if tip:
            ttk.Label(parent, text=tip, style="Sub.TLabel").grid(row=row, column=2, sticky="w")

    def _make_figure(self, parent, nrows: int = 1, height_ratios=None):
        fig = Figure(figsize=(7, 4), dpi=100)
        if nrows == 1:
            axes = [fig.add_subplot(111)]
        else:
            gs = fig.add_gridspec(nrows, 1, height_ratios=height_ratios)
            axes = [fig.add_subplot(gs[i]) for i in range(nrows)]
        canvas = FigureCanvasTkAgg(fig, master=parent)
        toolbar = NavigationToolbar2Tk(canvas, parent, pack_toolbar=False)
        toolbar.update()
        self._style_toolbar(toolbar)
        toolbar.pack(side="bottom", fill="x")
        canvas.get_tk_widget().configure(highlightthickness=0)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self._auto_relayout(fig, canvas)
        return fig, axes, canvas

    def _auto_relayout(self, fig, canvas) -> None:
        """Khi đổi cỡ cửa sổ: căn lại lề biểu đồ (tight_layout) để nhãn trục / tiêu đề không bị cắt.
        Chỉ vẽ lại phần trình bày, dữ liệu biểu đồ giữ nguyên."""
        pending = {"id": None}

        def relayout():
            pending["id"] = None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # cửa sổ quá nhỏ: giữ bố cục cũ, không báo lỗi
                fig.tight_layout()
            canvas.draw_idle()

        def on_resize(_event):
            if pending["id"] is not None:
                self.after_cancel(pending["id"])
            pending["id"] = self.after(150, relayout)  # đợi kéo xong mới căn, tránh vẽ lại liên tục

        canvas.get_tk_widget().bind("<Configure>", on_resize, add="+")

    # ------------------------------------------------------------------ Tab 1: Dữ liệu
    def _build_tab_data(self) -> None:
        px = self._px
        tab = ttk.Frame(self.nb, padding=px(4))
        self.nb.add(tab, text=" 1. Dữ liệu ")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y", padx=px(8), pady=px(8))

        g1 = ttk.LabelFrame(left, text="Ví dụ có sẵn")
        g1.pack(fill="x", pady=(0, px(8)))
        self.preset_var = tk.StringVar(value="ft06 (6x6, tối ưu 55)")
        ttk.Combobox(g1, textvariable=self.preset_var, values=list(PRESETS), state="readonly",
                     width=28).pack(padx=px(6), pady=px(4), fill="x")
        ttk.Button(g1, text="Nạp ví dụ", style="Accent.TButton", command=self._on_load_preset).pack(
            padx=px(6), pady=(px(2), px(6)), fill="x")

        g2 = ttk.LabelFrame(left, text="Sinh dữ liệu ngẫu nhiên")
        g2.pack(fill="x", pady=(0, px(8)))
        self.rand_n = tk.StringVar(value="10")
        self.rand_m = tk.StringVar(value="5")
        self.rand_pmin = tk.StringVar(value="1")
        self.rand_pmax = tk.StringVar(value="20")
        self.rand_seed = tk.StringVar(value="1")
        self.rand_full = tk.BooleanVar(value=True)
        self._entry(g2, "Số công việc (n)", self.rand_n, 0, 6)
        self._entry(g2, "Số máy (m)", self.rand_m, 1, 6)
        self._entry(g2, "Thời gian min", self.rand_pmin, 2, 6)
        self._entry(g2, "Thời gian max", self.rand_pmax, 3, 6)
        self._entry(g2, "Seed (trống = ngẫu nhiên)", self.rand_seed, 4, 6)
        ttk.Checkbutton(g2, text="Mỗi job qua đủ m máy (JSSP chuẩn)", variable=self.rand_full).grid(
            row=5, column=0, columnspan=3, sticky="w", padx=px(4))
        ttk.Button(g2, text="Sinh ngẫu nhiên", style="Accent.TButton", command=self._on_random).grid(
            row=6, column=0, columnspan=3, sticky="ew", padx=px(6), pady=px(6))

        g3 = ttk.LabelFrame(left, text="Tệp dữ liệu / chỉnh sửa")
        g3.pack(fill="x")
        ttk.Button(g3, text="Mở file...", command=self._on_open).pack(fill="x", padx=px(6), pady=px(3))
        ttk.Button(g3, text="Lưu file...", command=self._on_save).pack(fill="x", padx=px(6), pady=px(3))
        ttk.Button(g3, text="Áp dụng dữ liệu đã sửa ➜", style="Accent.TButton", command=self._on_apply_text).pack(
            fill="x", padx=px(6), pady=(px(3), px(6)))

        right = ttk.Frame(tab)
        right.pack(side="left", fill="both", expand=True, padx=px(8), pady=px(8))
        guide = ttk.LabelFrame(right, text="Hướng dẫn sử dụng")
        guide.pack(fill="x", pady=(0, px(10)))
        guide_label = ttk.Label(guide, justify="left", text=(
            "Bước 1. Chọn dữ liệu ở cột trái (ví dụ có sẵn / sinh ngẫu nhiên / mở file / sửa trực tiếp).\n"
            "Bước 2. Tab '2. Thuật toán A*'  → đặt tham số → bấm ▶ Chạy A*  (lời giải tối ưu, chậm khi bài lớn).\n"
            "Bước 3. Tab '3. Thuật toán CSA' → đặt tham số → bấm ▶ Chạy CSA (nhanh, gần tối ưu).\n"
            "Bước 4. Tab '4. So sánh' → chạy cả hai thuật toán trên 1 hoặc nhiều bộ dữ liệu, xem bảng + biểu đồ.\n"
            "Mỗi lúc chỉ chạy được 1 tác vụ; trạng thái hiện ở thanh dưới cùng cửa sổ."))
        guide_label.pack(anchor="w", fill="x", padx=px(8), pady=px(4))
        self._autowrap(guide_label)
        ttk.Label(right, text="Dữ liệu dạng văn bản (có thể sửa trực tiếp, rồi bấm 'Áp dụng'):",
                  style="Section.TLabel").pack(anchor="w", pady=(0, px(4)))
        self.data_text = tk.Text(right, height=12, font=(self._mono, 10), undo=True)
        self._style_text(self.data_text)
        self.data_text.pack(fill="x")
        ttk.Label(right, text="Bảng công việc (Máy(thời gian) theo thứ tự công đoạn):",
                  style="Section.TLabel").pack(anchor="w", pady=(px(12), px(4)))
        # Dòng thông tin pack TRƯỚC bảng (side=bottom) để luôn được giữ chỗ, không bị bảng che khi cửa sổ thấp
        self.data_info = tk.StringVar()
        info = ttk.Label(right, textvariable=self.data_info, style="Info.TLabel")
        info.pack(side="bottom", anchor="w", fill="x", pady=(px(6), 0))
        self._autowrap(info)
        cols = ("job", "route", "total")
        self.data_tree = ttk.Treeview(right, columns=cols, show="headings", height=12)
        for c, t, w in [("job", "Công việc", 80), ("route", "Lộ trình công đoạn", 700), ("total", "Tổng TG", 80)]:
            anchor = "w" if c == "route" else "center"  # tiêu đề cột căn cùng phía với nội dung
            self.data_tree.heading(c, text=t, anchor=anchor)
            self.data_tree.column(c, width=px(w), anchor=anchor)
        self.data_tree.tag_configure("odd", background=THEME["soft"])
        self.data_tree.pack(fill="both", expand=True)

    def _load_instance(self, inst: Instance) -> None:
        self.instance = inst
        self.astar_result = None
        self.csa_result = None
        self.data_text.delete("1.0", "end")
        self.data_text.insert("1.0", instance_to_text(inst))
        self.data_tree.delete(*self.data_tree.get_children())
        for j, ops in enumerate(inst.jobs):
            route = "  →  ".join(f"M{m}({p})" for m, p in ops)
            self.data_tree.insert("", "end", values=(f"J{j}", route, inst.remaining[j][0]),
                                  tags=("odd",) if j % 2 else ())  # sọc xen kẽ cho dễ đọc
        loads = inst.machine_loads()
        lb = trivial_lower_bound(inst)
        longest_job = max(rem[0] for rem in inst.remaining)
        self.data_info.set(f"LB đơn giản = max(job dài nhất = {longest_job}, máy bận nhất = {max(loads)}) = {lb}"
                           "   |   Tải từng máy: " + ", ".join(f"M{m}={l}" for m, l in enumerate(loads)))
        self.inst_label.set(f"Dữ liệu hiện tại: {inst.name}: {inst.n_jobs} công việc x {inst.n_machines} máy, "
                            f"{inst.n_operations} công đoạn, LB đơn giản = {lb}")
        # Ô "Ví dụ có sẵn" luôn khớp với dữ liệu đang dùng (sinh ngẫu nhiên / mở file / sửa tay -> không phải ví dụ)
        self.preset_var.set(inst.name if inst.name in PRESETS else NOT_PRESET)
        if hasattr(self, "astar_fig"):
            self._draw_astar()
            self._draw_csa()

    def _data_locked(self) -> bool:
        """Không cho đổi dữ liệu khi thuật toán đang chạy nền: nếu đổi, kết quả của dữ liệu CŨ
        sẽ bị hiển thị (Gantt, Cmax) trên dữ liệu MỚI -> sai."""
        if self._busy:
            messagebox.showwarning("Đang bận", "Thuật toán đang chạy trên dữ liệu hiện tại.\n"
                                   "Hãy chờ chạy xong hoặc bấm ■ Dừng rồi mới đổi dữ liệu.")
            return True
        return False

    def _on_load_preset(self) -> None:
        if self._data_locked():
            return
        if self.preset_var.get() not in PRESETS:
            messagebox.showinfo("Chọn ví dụ", "Hãy chọn một ví dụ trong danh sách rồi bấm 'Nạp ví dụ'.")
            return
        self._load_instance(get_preset(self.preset_var.get()))
        self.status.set(f"Đã nạp ví dụ: {self.instance.name}")

    def _on_random(self) -> None:
        if self._data_locked():
            return
        try:
            seed = self.rand_seed.get().strip()
            inst = random_instance(int(self.rand_n.get()), int(self.rand_m.get()),
                                   int(self.rand_pmin.get()), int(self.rand_pmax.get()),
                                   int(seed) if seed else None, self.rand_full.get())
        except ValueError as e:
            messagebox.showerror("Lỗi dữ liệu", f"Tham số không hợp lệ:\n{e}")
            return
        self._load_instance(inst)
        self.status.set(f"Đã sinh: {inst.name}")

    def _on_open(self) -> None:
        if self._data_locked():
            return
        path = filedialog.askopenfilename(filetypes=[("Text", "*.txt"), ("Tất cả", "*.*")])
        if not path:
            return
        try:
            self._load_instance(load_instance(path))
        except (OSError, ValueError) as e:
            messagebox.showerror("Lỗi đọc file", str(e))
            return
        self.status.set(f"Đã mở: {path}")

    def _on_save(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text", "*.txt")])
        if path:
            try:
                save_instance(self.instance, path)
            except OSError as e:
                messagebox.showerror("Lỗi ghi file", f"Không lưu được file:\n{e}")
                return
            self.status.set(f"Đã lưu: {path}")

    def _on_apply_text(self) -> None:
        if self._data_locked():
            return
        try:
            inst = parse_instance(self.data_text.get("1.0", "end"), name="Dữ liệu nhập tay")
        except ValueError as e:
            messagebox.showerror("Lỗi dữ liệu", str(e))
            return
        self._load_instance(inst)
        self.status.set("Đã áp dụng dữ liệu nhập tay.")

    # ------------------------------------------------------------------ Tab 2: A*
    def _build_tab_astar(self) -> None:
        px = self._px
        tab = ttk.Frame(self.nb, padding=px(4))
        self.nb.add(tab, text=" 2. Thuật toán A* ")
        left = ttk.Frame(tab, width=px(360))
        left.pack(side="left", fill="y", padx=px(8), pady=px(8))
        left.pack_propagate(False)

        g = ttk.LabelFrame(left, text="Tham số A*")
        g.pack(fill="x")
        self.a_weight = tk.StringVar(value="1.0")
        self.a_nodes = tk.StringVar(value="300000")
        self.a_time = tk.StringVar(value="30")
        self.a_ub = tk.BooleanVar(value=True)
        self._entry(g, "Hệ số w (≥1)", self.a_weight, 0, 9, "1 = tối ưu")
        self._entry(g, "Số nút tối đa", self.a_nodes, 1, 9)
        self._entry(g, "Thời gian tối đa (s)", self.a_time, 2, 9)
        ttk.Checkbutton(g, text="Tỉa nhánh bằng cận trên (UB)", variable=self.a_ub).grid(
            row=3, column=0, columnspan=3, sticky="w", padx=px(4), pady=px(2))
        ttk.Label(g, text="Heuristic h(n)").grid(row=4, column=0, sticky="w", padx=px(4), pady=px(2))
        self.a_heur = tk.StringVar(value=HEURISTICS["combined"])
        ttk.Combobox(g, textvariable=self.a_heur, values=list(HEURISTICS.values()), state="readonly",
                     width=27).grid(row=5, column=0, columnspan=3, sticky="ew", padx=px(4), pady=px(2))
        self.a_trace = tk.BooleanVar(value=False)
        ttk.Checkbutton(g, text=f"Ghi diễn giải từng bước ({TRACE_STEPS} bước đầu)",
                        variable=self.a_trace).grid(row=6, column=0, columnspan=3, sticky="w", padx=px(4),
                                                    pady=px(2))

        bf = ttk.Frame(left)
        bf.pack(fill="x", pady=(px(10), px(4)))
        self.btn_astar = ttk.Button(bf, text="▶ Chạy A*", style="Run.TButton", command=self._on_run_astar)
        self.btn_astar.pack(
            side="left", expand=True, fill="x", padx=(0, px(3)))
        ttk.Button(bf, text="■ Dừng", style="Stop.TButton", command=self._stop.set).pack(side="left", padx=(px(3), 0))
        bf2 = ttk.Frame(left)
        bf2.pack(fill="x", pady=(0, px(6)))
        ttk.Button(bf2, text="Xem từng bước",
                   command=lambda: self._show_steps("A*", self.astar_result)).pack(
            side="left", expand=True, fill="x", padx=(0, px(3)))
        self.btn_heur = ttk.Button(bf2, text="So sánh 4 heuristic", command=self._on_compare_heuristics)
        self.btn_heur.pack(side="left", expand=True, fill="x", padx=(px(3), 0))
        self.a_progress = tk.StringVar(value="")
        ttk.Label(left, textvariable=self.a_progress, style="Sub.TLabel", wraplength=px(340)).pack(anchor="w")

        ttk.Label(left, text="Kết quả:", style="Section.TLabel").pack(anchor="w", pady=(px(8), px(4)))
        self.a_text = tk.Text(left, font=(self._mono, 9), wrap="word")
        self._style_text(self.a_text)
        self.a_text.pack(fill="both", expand=True)

        right = ttk.Frame(tab, style="Card.TFrame", padding=px(6))
        right.pack(side="left", fill="both", expand=True, padx=(px(4), px(8)), pady=px(8))
        self.astar_fig, (self.astar_ax,), self.astar_canvas = self._make_figure(right)

    def _heuristic_key(self) -> str:
        return {v: k for k, v in HEURISTICS.items()}[self.a_heur.get()]

    def _astar_config(self) -> AStarConfig:
        cfg = AStarConfig(float(self.a_weight.get()), int(self.a_nodes.get()), float(self.a_time.get()),
                          self.a_ub.get(), self._heuristic_key())
        if not (math.isfinite(cfg.weight) and math.isfinite(cfg.time_limit)):
            raise ValueError("w và thời gian phải là số thực hữu hạn")
        if cfg.weight < 1 or cfg.max_nodes < 1 or cfg.time_limit <= 0:
            raise ValueError("w ≥ 1, số nút ≥ 1, thời gian > 0")
        return cfg

    def _on_run_astar(self) -> None:
        try:
            cfg = self._astar_config()
        except ValueError as e:
            messagebox.showerror("Tham số A* không hợp lệ", str(e))
            return
        inst = self.instance
        trace_steps = TRACE_STEPS if self.a_trace.get() else 0  # đọc biến Tk ở luồng chính
        self.a_text.delete("1.0", "end")

        def progress(d):
            self._post(lambda: self.a_progress.set(
                f"Đã mở rộng {d['expanded']:,} nút | OPEN = {d['open']:,} | f = {d['f']:.0f} | "
                f"UB = {d['ub']} | {d['time']:.1f}s"))

        def job():
            return solve_astar(inst, cfg.weight, cfg.max_nodes, cfg.time_limit, cfg.use_upper_bound,
                               progress=progress, should_stop=self._should_stop, heuristic=cfg.heuristic,
                               max_trace_steps=trace_steps)

        def done(res):
            self.astar_result = res
            self.a_progress.set(res.status)
            self._show_astar_text(res)
            self._draw_astar()
            if res.steps:
                self._show_steps("A*", res)

        self._run_background(job, done, f"Đang chạy A* trên {inst.name} ...")

    def _on_compare_heuristics(self) -> None:
        """Chạy A* với cả 4 heuristic trên dữ liệu hiện tại (không dùng UB để thấy rõ vai trò của h)."""
        try:
            cfg = self._astar_config()
        except ValueError as e:
            messagebox.showerror("Tham số A* không hợp lệ", str(e))
            return
        inst = self.instance

        def job():
            out = []
            for key, name in HEURISTICS.items():
                if self._stop.is_set():
                    break
                self._post(lambda name=name: self.a_progress.set(f"Đang chạy A* với heuristic: {name} ..."))
                r = solve_astar(inst, cfg.weight, cfg.max_nodes, cfg.time_limit, use_upper_bound=False,
                                should_stop=self._should_stop, heuristic=key)
                out.append((name, r))
            return out

        def done(out):
            self.a_progress.set("Đã so sánh các heuristic (không dùng UB, cùng giới hạn nút/thời gian).")
            lines = [f"SO SÁNH HEURISTIC CỦA A* - {inst.name}",
                     f"(w = {cfg.weight:g}, không dùng cận trên UB, tối đa {cfg.max_nodes:,} nút / "
                     f"{cfg.time_limit:g}s)", "",
                     ]
            for name, r in out:
                lines.append(f"• {name}")
                lines.append(f"    Cmax = {r.makespan}, chứng minh tối ưu: {'Có' if r.optimal else 'Chưa'}")
                lines.append(f"    Số nút mở rộng = {r.nodes_expanded:,}, thời gian = {r.time_sec:.2f}s")
            if cfg.weight == 1:
                lines += ["", "Nhận xét: cả 4 heuristic đều admissible nên khi chạy đủ lâu đều cho lời giải tối ưu;"]
            else:
                lines += ["", f"Nhận xét: với w = {cfg.weight:g} (Weighted A*) thì không còn bảo đảm tối ưu, Cmax chỉ "
                              f"chắc chắn ≤ {cfg.weight:g} × tối ưu;",
                          "đặt w = 1 để thấy cả 4 heuristic admissible đều cho lời giải tối ưu. Nhìn chung,"]
            lines += ["heuristic càng sát giá trị thật (càng lớn mà vẫn không vượt quá) thì A* càng phải",
                      "mở rộng ít nút. h = 0 chính là tìm kiếm mù UCS -> bùng nổ nhanh nhất."]
            self.a_text.delete("1.0", "end")
            self.a_text.insert("1.0", "\n".join(lines))
            plot_heuristic_bars(self.astar_ax, [(n, r.nodes_expanded, r.optimal, r.makespan) for n, r in out],
                                f"Số nút A* phải mở rộng theo heuristic - {inst.name}")
            self.astar_fig.tight_layout()
            self.astar_canvas.draw_idle()

        self._run_background(job, done, f"Đang so sánh heuristic A* trên {inst.name} ...")

    def _show_steps(self, algo: str, result) -> None:
        """Mở cửa sổ hiển thị diễn giải từng bước của thuật toán."""
        if result is None or not getattr(result, "steps", None):
            box = "'Ghi diễn giải từng bước'" if algo == "A*" else "'Ghi diễn giải các vòng đầu'"
            messagebox.showinfo("Chưa có diễn giải",
                                f"Hãy tích ô {box} trong khung tham số {algo},\nrồi bấm ▶ Chạy {algo} lại.\n\n"
                                "Nên dùng dữ liệu nhỏ (ví dụ 'Ví dụ 3x3') để dễ theo dõi.")
            return
        px = self._px
        win = tk.Toplevel(self)
        win.title(f"Diễn giải từng bước - {algo} - {self.instance.name}")
        win.geometry(f"{px(1100)}x{px(650)}")
        win.configure(background=THEME["surface"])
        bar = ttk.Frame(win)
        bar.pack(fill="x", padx=px(8), pady=px(6))

        def save():
            path = filedialog.asksaveasfilename(parent=win, defaultextension=".txt",
                                                filetypes=[("Text", "*.txt")])
            if path:
                try:
                    with open(path, "w", encoding="utf-8") as f:
                        f.write("\n".join(result.steps) + "\n")
                except OSError as e:
                    messagebox.showerror("Lỗi ghi file", f"Không lưu được file:\n{e}", parent=win)

        ttk.Button(bar, text="Lưu ra file .txt", command=save).pack(side="left")
        ttk.Label(bar, text=f"  {len(result.steps)} dòng", style="Sub.TLabel").pack(side="left")
        frame = ttk.Frame(win)
        frame.pack(fill="both", expand=True, padx=px(8), pady=(0, px(8)))
        txt = tk.Text(frame, font=(self._mono, 10), wrap="none")
        self._style_text(txt)
        ys = ttk.Scrollbar(frame, orient="vertical", command=txt.yview)
        xs = ttk.Scrollbar(frame, orient="horizontal", command=txt.xview)
        txt.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        txt.pack(fill="both", expand=True)
        txt.insert("1.0", "\n".join(result.steps))
        txt.configure(state="disabled")

    def _show_astar_text(self, r) -> None:
        inst = self.instance
        errs = validate_schedule(inst, r.schedule) if r.schedule else ["Không có lời giải"]
        lines = [
            f"Trạng thái       : {r.status}",
            f"Makespan (Cmax)  : {r.makespan}",
            f"Đã chứng minh TƯ : {'CÓ' if r.optimal else 'CHƯA'}",
            f"Heuristic        : {HEURISTICS.get(r.heuristic, r.heuristic)}",
            f"LB A* chứng minh : {r.lower_bound}   (gap = {r.gap_percent:.2f}%)",
            f"LB đơn giản      : {trivial_lower_bound(inst)}   (job dài nhất / máy bận nhất)",
            f"Cận trên ban đầu : {r.initial_ub}",
            f"Số nút mở rộng   : {r.nodes_expanded:,}",
            f"Số nút sinh ra   : {r.nodes_generated:,}",
            f"Số nút bị tỉa    : {r.nodes_pruned:,}",
            f"Trùng lặp bỏ qua : {r.duplicates:,}",
            f"OPEN lớn nhất    : {r.max_open:,}",
            f"Thời gian        : {r.time_sec:.3f} s",
            f"Kiểm tra lịch    : {'HỢP LỆ' if not errs else '; '.join(errs)}",
            "",
            "LỊCH THEO MÁY:",
            r.schedule.to_text(inst.n_machines) if r.schedule else "-",
        ]
        self.a_text.delete("1.0", "end")
        self.a_text.insert("1.0", "\n".join(lines))

    def _draw_astar(self) -> None:
        r = self.astar_result
        title = "A* - chưa chạy" if r is None else (
            f"A* - Cmax = {r.makespan}" + (" (tối ưu)" if r.optimal else " (chưa chứng minh tối ưu)"))
        plot_gantt(self.astar_ax, self.instance, r.schedule if r else None, title,
                   placeholder=self._hint("▶ Chạy A*"))
        self.astar_fig.tight_layout()
        self.astar_canvas.draw_idle()

    # ------------------------------------------------------------------ Tab 3: CSA
    def _build_tab_csa(self) -> None:
        px = self._px
        tab = ttk.Frame(self.nb, padding=px(4))
        self.nb.add(tab, text=" 3. Thuật toán CSA ")
        left = ttk.Frame(tab, width=px(360))
        left.pack(side="left", fill="y", padx=px(8), pady=px(8))
        left.pack_propagate(False)

        g = ttk.LabelFrame(left, text="Tham số CSA")
        g.pack(fill="x")
        d = CSAParams()
        self.c_n = tk.StringVar(value=str(d.n_crows))
        self.c_iter = tk.StringVar(value=str(d.max_iter))
        self.c_fl = tk.StringVar(value=str(d.fl))
        self.c_ap = tk.StringVar(value=str(d.ap))
        self.c_seed = tk.StringVar(value="0")
        self.c_time = tk.StringVar(value="120")
        self.c_ins = tk.BooleanVar(value=True)
        self._entry(g, "Số quạ (N)", self.c_n, 0, 9)
        self._entry(g, "Số vòng lặp", self.c_iter, 1, 9)
        self._entry(g, "Độ dài bay fl", self.c_fl, 2, 9, "0.5 - 2.5")
        self._entry(g, "Xác suất AP", self.c_ap, 3, 9, "0 - 1")
        self._entry(g, "Seed (trống = ngẫu nhiên)", self.c_seed, 4, 9)
        self._entry(g, "Thời gian tối đa (s)", self.c_time, 5, 9)
        ttk.Checkbutton(g, text="Giải mã chèn khe trống (active)", variable=self.c_ins).grid(
            row=6, column=0, columnspan=3, sticky="w", padx=px(4), pady=px(2))
        self.c_trace = tk.BooleanVar(value=False)
        ttk.Checkbutton(g, text=f"Ghi diễn giải các vòng đầu ({TRACE_ITERS} vòng)",
                        variable=self.c_trace).grid(row=7, column=0, columnspan=3, sticky="w", padx=px(4),
                                                    pady=px(2))

        bf = ttk.Frame(left)
        bf.pack(fill="x", pady=(px(10), px(4)))
        self.btn_csa = ttk.Button(bf, text="▶ Chạy CSA", style="Run.TButton", command=self._on_run_csa)
        self.btn_csa.pack(
            side="left", expand=True, fill="x", padx=(0, px(3)))
        ttk.Button(bf, text="■ Dừng", style="Stop.TButton", command=self._stop.set).pack(side="left", padx=(px(3), 0))
        ttk.Button(left, text="Xem từng bước",
                   command=lambda: self._show_steps("CSA", self.csa_result)).pack(fill="x", pady=(0, px(6)))
        self.c_progress = tk.StringVar(value="")
        ttk.Label(left, textvariable=self.c_progress, style="Sub.TLabel", wraplength=px(340)).pack(anchor="w")
        self.c_bar = ttk.Progressbar(left, maximum=100)
        self.c_bar.pack(fill="x", pady=px(4))

        ttk.Label(left, text="Kết quả:", style="Section.TLabel").pack(anchor="w", pady=(px(8), px(4)))
        self.c_text = tk.Text(left, font=(self._mono, 9), wrap="word")
        self._style_text(self.c_text)
        self.c_text.pack(fill="both", expand=True)

        right = ttk.Frame(tab, style="Card.TFrame", padding=px(6))
        right.pack(side="left", fill="both", expand=True, padx=(px(4), px(8)), pady=px(8))
        self.csa_fig, (self.csa_gantt_ax, self.csa_conv_ax), self.csa_canvas = self._make_figure(
            right, 2, [3, 2])

    def _csa_params(self) -> CSAParams:
        seed = self.c_seed.get().strip()
        p = CSAParams(n_crows=int(self.c_n.get()), max_iter=int(self.c_iter.get()),
                      fl=float(self.c_fl.get()), ap=float(self.c_ap.get()),
                      seed=int(seed) if seed else None, insertion=self.c_ins.get(),
                      time_limit=float(self.c_time.get()),
                      trace_iters=TRACE_ITERS if self.c_trace.get() else 0)
        p.validate()
        if p.seed is not None and p.seed < 0:
            raise ValueError("Seed phải là số nguyên ≥ 0 (hoặc để trống)")
        if not math.isfinite(p.time_limit) or p.time_limit <= 0:
            raise ValueError("Thời gian tối đa phải là số thực > 0")
        return p

    def _on_run_csa(self) -> None:
        try:
            p = self._csa_params()
        except ValueError as e:
            messagebox.showerror("Tham số CSA không hợp lệ", str(e))
            return
        inst = self.instance
        self.c_text.delete("1.0", "end")
        self.c_bar["value"] = 0

        def progress(d):
            def upd():
                self.c_progress.set(f"Vòng {d['iter']}/{p.max_iter} | best = {d['best']} | "
                                    f"TB bộ nhớ = {d['mean']:.1f} | {d['time']:.1f}s")
                self.c_bar["value"] = 100 * d["iter"] / p.max_iter
            self._post(upd)

        def done(res):
            self.csa_result = res
            self.c_progress.set(res.status)
            self.c_bar["value"] = 100
            self._show_csa_text(res, p)
            self._draw_csa()
            if res.steps:
                self._show_steps("CSA", res)

        self._run_background(lambda: solve_csa(inst, p, progress, self._should_stop), done,
                             f"Đang chạy CSA trên {inst.name} ...")

    def _show_csa_text(self, r, p: CSAParams) -> None:
        inst = self.instance
        errs = validate_schedule(inst, r.schedule)
        lines = [
            f"Trạng thái        : {r.status}",
            f"Makespan (Cmax)   : {r.makespan}",
            f"Tìm thấy ở vòng   : {r.iter_found}",
            f"Số vòng đã chạy   : {r.iterations}",
            f"Số lần đánh giá   : {r.evaluations:,} (không tính trùng lặp)",
            f"Thời gian         : {r.time_sec:.3f} s",
            f"Tham số           : N={p.n_crows}, fl={p.fl}, AP={p.ap}, seed={p.seed}",
            f"Kiểm tra lịch     : {'HỢP LỆ' if not errs else '; '.join(errs)}",
        ]
        if self.astar_result and self.astar_result.makespan:
            a = self.astar_result
            diff = r.makespan - a.makespan
            lines.append(f"So với A*         : A* = {a.makespan} ({'tối ưu' if a.optimal else 'chưa CM tối ưu'})"
                         f" → CSA {'bằng' if diff == 0 else ('kém hơn ' + str(diff)) if diff > 0 else ('tốt hơn ' + str(-diff))}")
        lines += ["", "LỊCH THEO MÁY:", r.schedule.to_text(inst.n_machines)]
        self.c_text.delete("1.0", "end")
        self.c_text.insert("1.0", "\n".join(lines))

    def _draw_csa(self) -> None:
        r = self.csa_result
        plot_gantt(self.csa_gantt_ax, self.instance, r.schedule if r else None,
                   "CSA - chưa chạy" if r is None else f"CSA - Cmax = {r.makespan}",
                   placeholder=self._hint("▶ Chạy CSA"))
        if r is None:
            self.csa_conv_ax.clear()
            self.csa_conv_ax.set_axis_off()
        else:
            a = self.astar_result
            plot_convergence(self.csa_conv_ax, [r.history_best], r.history_mean,
                             a.makespan if a and a.makespan else None,
                             "A* tối ưu" if a and a.optimal else "A*")
        self.csa_fig.tight_layout()
        self.csa_canvas.draw_idle()

    # ------------------------------------------------------------------ Tab 4: So sánh
    def _build_tab_compare(self) -> None:
        px = self._px
        tab = ttk.Frame(self.nb, padding=px(4))
        self.nb.add(tab, text=" 4. So sánh A* - CSA ")
        top = ttk.Frame(tab)
        top.pack(fill="x", padx=px(8), pady=(px(4), px(2)))
        self.cmp_scope = tk.StringVar(value="current")
        ttk.Radiobutton(top, text="Dữ liệu hiện tại", value="current", variable=self.cmp_scope).pack(side="left")
        ttk.Radiobutton(top, text="Bộ thực nghiệm nhanh (6 bộ)", value="quick",
                        variable=self.cmp_scope).pack(side="left", padx=px(10))
        ttk.Radiobutton(top, text="Bộ thực nghiệm đầy đủ (12 bộ, lâu)", value="full",
                        variable=self.cmp_scope).pack(side="left")
        ttk.Label(top, text="   Số lần chạy CSA:").pack(side="left", padx=(px(6), px(4)))
        self.cmp_runs = tk.StringVar(value="5")
        ttk.Entry(top, textvariable=self.cmp_runs, width=5).pack(side="left")
        self.btn_cmp = ttk.Button(top, text="▶ Chạy so sánh", style="Run.TButton", command=self._on_run_compare)
        self.btn_cmp.pack(
            side="left", padx=(px(14), px(6)))
        ttk.Button(top, text="■ Dừng", style="Stop.TButton", command=self._stop.set).pack(side="left")
        ttk.Button(top, text="Xuất CSV...", command=self._on_export_csv).pack(side="left", padx=px(10))
        note = ttk.Label(tab, text="(Dùng tham số đang đặt ở tab A* và tab CSA. CSA chạy nhiều lần với seed khác nhau "
                                   "để đánh giá độ ổn định. Cột 'Đạt tốt nhất' = số lần CSA đạt mốc tham chiếu: tối ưu đã biết "
                                   "hoặc tối ưu do A* chứng minh; nếu chưa có thì là Cmax tốt nhất mà A* và CSA tìm được. "
                                   "'LB (A*)' = cận dưới A* chứng minh được, ≥ LB đơn giản ở tab Dữ liệu.)",
                         style="Sub.TLabel")
        note.pack(anchor="w", fill="x", padx=px(10), pady=(0, px(4)))
        self._autowrap(note)

        cols = [("instance", "Bộ dữ liệu", 190), ("size", "Cỡ", 55), ("lower_bound", "LB (A*)", 65),
                ("astar_makespan", "A* Cmax", 65), ("astar_optimal", "A* đã chứng minh tối ưu", 160),
                ("astar_time", "A* t(s)", 65), ("astar_expanded", "A* số nút", 85),
                ("csa_best", "CSA best", 65), ("csa_mean", "CSA TB", 65), ("csa_std", "CSA std", 60),
                ("csa_time_mean", "CSA t(s)", 65), ("csa_hit_ref", "Đạt tốt nhất", 80)]
        self.cmp_tree = ttk.Treeview(tab, columns=[c[0] for c in cols], show="headings", height=7)
        for key, title, w in cols:
            self.cmp_tree.heading(key, text=title)
            self.cmp_tree.column(key, width=px(w), anchor="center")
        self.cmp_tree.tag_configure("odd", background=THEME["soft"])
        self.cmp_tree.pack(fill="x", padx=px(8), pady=px(3))
        self.cmp_progress = tk.StringVar()
        ttk.Label(tab, textvariable=self.cmp_progress, style="Sub.TLabel").pack(anchor="w", padx=px(10))

        figf = ttk.Frame(tab, style="Card.TFrame", padding=px(3))
        figf.pack(fill="both", expand=True, padx=px(8), pady=(px(3), px(4)))
        self.cmp_fig = Figure(figsize=(10, 3.6), dpi=100)
        self.cmp_ax1 = self.cmp_fig.add_subplot(121)
        self.cmp_ax2 = self.cmp_fig.add_subplot(122)
        self.cmp_canvas = FigureCanvasTkAgg(self.cmp_fig, master=figf)
        tb = NavigationToolbar2Tk(self.cmp_canvas, figf, pack_toolbar=False)
        tb.update()
        self._style_toolbar(tb)
        tb.pack(side="bottom", fill="x")
        self.cmp_canvas.get_tk_widget().configure(highlightthickness=0)
        self.cmp_canvas.get_tk_widget().pack(fill="both", expand=True)
        self._auto_relayout(self.cmp_fig, self.cmp_canvas)

    def _on_run_compare(self) -> None:
        try:
            a_cfg = self._astar_config()
            c_params = self._csa_params()
            if c_params.seed is None:
                c_params.seed = 0
            c_params.trace_iters = 0  # so sánh không cần ghi diễn giải
            runs = int(self.cmp_runs.get())
            if runs < 1:
                raise ValueError("Số lần chạy CSA phải ≥ 1")
        except ValueError as e:
            messagebox.showerror("Tham số không hợp lệ", str(e))
            return
        scope = self.cmp_scope.get()
        insts = [self.instance] if scope == "current" else benchmark_set(quick=(scope == "quick"))
        self.cmp_tree.delete(*self.cmp_tree.get_children())
        self.compare_rows = []

        def job():
            for i, inst in enumerate(insts, 1):
                if self._stop.is_set():
                    break
                msg = f"So sánh A* - CSA: [{i}/{len(insts)}] đang chạy {inst.name} ...   (bấm ■ Dừng để hủy)"
                self._post(lambda msg=msg: (self.cmp_progress.set(msg), self.status.set(msg)))
                row = compare_one(inst, a_cfg, c_params, runs, self._should_stop)
                if self._stop.is_set():  # bộ đang chạy dở khi bấm Dừng -> không đưa vào bảng/CSV
                    break
                self._post(lambda row=row: self._add_compare_row(row))
            return None

        def done(_):
            self.cmp_progress.set(f"Xong {len(self.compare_rows)} bộ dữ liệu.")
            if len(self.compare_rows) == 1 and self.compare_rows[0]["_instance"] is self.instance:
                r = self.compare_rows[0]
                self.astar_result, self.csa_result = r["_astar"], r["_csa_best"]
                self._show_astar_text(self.astar_result)
                self._draw_astar()
                # hiện đúng seed của lần chạy CSA tốt nhất (seed gốc + thứ tự lần chạy)
                best_seed = c_params.seed + r["_csa"].index(r["_csa_best"])
                self._show_csa_text(self.csa_result, replace(c_params, seed=best_seed))
                self._draw_csa()

        self._run_background(job, done, "Đang chạy so sánh ...")

    def _add_compare_row(self, r: dict) -> None:
        self.compare_rows.append(r)
        self.cmp_tree.insert("", "end", values=(
            r["instance"], r["size"], r["lower_bound"], r["astar_makespan"],
            "Có" if r["astar_optimal"] else "Chưa", f"{r['astar_time']:.2f}", f"{r['astar_expanded']:,}",
            r["csa_best"], f"{r['csa_mean']:.1f}", f"{r['csa_std']:.2f}", f"{r['csa_time_mean']:.2f}",
            f"{r['csa_hit_ref']}/{r['csa_runs']}"), tags=("odd",) if len(self.compare_rows) % 2 == 0 else ())
        plot_compare_bars(self.cmp_ax1, self.cmp_ax2, self.compare_rows)
        self.cmp_fig.tight_layout()
        self.cmp_canvas.draw_idle()

    def _on_export_csv(self) -> None:
        if not self.compare_rows:
            messagebox.showinfo("Chưa có dữ liệu", "Hãy chạy so sánh trước.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            try:
                save_csv(self.compare_rows, path)
            except OSError as e:
                messagebox.showerror("Lỗi ghi file",
                                     f"Không xuất được CSV (file có đang mở trong Excel không?):\n{e}")
                return
            self.status.set(f"Đã xuất {len(self.compare_rows)} dòng ({len(CSV_COLUMNS)} cột) ra {path}")

    # ------------------------------------------------------------------ Tab 5: Giới thiệu
    def _build_tab_intro(self) -> None:
        px = self._px
        tab = ttk.Frame(self.nb, padding=px(14))
        self.nb.add(tab, text=" Giới thiệu ")
        txt = tk.Text(tab, font=(UI_FONT, 11), wrap="word", spacing1=px(1), spacing3=px(1))
        self._style_text(txt)
        txt.configure(padx=px(28), pady=px(18))
        txt.insert("1.0", INTRO_TEXT)
        # Tô đậm các dòng tiêu đề mục (dòng không thụt lề) - chỉ đổi kiểu chữ, không đổi nội dung
        txt.tag_configure("h", font=(UI_FONT, 12, "bold"), foreground=THEME["navy"], spacing1=px(12),
                          spacing3=px(4))
        for i, line in enumerate(INTRO_TEXT.splitlines(), 1):
            if line and not line[0].isspace():
                txt.tag_add("h", f"{i}.0", f"{i}.end")
        txt.configure(state="disabled")
        ys = ttk.Scrollbar(tab, orient="vertical", command=txt.yview)  # nội dung dài hơn màn hình -> cuộn
        txt.configure(yscrollcommand=ys.set)
        ys.pack(side="right", fill="y")
        txt.pack(fill="both", expand=True)

    def _hint(self, button: str) -> str:
        if self._busy:
            return ("Một tác vụ khác đang chạy (xem thanh trạng thái dưới cùng).\n"
                    f"Chờ xong rồi bấm  {button}  hoặc bấm  ■ Dừng  để dừng tác vụ đó.")
        return ("Chưa có lời giải cho dữ liệu hiện tại.\n"
                f"Đặt tham số ở khung bên trái rồi bấm  {button}  để bắt đầu.")

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        for b in (self.btn_astar, self.btn_heur, self.btn_csa, self.btn_cmp):
            b.state(["disabled"] if busy else ["!disabled"])
        self.config(cursor="watch" if busy else "")
        self._status_dot.configure(fg=THEME["blue"] if busy else THEME["teal"])  # chấm trạng thái: xanh dương = đang chạy
        # Cập nhật dòng hướng dẫn trong các khung chưa có lời giải
        if self.astar_result is None:
            self._draw_astar()
        if self.csa_result is None:
            self._draw_csa()

    # ------------------------------------------------------------------ Chạy nền
    def _should_stop(self) -> bool:
        """Thuật toán gọi hàm này định kỳ (A*: mỗi 500 nút, CSA: mỗi vòng lặp).
        Ngoài việc báo có bấm Dừng hay không, cứ ~20 ms nó NGỦ 2 ms để nhả khóa GIL
        cho luồng giao diện xử lý sự kiện (vẽ lại, bấm nút) -> giao diện không bị treo."""
        now = time.perf_counter()
        if now - self._last_yield > 0.02:
            time.sleep(0.002)
            self._last_yield = time.perf_counter()
        return self._stop.is_set()

    def _post(self, fn) -> None:
        """Gửi một hàm cập nhật giao diện từ luồng nền về luồng chính."""
        self._queue.put(fn)

    def _run_background(self, job, on_done, msg: str) -> None:
        if self._busy:
            messagebox.showwarning("Đang bận", "Một thuật toán đang chạy, hãy chờ hoặc bấm Dừng.")
            return
        self._stop.clear()
        self._set_busy(True)
        self.status.set(msg + "   (bấm ■ Dừng để hủy)")

        def target():
            try:
                res = job()
                self._post(lambda: self._finish(on_done, res, None))
            except Exception as e:  # noqa: BLE001 - hiển thị mọi lỗi cho người dùng
                self._post(lambda e=e: self._finish(on_done, None, e))

        threading.Thread(target=target, daemon=True).start()

    def _finish(self, on_done, res, err) -> None:
        self._set_busy(False)
        if err is not None:
            self.status.set("Lỗi.")
            messagebox.showerror("Lỗi khi chạy", f"{type(err).__name__}: {err}")
            return
        on_done(res)
        self.status.set("Hoàn thành." if not self._stop.is_set() else "Đã dừng theo yêu cầu.")

    def _poll_queue(self) -> None:
        try:
            while True:
                try:
                    fn = self._queue.get_nowait()
                except queue.Empty:
                    break
                try:
                    fn()
                except Exception as e:  # noqa: BLE001 - một lỗi hiển thị không được làm treo giao diện
                    self.status.set("Lỗi khi cập nhật giao diện.")
                    messagebox.showerror("Lỗi khi cập nhật giao diện", f"{type(e).__name__}: {e}")
        finally:
            self.after(80, self._poll_queue)


def main() -> None:
    App().mainloop()


if __name__ == "__main__":
    main()
