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
