# Ứng dụng thuật toán A\* (A-Star) và thuật toán tìm kiếm quạ Crow Search Algorithm (CSA) cho bài toán lập lịch (Scheduling Problem)

Đồ án môn **Trí tuệ nhân tạo** – Đề tài 3 (A\* × Scheduling) + thuật toán seminar **Crow Search Algorithm**.

Bài toán cụ thể: **Lập lịch Job Shop (JSSP)** – cực tiểu thời gian hoàn thành (makespan, Cmax).

---

## 1. Cài đặt và chạy

Yêu cầu: Python ≥ 3.9 (đã thử trên 3.14), Tkinter (có sẵn trong Python trên Windows).

```powershell
python -m pip install -r requirements.txt
```

```powershell
python main.py
```

Chạy thực nghiệm so sánh (xuất bảng CSV + hình PNG vào thư mục `results/` để đưa vào báo cáo):

```powershell
python run_experiments.py --all
```

Chỉ chạy thực nghiệm độ vững (nhiều bài ngẫu nhiên, seed 2–4) mà không chạy lại so sánh chính:

```powershell
python run_experiments.py --no-main --seeds
```

Chạy kiểm thử tự động:

```powershell
python -m unittest discover -s tests -v
```

## 2. Cấu trúc chương trình (tách module theo chức năng)

```
main.py                    Điểm khởi chạy giao diện
run_experiments.py         Thực nghiệm so sánh từ dòng lệnh -> results/
scheduling/
    problem.py             Mô hình bài toán: Instance, Schedule, giải mã, kiểm tra lịch hợp lệ
    instances.py           Dữ liệu mẫu, sinh ngẫu nhiên, đọc/ghi file
    astar.py               Thuật toán A* (tự cài đặt)
    csa.py                 Thuật toán Crow Search (tự cài đặt)
    compare.py             So sánh hiệu năng 2 thuật toán, xuất CSV
    visualize.py           Vẽ Gantt, đường hội tụ, biểu đồ so sánh (matplotlib)
gui/app.py                 Giao diện form Tkinter (5 tab)
tests/test_algorithms.py   Kiểm thử: đối chiếu brute-force, kiểm chứng h admissible tại mọi nút,
                           lịch hợp lệ, Cmax khớp lịch, Weighted A*, CSA tái lập được
data/                      File dữ liệu mẫu
```

Không dùng thư viện giải sẵn (OR-Tools, PuLP, ...). Hai thuật toán được viết lại từ đầu; numpy chỉ dùng
cho phép toán vector của CSA, matplotlib chỉ dùng để vẽ.

## 3. Đối chiếu với TOÀN BỘ yêu cầu của thầy

### Yêu cầu chung

| Yêu cầu | Trạng thái |
|---|---|
| Tên đề tài theo mẫu "Ứng dụng thuật toán [..] và [thuật toán seminar] cho bài toán [..]" | ✅ Tiêu đề README và cửa sổ chương trình |
| Dùng thêm 1 thuật toán seminar giải CÙNG bài toán | ✅ Crow Search Algorithm, cùng bài toán Job Shop, cùng dữ liệu, cùng hàm mục tiêu |
| Chương trình dạng form, dùng thư viện GUI Python (cộng điểm) | ✅ Tkinter + matplotlib nhúng trong form |
| (\*) "Nên khai thác triệt để thuật toán yêu cầu thay vì so sánh với các thuật toán ngoài đề tài" | ✅ Chỉ so CSA với A\*; so với 4 biến thể của A\* (thuần, + UB, Weighted w=1.3/1.5) → `results/astar_variants.*`; so sánh 4 heuristic của A\* (h=0/UCS, theo job, theo máy, kết hợp) → `results/heuristics.*` và nút "So sánh 4 heuristic" trong tab A\* |

### Chương trình – 4đ

| Tiêu chí | Đáp ứng ở đâu |
|---|---|
| Tổ chức chương trình, phân chia module chức năng | Mục 2: mỗi file một trách nhiệm; GUI tách khỏi thuật toán |
| Thuật toán trình bày rõ ràng (cài đặt lại từ đầu) | `astar.py`, `csa.py` viết từ đầu, có chú thích từng bước (chỉ dùng `heapq` của Python làm hàng đợi ưu tiên). Trong app: chế độ **"Xem từng bước"**: A\* in từng nút lấy khỏi OPEN, tập xung đột, g/h/f của nút con, nhánh bị tỉa, OPEN/CLOSED; CSA in từng con quạ (bám theo ai, rand so với AP, có cập nhật bộ nhớ không) và ví dụ giải mã Random-Key |
| Xử lý các trường hợp khác nhau | Ví dụ có sẵn, sinh ngẫu nhiên (kích thước tùy ý; job đủ/không đủ máy), nhập tay, mở file; báo lỗi dữ liệu sai; A* có giới hạn nút/thời gian, Weighted A*, nút Dừng |
| So sánh hiệu năng các thuật toán | Tab 4 trong GUI + `run_experiments.py`: Cmax, gap% so với cận dưới, thời gian, số nút, độ ổn định CSA (best/TB/std qua 10 lần chạy); kiểm tra độ vững của kết luận trên 15 bài ngẫu nhiên khác (`results/multi_seed.*`) |
| Giao diện ứng dụng | Tkinter, form 5 tab, Gantt và đường hội tụ trong cửa sổ, có thanh công cụ lưu hình |

### Báo cáo – 4đ (nhóm tự viết)

| Yêu cầu | Ghi chú |
|---|---|
| Viết theo **mẫu** của thầy, từng phần rõ ràng | ⏳ Cần file mẫu báo cáo của thầy |
| Tránh copy/paste, hình chụp phải có giải thích | Mỗi hình trong `results/` cần đoạn nhận xét đi kèm |
| Kiểm tra Turnitin (cấu hình mặc định), trùng **< 20%**, nối kết quả kiểm tra vào cuối báo cáo | ⏳ Nhóm tự nộp kiểm tra |
| Độ dài báo cáo: dừng ở mức **40–60 trang** | ⏳ Kiểm tra khi hoàn thiện |

### Thuyết trình + vấn đáp – 2đ

| Yêu cầu | Ghi chú |
|---|---|
| Trình bày ngắn gọn, demo trực tiếp | Kịch bản demo: Ví dụ 3x3 → ft06 (cả hai tối ưu 55) → R10x5 (A* bế tắc, CSA nhanh) |
| Trả lời trôi chảy | Ôn mục 4 (heuristic admissible, Giffler–Thompson, random-key, fl/AP) |

## 4. Tóm tắt thuật toán

### A\*
- **Trạng thái**: lịch dang dở `(next_op[j], job_free[j], mach_free[m])`.
- **Sinh nút con**: quy tắc **Giffler–Thompson**, chỉ rẽ nhánh trên tập công đoạn xung đột của máy có thời điểm
  hoàn thành sớm nhất, nên chỉ sinh lịch *active*. Tập lịch active luôn chứa lời giải tối ưu.
- **f(n) = g(n) + w·h(n)**, g = makespan hiện tại, **h = LB(n) − g(n)**, trong đó
  LB = max( cận theo job: `job_free + thời gian còn lại`, cận theo máy: `max(mach_free, head_min) + tải còn lại + tail_min` ).
- LB không vượt quá Cmax tốt nhất có thể, nên h **admissible** và A\* (w = 1) cho lời giải **tối ưu**.
- Cải tiến: CLOSED loại trạng thái trùng; cận trên UB (lời giải tham lam MWKR) để tỉa nhánh; Weighted A\* (w > 1) đảm bảo `Cmax ≤ w × tối ưu`.

### Crow Search Algorithm (Askarzadeh, 2016)
- Mỗi con quạ i có vị trí `x_i` và bộ nhớ `m_i`. Quạ i chọn ngẫu nhiên quạ j:
  - `rand ≥ AP` thì `x_i ← x_i + r · fl · (m_j − x_i)` (bay theo j, khai thác)
  - ngược lại `x_i ←` vị trí ngẫu nhiên (j phát hiện bị theo dõi, khám phá)
  - Nếu `f(x_i)` tốt hơn `f(m_i)` thì cập nhật `m_i`.
- **Mã hóa Random-Key**: `x ∈ [0,1]^D` (D = số công đoạn), sắp xếp `x` rồi ánh xạ sang dãy job có lặp, sau đó
  giải mã thành lịch bằng cách chèn mỗi công đoạn vào khe trống sớm nhất trên máy.
- **Hai điều chỉnh của nhóm so với bài báo gốc** (Askarzadeh, 2016):
  1. Bài gốc dùng `r` là **một số** ngẫu nhiên cho mỗi con quạ; nhóm dùng `r` là **vector**, mỗi chiều một số
     ngẫu nhiên riêng (`CSAParams.per_dim_random = True`, có thể tắt để quay về bản gốc). Lý do: trên bộ
     R10x10, 10 lần chạy, kiểu vector đạt Cmax trung bình **175.8** (tốt nhất 172), kiểu một số đạt **182.5** (tốt nhất 178).
  2. Bài gốc giữ nguyên vị trí cũ nếu vị trí mới ra ngoài miền; nhóm **kẹp (clip)** vị trí mới về `[0,1]`
     để mọi con quạ luôn có vị trí hợp lệ trong miền Random-Key.
- Tham số mặc định: N = 30, số vòng = 300, fl = 1.5, AP = 0.05. Cặp fl/AP này được chọn từ thực nghiệm trên
  **một bộ dữ liệu (R10x10), mỗi cấu hình 5 lần chạy** (`results/csa_parameters.txt`), nên chỉ là lựa chọn tốt
  cho bộ đó, không khẳng định tốt nhất cho mọi bài.

## 5. Định dạng file dữ liệu

```
# chú thích
3 3            <- số job, số máy
0 3  1 2  2 2  <- job 0: (máy 0, 3 đơn vị) -> (máy 1, 2) -> (máy 2, 2)
0 2  2 1  1 4
1 4  2 3       <- job có thể có ít công đoạn hơn số máy
```

## 6. Kết quả thực nghiệm

Xem `results/compare.csv`, `results/compare_bars.png`, các hình Gantt/hội tụ `results/NN_*.png`,
`results/csa_parameters.txt` (ảnh hưởng của fl và AP) và `results/multi_seed.*` (độ vững của kết luận trên
nhiều bài ngẫu nhiên khác).

> **Lưu ý khi đọc Bảng 1:** mỗi kích thước ngẫu nhiên ở đây chỉ là **một** bài (seed = 1). Để không kết luận từ một
> bộ dữ liệu, nhóm chạy thêm 3 bài khác (seed 2, 3, 4) cho các kích thước 8x8, 10x10, 15x10, 15x5, 20x5 – xem Bảng 4.

### Bảng 1 – A\* (+UB) so với CSA (A\*: giới hạn 300.000 nút / 30 s; CSA: N=30, 300 vòng, 10 lần chạy mỗi bộ)

| Bộ dữ liệu | Cỡ | LB | A* Cmax | A* đã chứng minh tối ưu | A* t(s) | A* số nút | CSA best | CSA TB | CSA std | CSA t(s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Ví dụ 3x3 | 3x3 | 11 | 11 | Có | 0.00 | 10 | 11 | 11.0 | 0.0 | 0.09 |
| Xưởng cơ khí 4x3 | 4x3 | 19 | 19 | Có | 0.00 | 12 | 19 | 19.0 | 0.0 | 0.20 |
| Ví dụ 5x4 | 5x4 | 23 | 23 | Có | 0.00 | 0 | 23 | 23.0 | 0.0 | 0.30 |
| ft06 (benchmark) | 6x6 | 55 | 55 | Có | 0.02 | 1 573 | 55 | 55.0 | 0.0 | 0.46 |
| Ngẫu nhiên | 8x5 | 135 | 135 | Có | 4.79 | 266 948 | 135 | 137.3 | 2.5 | 0.53 |
| Ngẫu nhiên | 8x8 | 144 | 159 | Chưa | 5.99 | 300 000 | 146 | 147.9 | 0.9 | 0.75 |
| Ngẫu nhiên | 10x5 | 149 | 197 | Chưa | 6.99 | 300 000 | **149** | 150.7 | 1.3 | 0.63 |
| Ngẫu nhiên | 10x10 | 158 | 210 | Chưa | 7.77 | 300 000 | 172 | 175.8 | 2.4 | 1.15 |
| Ngẫu nhiên | 15x5 | 197 | 197 | Có | 0.02 | 1 590 | 197 | 197.0 | 0.0 | 1.03 |
| Ngẫu nhiên | 15x10 | 216 | 247 | Chưa | 12.57 | 300 000 | 222 | 224.0 | 2.0 | 1.91 |
| Ngẫu nhiên | 20x5 | 255 | 255 | Có | 0.21 | 12 582 | 255 | 255.0 | 0.0 | 1.58 |
| Ngẫu nhiên | 20x10 | 274 | 311 | Chưa | 15.51 | 300 000 | **274** | 275.3 | 2.0 | 3.04 |

### Bảng 2 – CSA so với các biến thể của A\* (gap % so với cận dưới LB; 0% = tối ưu)

| Bộ dữ liệu | A* thuần | A* + UB | WA* w=1.3 | WA* w=1.5 | CSA (TB) | CSA (best) |
|---|---|---|---|---|---|---|
| 3x3, 4x3, 5x4 | 0% | 0% | 0% | 0% | 0% | 0% |
| ft06 6x6 | 0% (0.02s) | 0% (0.02s) | 3.6% | 3.6% | 0% (0.46s) | 0% |
| 8x5 | 0% (5.0s) | 0% (4.8s) | 12.6% | 15.6% | 1.7% (0.5s) | 0% |
| 8x8 | 10.4% | 10.4% | 8.3% | 9.0% | 2.7% (0.8s) | 1.4% |
| 10x5 | 32.2% | 32.2% | 9.4% | 18.1% | 1.1% (0.6s) | 0% |
| 10x10 | 38.0% | 32.9% | 17.1% | 19.0% | 11.3% (1.2s) | 8.9% |
| 15x5 | 0% (0.04s) | 0% (0.02s) | 15.7% | 14.7% | 0% (1.0s) | 0% |
| 15x10 | 19.9% | 14.4% | 14.4% | 14.4% | 3.7% (1.9s) | 2.8% |
| 20x5 | 0% (0.24s) | 0% (0.21s) | 10.2% | 10.2% | 0% (1.6s) | 0% |
| 20x10 | 24.5% | 13.5% | 13.5% | 13.5% | 0.5% (3.0s) | 0% |

Chi tiết đầy đủ (thời gian, số nút) ở `results/astar_variants.txt`, biểu đồ ở `results/astar_variants.png`.

### Bảng 3 – Khai thác heuristic của A\* (số nút mở rộng; không dùng UB; `*` = chứng minh tối ưu, `!` = hết giới hạn 300.000 nút)

| Bộ dữ liệu | Cmax tối ưu | Kết hợp job + máy | Chỉ theo máy | Chỉ theo job | h = 0 (UCS) |
|---|---|---|---|---|---|
| Ví dụ 3x3 | 11 | 13\* | 13\* | 29\* | 37\* |
| Xưởng cơ khí 4x3 | 19 | 12\* | 12\* | 118\* | 177\* |
| Ví dụ 5x4 | 23 | 39\* | 40\* | 1 205\* | 2 671\* |
| ft06 6x6 | 55 | **1 573\*** | 2 164\* | 190 024\* | 300 000! |
| Ngẫu nhiên 6x4 | 78 | 103\* | 109\* | 33 787\* | 62 590\* |
| Ngẫu nhiên 7x5 | 120 | 13 238\* | 13 417\* | 300 000! | 300 000! |
| Ngẫu nhiên 8x5 | 135 | 266 948\* | 268 219\* | 300 000! | 300 000! |

### Bảng 4 – Độ vững của kết luận: thêm 15 bài ngẫu nhiên khác (seed 2, 3, 4; `results/multi_seed.*`)

A\*: 300.000 nút / 30 s; CSA: N=30, 300 vòng, 5 lần chạy. "CSA = LB" = số lần CSA đạt đúng cận dưới, tức chắc chắn tối ưu.

| Kích thước | seed | LB | A\* Cmax | A\* chứng minh tối ưu | CSA best | CSA TB | CSA = LB |
|---|---|---|---|---|---|---|---|
| 8x8 | 2 / 3 / 4 | 142 / 148 / 116 | 180 / 179 / 135 | Chưa / Chưa / Chưa | 147 / 152 / 118 | 151.2 / 156.0 / 119.6 | 0/5 cả 3 bài |
| 10x10 | 2 / 3 / 4 | 154 / 159 / 142 | 191 / 203 / 187 | Chưa / Chưa / Chưa | 167 / 177 / 160 | 169.0 / 177.6 / 161.4 | 0/5 cả 3 bài |
| 15x10 | 2 / 3 / 4 | 188 / 200 / 194 | 241 / 264 / 229 | Chưa / Chưa / Chưa | 201 / 231 / 207 | 203.0 / 232.0 / 210.6 | 0/5 cả 3 bài |
| 15x5 | 2 / 3 / 4 | 190 / 193 / 184 | 216 / 200 / 184 | Chưa / Chưa / **Có** | 190 / 193 / 184 | 190.0 / 193.0 / 184.0 | **5/5 cả 3 bài** |
| 20x5 | 2 / 3 / 4 | 241 / 264 / 237 | 268\* / 271 / 240 | Chưa / Chưa / Chưa | 241 / 264 / 237 | 241.0 / 264.0 / 237.0 | **5/5 cả 3 bài** |

(\*) Bài này A\* dừng vì hết 30 giây (chưa tới 300.000 nút), nên Cmax có thể lệch vài đơn vị tùy tốc độ máy
(một lần chạy khác cho 270). Các bài còn lại dừng theo số nút nên kết quả lặp lại y hệt.

Tổng hợp: CSA (trung bình 5 lần) tốt hơn A\* ở **14/15 bài**, hòa 1 bài (15x5 seed 4, cả hai cùng tối ưu 184); A\* không thắng bài nào.

### Nhận xét

1. **Bài nhỏ** (≤ 6x6): A\* chứng minh được tối ưu trong chưa tới 0.1 giây; CSA cũng đạt tối ưu nhưng chậm hơn và không
   tự chứng minh được là tối ưu. Ở nhóm bài này **A\* là lựa chọn tốt hơn**.
   **Bài nhiều job, ít máy** (15x5, 20x5): ở Bảng 1 (seed = 1) A\* chứng minh tối ưu rất nhanh (0.02–0.2 s), nhưng
   **Bảng 4 cho thấy đó là trường hợp thuận lợi, không thể khái quát**: trên 6 bài khác cùng kích thước, A\* chỉ chứng
   minh được tối ưu 1/6 bài (15x5 seed 4); 5 bài còn lại chạm giới hạn và lệch 1.3–13.7% so với cận dưới. Trong khi đó
   CSA đạt **đúng cận dưới (tức tối ưu) ở cả 6 bài, 5/5 lần chạy**. Với dạng bài này, cận dưới theo máy rất chặt nên
   CSA dễ chạm tới; A\* chỉ hơn CSA khi nó kịp chứng minh tối ưu trong giới hạn.
2. **Bài "vuông"** (8x8, 10x10, 15x10, 20x10): số nút của A\* bùng nổ theo hàm mũ, chạm giới hạn 300.000 nút mà lời giải
   vẫn lệch 10–38% so với cận dưới. CSA chỉ lệch 0.5–11% trong 1–3 giây. Kết luận này **được Bảng 4 xác nhận**: trên
   9 bài vuông khác, CSA tốt hơn A\* cả 9/9 bài. Ở nhóm bài này **CSA tốt hơn hẳn**.
3. **Weighted A\*** không phải lúc nào cũng tốt hơn A\*:
   - Nhanh hơn rõ và cho Cmax tốt hơn A\* + UB ở **8x8, 10x5, 10x10** (0.1–1.9 s thay vì 6–8 s; ví dụ 10x5: 163 so với 197),
     nhưng vẫn kém CSA.
   - **Không cải thiện ở 15x10 và 20x10**: cũng chạm giới hạn 300.000 nút, Cmax y hệt A\* + UB (247 và 311) mà thời gian
     bằng hoặc còn chậm hơn (20x10: khoảng 20 s so với 15.5 s).
   - Trên các bài A\* giải được tối ưu (ft06, 8x5, 15x5, 20x5), Weighted A\* còn **tệ hơn** (lệch 3.6–15.7%), vì trọng số w
     làm thuật toán "tham lam" bỏ qua nhánh tối ưu.
4. **Tỉa nhánh bằng cận trên (UB)** hầu như **không làm giảm số nút mở rộng** trong các bảng này (ví dụ 8x5: 266.948 nút ở cả
   A\* thuần và A\* + UB; chỉ giảm ở bài rất nhỏ như 5x4: 39 → 0 vì lời giải tham lam đã đạt cận dưới). Tác dụng chính của UB là
   cho **lời giải dự phòng tốt hơn khi hết giới hạn**: 10x10: 32.9% so với 38.0%; 15x10: 14.4% so với 19.9%; 20x10: 13.5% so với 24.5%.
5. A\* và CSA **bổ trợ nhau**: cận dưới LB do A\* tính được dùng để chứng nhận rằng CSA đã đạt tối ưu ở 10x5 và 20x10 (Cmax = LB).
6. **Độ ổn định của CSA**: độ lệch chuẩn qua 10 lần chạy ≤ 2.5, nên kết quả ổn định.
7. **Heuristic là trái tim của A\*** (Bảng 3): cả 4 heuristic đều admissible nên khi chạy đủ lâu đều ra tối ưu, nhưng
   heuristic càng sát giá trị thật thì số nút càng ít. Trên ft06, h = 0 (tìm kiếm mù UCS) không giải nổi trong 300.000 nút,
   cận theo job cần 190.024 nút, cận kết hợp chỉ cần 1.573 nút (ít hơn khoảng 120 lần). Cận theo máy đóng góp nhiều nhất
   vì với JSSP nút thắt cổ chai thường nằm ở máy bận nhất.
8. **Tham số CSA** (`results/csa_parameters.txt`, bài 10x10): fl = 1.5, AP = 0.05 tốt nhất (TB 174.4). fl = 0.5 thì hội tụ
   sớm (TB ≈ 179–185), fl = 2.5 thì bước nhảy gần như ngẫu nhiên (TB ≈ 185), AP = 0.4 thì khám phá quá nhiều.
