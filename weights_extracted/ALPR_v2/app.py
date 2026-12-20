import os
import sys

if sys.stdout is None:
    sys.stdout = open("debug_run.txt", "a", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open("debug_run.txt", "a", encoding="utf-8")

import io
import time
import queue
import threading
import importlib
from collections import Counter
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageGrab
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.chart import BarChart, PieChart, Reference

IS_FROZEN = getattr(sys, "frozen", False)
BUNDLE_DIR = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.dirname(sys.executable) if IS_FROZEN else os.path.dirname(os.path.abspath(__file__))

if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)
if BUNDLE_DIR not in sys.path:
    sys.path.insert(0, BUNDLE_DIR)

import alpr_engine
if not IS_FROZEN:
    importlib.reload(alpr_engine)

DEFAULT_CONF = 0.45
DEFAULT_MIN_AREA_RATIO = 0.0005
MODEL_PATH = "plate_yolov8.pt"

FAIL_TEXT = "Không nhận diện thành công"


def _imread_unicode(path: str):
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _imwrite_unicode(path: str, img_bgr: np.ndarray) -> bool:
    try:
        ext = os.path.splitext(path)[1] or ".jpg"
        ok, buf = cv2.imencode(ext, img_bgr)
        if ok:
            buf.tofile(path)
        return ok
    except Exception:
        return False


def _format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins = int(seconds // 60)
    secs = seconds % 60
    if mins < 60:
        return f"{mins:02d}:{secs:04.1f}s"
    hours = mins // 60
    rem_mins = mins % 60
    return f"{hours:02d}:{rem_mins:02d}:{secs:04.1f}s"


def _extract_plate_crops(img_bgr: np.ndarray, results) -> list:
    h, w = img_bgr.shape[:2]
    cropped_list = []
    for r in results:
        flat_crop = getattr(r, "crop_img", None)
        if flat_crop is not None and isinstance(flat_crop, np.ndarray) and flat_crop.size > 0:
            crop_bgr = flat_crop.copy()
        else:
            x1, y1, bw, bh = r.bbox
            cx1 = max(0, int(x1))
            cy1 = max(0, int(y1))
            cx2 = min(w, int(x1 + bw))
            cy2 = min(h, int(y1 + bh))
            if cx2 > cx1 and cy2 > cy1:
                crop_bgr = img_bgr[cy1:cy2, cx1:cx2].copy()
            else:
                crop_bgr = np.zeros((40, 120, 3), dtype=np.uint8)
        cropped_list.append((r, crop_bgr))
    return cropped_list


def _cv2_to_photo(img_bgr: np.ndarray, max_w: int, max_h: int) -> ImageTk.PhotoImage:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(max_w / max(w, 1), max_h / max(h, 1))
    if scale != 1.0:
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=interp)
    pil_img = Image.fromarray(rgb)
    return ImageTk.PhotoImage(pil_img)


def _create_province_chart_image(province_counter: Counter, width_px: int = 640, height_px: int = 340):
    plt.close("all")
    if not province_counter:
        return None

    sorted_items = sorted(province_counter.items(), key=lambda x: (x[1], x[0]))
    if len(sorted_items) > 16:
        sorted_items = sorted_items[-16:]
    provinces = [item[0] for item in sorted_items]
    counts = [item[1] for item in sorted_items]

    dpi = 100
    fig, ax = plt.subplots(figsize=(max(5.0, width_px / dpi), max(3.0, height_px / dpi)), dpi=dpi)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")

    bars = ax.barh(provinces, counts, color="#2563EB", height=0.60, edgecolor="#1D4ED8")
    ax.set_xlabel("Số lượng biển số", fontsize=9, fontweight="bold", color="#334155")
    ax.set_title("Phân bố biển số theo Tỉnh / Thành phố", fontsize=11, fontweight="bold", pad=10, color="#0F172A")
    ax.tick_params(axis="both", labelsize=9, colors="#334155")
    ax.grid(axis="x", linestyle="--", alpha=0.5, color="#CBD5E1")
    ax.set_axisbelow(True)

    max_val = max(counts) if counts else 1
    ax.set_xlim(0, max_val * 1.18)

    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_width() + max_val * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{count}",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color="#0F172A",
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    pil_img = Image.open(buf)
    return ImageTk.PhotoImage(pil_img)


def _export_to_excel(
    xlsx_path: str,
    table_rows: list,
    province_counter: Counter,
    processed_imgs: int,
    total_imgs: int,
    success_imgs: int,
    total_plates: int,
    failed_files: list,
    elapsed_sec: float,
) -> str:
    wb = Workbook()

    header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    sub_header_fill = PatternFill(start_color="1D4ED8", end_color="1D4ED8", fill_type="solid")
    zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    fail_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")

    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    title_font = Font(name="Calibri", size=14, bold=True, color="0F172A")
    bold_font = Font(name="Calibri", size=11, bold=True, color="0F172A")
    regular_font = Font(name="Calibri", size=11, color="0F172A")
    fail_font = Font(name="Calibri", size=11, bold=True, color="991B1B")

    thin_side = Side(border_style="thin", color="CBD5E1")
    grid_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    ws_detail = wb.active
    ws_detail.title = "Chi tiết biển số"
    ws_detail.views.sheetView[0].showGridLines = True

    headers = ["STT", "Tên file", "Biển số", "Tỉnh / Thành phố"]
    ws_detail.append(headers)
    ws_detail.row_dimensions[1].height = 28

    for col_idx in range(1, len(headers) + 1):
        cell = ws_detail.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = grid_border

    for idx, row in enumerate(table_rows, start=1):
        excel_row = [idx] + list(row)
        ws_detail.append(excel_row)
        r_num = idx + 1
        ws_detail.row_dimensions[r_num].height = 22
        is_failed = (row[1] == FAIL_TEXT)

        for c_idx in range(1, len(headers) + 1):
            cell = ws_detail.cell(row=r_num, column=c_idx)
            cell.border = grid_border
            if is_failed:
                cell.fill = fail_fill
                cell.font = fail_font
            else:
                cell.font = bold_font if c_idx == 3 else regular_font
                if idx % 2 == 0:
                    cell.fill = zebra_fill

            if c_idx in (1, 3):
                cell.alignment = Alignment(horizontal="center", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")

    ws_detail.freeze_panes = "A2"
    ws_detail.auto_filter.ref = f"A1:D{max(1, len(table_rows) + 1)}"

    for i, width in enumerate([8, 24, 18, 26], start=1):
        ws_detail.column_dimensions[get_column_letter(i)].width = width

    ws_stat = wb.create_sheet(title="Thống kê & Biểu đồ")
    ws_stat.views.sheetView[0].showGridLines = True

    ws_stat["A1"] = "BÁO CÁO THỐNG KÊ NHẬN DIỆN BIỂN SỐ XE"
    ws_stat["A1"].font = title_font
    ws_stat.row_dimensions[1].height = 30

    ws_stat["A3"] = "Chỉ số thống kê"
    ws_stat["B3"] = "Giá trị"
    ws_stat.row_dimensions[3].height = 25
    for c_idx in (1, 2):
        cell = ws_stat.cell(row=3, column=c_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = grid_border

    rate = round((success_imgs / processed_imgs * 100.0), 1) if processed_imgs > 0 else 0.0
    avg_time = round((elapsed_sec / processed_imgs), 2) if processed_imgs > 0 else 0.0
    overview_rows = [
        ("Tổng số ảnh trong thư mục", total_imgs),
        ("Số ảnh đã xử lý", processed_imgs),
        ("Số ảnh nhận diện được", success_imgs),
        ("Số ảnh không nhận diện được", len(failed_files)),
        ("Tổng số biển số quét được", total_plates),
        ("Tỷ lệ nhận diện thành công (%)", rate),
        ("Tổng thời gian duyệt", _format_duration(elapsed_sec)),
        ("Tốc độ xử lý trung bình (giây/ảnh)", avg_time),
    ]
    for offset, (label, val) in enumerate(overview_rows, start=4):
        ws_stat.row_dimensions[offset].height = 21
        c1 = ws_stat.cell(row=offset, column=1, value=label)
        c2 = ws_stat.cell(row=offset, column=2, value=val)
        c1.font = regular_font
        c2.font = bold_font
        c1.alignment = Alignment(horizontal="left", vertical="center")
        c2.alignment = Alignment(horizontal="center", vertical="center")
        c1.border = grid_border
        c2.border = grid_border
        if offset % 2 == 1:
            c1.fill = zebra_fill
            c2.fill = zebra_fill

    if processed_imgs > 0:
        pie = PieChart()
        pie.title = "Tỷ lệ ảnh nhận diện được biển số"
        pie_data = Reference(ws_stat, min_col=2, min_row=5, max_row=7)
        pie_cats = Reference(ws_stat, min_col=1, min_row=6, max_row=7)
        pie.add_data(pie_data, titles_from_data=True)
        pie.set_categories(pie_cats)
        pie.width = 13
        pie.height = 8.5
        ws_stat.add_chart(pie, "D3")

    prov_start_row = 14
    ws_stat.cell(row=prov_start_row, column=1, value="Tỉnh / Thành phố")
    ws_stat.cell(row=prov_start_row, column=2, value="Số lượng biển số")
    ws_stat.row_dimensions[prov_start_row].height = 25
    for c_idx in (1, 2):
        cell = ws_stat.cell(row=prov_start_row, column=c_idx)
        cell.fill = sub_header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = grid_border

    sorted_provs = sorted(province_counter.items(), key=lambda x: (-x[1], x[0]))
    if sorted_provs:
        for idx, (prov_name, cnt) in enumerate(sorted_provs, start=prov_start_row + 1):
            ws_stat.row_dimensions[idx].height = 21
            c1 = ws_stat.cell(row=idx, column=1, value=prov_name)
            c2 = ws_stat.cell(row=idx, column=2, value=cnt)
            c1.font = regular_font
            c2.font = bold_font
            c1.alignment = Alignment(horizontal="left", vertical="center")
            c2.alignment = Alignment(horizontal="center", vertical="center")
            c1.border = grid_border
            c2.border = grid_border
            if idx % 2 == 0:
                c1.fill = zebra_fill
                c2.fill = zebra_fill

        prov_end_row = prov_start_row + len(sorted_provs)

        bar = BarChart()
        bar.type = "col"
        bar.style = 10
        bar.title = "Thống kê số lượng biển số theo Tỉnh / Thành phố"
        bar.x_axis.title = "Tỉnh / Thành phố"
        bar.y_axis.title = "Số lượng biển số"
        bar.x_axis.delete = False
        bar.y_axis.delete = False
        bar.legend = None

        bar_data = Reference(ws_stat, min_col=2, min_row=prov_start_row, max_row=prov_end_row)
        bar_cats = Reference(ws_stat, min_col=1, min_row=prov_start_row + 1, max_row=prov_end_row)
        bar.add_data(bar_data, titles_from_data=True)
        bar.set_categories(bar_cats)
        bar.width = 18
        bar.height = 10.5
        ws_stat.add_chart(bar, "D18")
    else:
        prov_end_row = prov_start_row + 1
        ws_stat.cell(row=prov_end_row, column=1, value="Chưa có dữ liệu").border = grid_border
        ws_stat.cell(row=prov_end_row, column=2, value=0).border = grid_border

    fail_start_row = prov_end_row + 3
    ws_stat.cell(row=fail_start_row, column=1, value="STT")
    ws_stat.cell(row=fail_start_row, column=2, value="Tên ảnh không nhận diện được")
    ws_stat.row_dimensions[fail_start_row].height = 25
    for c_idx in (1, 2):
        cell = ws_stat.cell(row=fail_start_row, column=c_idx)
        cell.fill = PatternFill(start_color="991B1B", end_color="991B1B", fill_type="solid")
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = grid_border

    if failed_files:
        for i, fname in enumerate(failed_files, start=1):
            r_idx = fail_start_row + i
            ws_stat.row_dimensions[r_idx].height = 21
            c1 = ws_stat.cell(row=r_idx, column=1, value=i)
            c2 = ws_stat.cell(row=r_idx, column=2, value=fname)
            c1.font = regular_font
            c2.font = fail_font
            c1.fill = fail_fill
            c2.fill = fail_fill
            c1.alignment = Alignment(horizontal="center", vertical="center")
            c2.alignment = Alignment(horizontal="left", vertical="center")
            c1.border = grid_border
            c2.border = grid_border
    else:
        r_idx = fail_start_row + 1
        ws_stat.cell(row=r_idx, column=1, value="-").border = grid_border
        ws_stat.cell(row=r_idx, column=2, value="Tất cả ảnh đều quét thành công").border = grid_border

    ws_stat.column_dimensions["A"].width = 34
    ws_stat.column_dimensions["B"].width = 28

    try:
        wb.save(xlsx_path)
        return xlsx_path
    except PermissionError:
        base_no_ext, ext = os.path.splitext(xlsx_path)
        alt_path = f"{base_no_ext}_{int(time.time())}{ext}"
        wb.save(alt_path)
        return alt_path


class CroppedPlatesStrip(ttk.Frame):
    def __init__(self, parent, height: int = 148, on_copy_plate=None):
        super().__init__(parent)
        self._photo_refs = []
        self._on_copy_plate = on_copy_plate

        self.canvas = tk.Canvas(
            self,
            height=height,
            bg="#F1F5F9",
            highlightthickness=1,
            highlightbackground="#CBD5E1",
        )
        self.h_scroll = ttk.Scrollbar(self, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(xscrollcommand=self.h_scroll.set)

        self.inner = tk.Frame(self.canvas, bg="#F1F5F9")
        self.canvas_win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.pack(fill="x", expand=True)
        self.h_scroll.pack(fill="x")

        self.show_empty("Chưa có biển số được cắt ra")

    def clear(self):
        for w in self.inner.winfo_children():
            w.destroy()
        self._photo_refs.clear()

    def show_empty(self, msg: str):
        self.clear()
        lbl = tk.Label(
            self.inner,
            text=msg,
            bg="#F1F5F9",
            fg="#64748B",
            font=("Segoe UI", 10, "italic"),
            padx=20,
            pady=48,
        )
        lbl.pack()

    def set_crops(self, crops_with_res: list, extra_labels: list = None):
        self.clear()
        if not crops_with_res:
            self.show_empty("Không nhận diện thành công")
            return

        for idx, (res, crop_bgr) in enumerate(crops_with_res):
            card = tk.Frame(
                self.inner,
                bg="#FFFFFF",
                bd=1,
                relief="solid",
                highlightbackground="#CBD5E1",
                padx=8,
                pady=6,
                cursor="hand2",
            )
            card.pack(side="left", padx=6, pady=6)

            photo = _cv2_to_photo(crop_bgr, max_w=200, max_h=88)
            self._photo_refs.append(photo)

            img_lbl = tk.Label(card, image=photo, bg="#0F172A", cursor="hand2")
            img_lbl.pack()

            plate_lbl = tk.Label(
                card,
                text=res.formatted,
                bg="#FFFFFF",
                fg="#1D4ED8",
                font=("Segoe UI", 11, "bold"),
                cursor="hand2",
            )
            plate_lbl.pack(pady=(4, 0))

            sub_text = res.province or "Không rõ"
            if extra_labels and idx < len(extra_labels):
                sub_text = f"{extra_labels[idx]} • {sub_text}"

            info_lbl = tk.Label(
                card,
                text=sub_text,
                bg="#FFFFFF",
                fg="#475569",
                font=("Segoe UI", 8),
                cursor="hand2",
            )
            info_lbl.pack()

            if self._on_copy_plate:
                for w in (card, img_lbl, plate_lbl, info_lbl):
                    w.bind("<Button-1>", lambda _e, p=res.formatted: self._on_copy_plate(p))


class ALPRDesktopApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Hệ thống Nhận diện Biển số xe Việt Nam (ALPR Desktop)")
        self.root.geometry("1360x840")
        self.root.minsize(1140, 720)
        self.root.configure(bg="#F1F5F9")

        self.ui_queue = queue.Queue()
        self.alpr = None
        self.model_ready = False

        self.single_img_bgr = None
        self.webcam_running = False
        self.webcam_cap = None
        self._tab1_in_photo = None
        self._tab1_out_photo = None

        self.stop_folder_flag = False
        self.folder_scanning = False
        self.folder_records = {}
        self.folder_all_rows = []
        self.last_xlsx_path = None
        self._tab2_preview_photo = None
        self._tab2_chart_photo = None

        self.stop_video_flag = False
        self.video_running = False
        self.video_path = None
        self._tab3_frame_photo = None

        self._setup_styles()
        self._build_ui()

        self.root.bind("<Control-v>", self._on_paste_clipboard)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        threading.Thread(target=self._init_alpr_worker, daemon=True).start()
        self.root.after(50, self._poll_queue)

    def _setup_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure("TFrame", background="#F1F5F9")
        style.configure("Panel.TFrame", background="#FFFFFF")
        style.configure("Header.TFrame", background="#0F172A")
        style.configure("TLabel", background="#F1F5F9", foreground="#0F172A", font=("Segoe UI", 10))
        style.configure("Title.TLabel", background="#0F172A", foreground="#FFFFFF", font=("Segoe UI", 14, "bold"))
        style.configure("SubTitle.TLabel", background="#0F172A", foreground="#94A3B8", font=("Segoe UI", 9))

        style.configure("TLabelframe", background="#FFFFFF", bordercolor="#CBD5E1", relief="solid")
        style.configure("TLabelframe.Label", background="#FFFFFF", foreground="#0F172A", font=("Segoe UI", 10, "bold"))

        style.configure(
            "Primary.TButton",
            font=("Segoe UI", 10, "bold"),
            padding=(14, 7),
            background="#2563EB",
            foreground="#FFFFFF",
        )
        style.map("Primary.TButton", background=[("active", "#1D4ED8"), ("disabled", "#94A3B8")])

        style.configure(
            "Stop.TButton",
            font=("Segoe UI", 10, "bold"),
            padding=(14, 7),
            background="#DC2626",
            foreground="#FFFFFF",
        )
        style.map("Stop.TButton", background=[("active", "#B91C1C"), ("disabled", "#94A3B8")])

        style.configure(
            "Success.TButton",
            font=("Segoe UI", 10, "bold"),
            padding=(12, 7),
            background="#16A34A",
            foreground="#FFFFFF",
        )
        style.map("Success.TButton", background=[("active", "#15803D"), ("disabled", "#94A3B8")])

        style.configure("Secondary.TButton", font=("Segoe UI", 10), padding=(10, 6))

        style.configure("TNotebook", background="#F1F5F9", tabmargins=[8, 6, 8, 0])
        style.configure("TNotebook.Tab", font=("Segoe UI", 10, "bold"), padding=(16, 8))
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#FFFFFF"), ("!selected", "#E2E8F0")],
            foreground=[("selected", "#1D4ED8"), ("!selected", "#475569")],
        )

        style.configure("Treeview", font=("Segoe UI", 10), rowheight=27, background="#FFFFFF", fieldbackground="#FFFFFF")
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"), background="#E2E8F0", foreground="#0F172A")
        style.map("Treeview", background=[("selected", "#DBEAFE")], foreground=[("selected", "#1E3A8A")])

    def _init_alpr_worker(self):
        try:
            engine = alpr_engine.MultiPlateALPR(
                model_path=MODEL_PATH,
                conf=DEFAULT_CONF,
                min_area_ratio=DEFAULT_MIN_AREA_RATIO,
            )
            self.ui_queue.put(("model_loaded", engine))
        except Exception as e:
            self.ui_queue.put(("model_error", f"{type(e).__name__}: {e}"))

    def _copy_plate_to_clipboard(self, plate_text: str):
        if not plate_text or plate_text == FAIL_TEXT:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(plate_text)
        self.var_toast.set(f"Đã sao chép: {plate_text}")
        self.root.after(2500, lambda: self.var_toast.set(""))

    def _bind_tree_copy(self, tree: ttk.Treeview, plate_col_index: int):
        menu = tk.Menu(self.root, tearoff=0)
        menu.add_command(
            label="Sao chép biển số",
            command=lambda: self._copy_selected_tree_plate(tree, plate_col_index),
        )

        def _on_right_click(event):
            row_id = tree.identify_row(event.y)
            if row_id:
                tree.selection_set(row_id)
                menu.tk_popup(event.x_root, event.y_root)

        tree.bind("<Button-3>", _on_right_click)
        tree.bind("<Double-1>", lambda _e: self._copy_selected_tree_plate(tree, plate_col_index))

    def _copy_selected_tree_plate(self, tree: ttk.Treeview, col_idx: int):
        sel = tree.selection()
        if not sel:
            return
        vals = tree.item(sel[0], "values")
        if vals and len(vals) > col_idx:
            self._copy_plate_to_clipboard(str(vals[col_idx]))

    def _build_ui(self):
        hdr = ttk.Frame(self.root, style="Header.TFrame", padding=(18, 10))
        hdr.pack(fill="x")

        left_hdr = ttk.Frame(hdr, style="Header.TFrame")
        left_hdr.pack(side="left")
        ttk.Label(left_hdr, text="HỆ THỐNG NHẬN DIỆN BIỂN SỐ XE VIỆT NAM (ALPR DESKTOP)", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            left_hdr,
            text="YOLO-Segmentation nắn thẳng tự động • Nhận diện 1 dòng & 2 dòng • Xuất báo cáo Excel",
            style="SubTitle.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        right_hdr = ttk.Frame(hdr, style="Header.TFrame")
        right_hdr.pack(side="right")

        self.var_toast = tk.StringVar(value="")
        tk.Label(
            right_hdr,
            textvariable=self.var_toast,
            bg="#0F172A",
            fg="#38BDF8",
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left", padx=(0, 14))

        self.lbl_engine_status = tk.Label(
            right_hdr,
            text="Đang khởi tạo AI...",
            bg="#D97706",
            fg="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
        )
        self.lbl_engine_status.pack(side="left")

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=12, pady=(4, 12))

        self.tab_single = ttk.Frame(self.notebook, padding=10)
        self.tab_folder = ttk.Frame(self.notebook, padding=10)
        self.tab_video = ttk.Frame(self.notebook, padding=10)

        self.notebook.add(self.tab_single, text="  Nhận diện Ảnh & Webcam  ")
        self.notebook.add(self.tab_folder, text="  Quét thư mục trên máy tính  ")
        self.notebook.add(self.tab_video, text="  Nhận diện Video  ")

        self._build_tab_single()
        self._build_tab_folder()
        self._build_tab_video()

    def _build_tab_single(self):
        top_bar = ttk.Frame(self.tab_single)
        top_bar.pack(fill="x", pady=(0, 8))

        ttk.Button(top_bar, text="Chọn ảnh từ máy...", style="Secondary.TButton", command=self._choose_single_image).pack(side="left", padx=(0, 6))
        ttk.Button(top_bar, text="Dán ảnh (Ctrl+V)", style="Secondary.TButton", command=self._on_paste_clipboard).pack(side="left", padx=(0, 6))
        self.btn_webcam = ttk.Button(top_bar, text="Bật Webcam", style="Secondary.TButton", command=self._toggle_webcam)
        self.btn_webcam.pack(side="left", padx=(0, 6))
        self.btn_capture = ttk.Button(top_bar, text="Chụp & Nhận diện", style="Secondary.TButton", command=self._capture_webcam, state="disabled")
        self.btn_capture.pack(side="left", padx=(0, 12))

        self.btn_run_single = ttk.Button(top_bar, text="Nhận diện biển số", style="Primary.TButton", command=self._run_single_image)
        self.btn_run_single.pack(side="left")

        self.var_status1 = tk.StringVar(value="Sẵn sàng. Chọn ảnh, dán từ clipboard (Ctrl+V) hoặc bật Webcam.")
        ttk.Label(top_bar, textvariable=self.var_status1, foreground="#1D4ED8", font=("Segoe UI", 10, "bold")).pack(side="right")

        mid_pane = ttk.PanedWindow(self.tab_single, orient="horizontal")
        mid_pane.pack(fill="both", expand=True)

        left_box = ttk.LabelFrame(mid_pane, text=" Ảnh đầu vào ", padding=8)
        right_box = ttk.LabelFrame(mid_pane, text=" Ảnh kết quả & Biển số đã nắn phẳng ", padding=8)
        mid_pane.add(left_box, weight=1)
        mid_pane.add(right_box, weight=1)

        self.lbl_in_img = tk.Label(
            left_box,
            text="Chưa có ảnh đầu vào\n(Bấm 'Chọn ảnh từ máy' hoặc nhấn Ctrl+V để dán ảnh)",
            bg="#0F172A",
            fg="#94A3B8",
            font=("Segoe UI", 10),
        )
        self.lbl_in_img.pack(fill="both", expand=True)

        self.lbl_out_img = tk.Label(
            right_box,
            text="Kết quả nhận diện sẽ hiển thị tại đây",
            bg="#0F172A",
            fg="#94A3B8",
            font=("Segoe UI", 10),
        )
        self.lbl_out_img.pack(fill="both", expand=True)

        crop_hdr = ttk.Label(
            right_box,
            text="Biển số đã cắt & nắn thẳng (bấm vào thẻ để sao chép):",
            font=("Segoe UI", 10, "bold"),
            foreground="#1D4ED8",
            background="#FFFFFF",
        )
        crop_hdr.pack(anchor="w", pady=(8, 3))
        self.strip_tab1 = CroppedPlatesStrip(right_box, height=146, on_copy_plate=self._copy_plate_to_clipboard)
        self.strip_tab1.pack(fill="x")

        bot_box = ttk.LabelFrame(self.tab_single, text=" Chi tiết biển số nhận diện được (nháy đúp hoặc chuột phải để sao chép) ", padding=6)
        bot_box.pack(fill="x", pady=(8, 0))

        cols = ("stt", "plate", "province", "kind")
        self.tree_single = ttk.Treeview(bot_box, columns=cols, show="headings", height=4)
        self.tree_single.heading("stt", text="STT")
        self.tree_single.heading("plate", text="Biển số")
        self.tree_single.heading("province", text="Tỉnh / Thành phố")
        self.tree_single.heading("kind", text="Loại biển")

        self.tree_single.column("stt", width=60, anchor="center")
        self.tree_single.column("plate", width=200, anchor="center")
        self.tree_single.column("province", width=280, anchor="w")
        self.tree_single.column("kind", width=140, anchor="center")
        self.tree_single.tag_configure("even", background="#F8FAFC")
        self.tree_single.tag_configure("odd", background="#FFFFFF")
        self.tree_single.pack(fill="x")
        self._bind_tree_copy(self.tree_single, plate_col_index=1)

    def _set_single_input_image(self, img_bgr: np.ndarray, auto_run: bool = True):
        self.single_img_bgr = img_bgr
        self._tab1_in_photo = _cv2_to_photo(img_bgr, max_w=600, max_h=380)
        self.lbl_in_img.configure(image=self._tab1_in_photo, text="")
        if auto_run:
            self._run_single_image()

    def _choose_single_image(self):
        if self.webcam_running:
            self._stop_webcam()
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Chọn ảnh biển số xe",
            filetypes=[("File ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tất cả", "*.*")],
        )
        if not path:
            return
        img_bgr = _imread_unicode(path)
        if img_bgr is None:
            messagebox.showerror("Lỗi đọc ảnh", f"Không thể mở file ảnh:\n{path}", parent=self.root)
            return
        self._set_single_input_image(img_bgr, auto_run=True)

    def _on_paste_clipboard(self, event=None):
        if self.notebook.index(self.notebook.select()) != 0:
            return
        try:
            clip = ImageGrab.grabclipboard()
            if isinstance(clip, Image.Image):
                if self.webcam_running:
                    self._stop_webcam()
                rgb = np.array(clip.convert("RGB"))
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                self._set_single_input_image(bgr, auto_run=True)
            elif isinstance(clip, list) and clip:
                first_path = clip[0]
                if os.path.isfile(first_path):
                    img_bgr = _imread_unicode(first_path)
                    if img_bgr is not None:
                        if self.webcam_running:
                            self._stop_webcam()
                        self._set_single_input_image(img_bgr, auto_run=True)
        except Exception:
            pass

    def _toggle_webcam(self):
        if self.webcam_running:
            self._stop_webcam()
        else:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                messagebox.showerror("Webcam", "Không tìm thấy hoặc không thể mở Webcam.", parent=self.root)
                return
            self.webcam_cap = cap
            self.webcam_running = True
            self.btn_webcam.configure(text="Tắt Webcam")
            self.btn_capture.configure(state="normal")
            self.var_status1.set("Webcam đang bật — Bấm 'Chụp & Nhận diện' để quét.")
            self._update_webcam_frame()

    def _update_webcam_frame(self):
        if not self.webcam_running or self.webcam_cap is None:
            return
        ret, frame = self.webcam_cap.read()
        if ret:
            self.single_img_bgr = frame
            self._tab1_in_photo = _cv2_to_photo(frame, max_w=600, max_h=380)
            self.lbl_in_img.configure(image=self._tab1_in_photo, text="")
        self.root.after(30, self._update_webcam_frame)

    def _capture_webcam(self):
        if self.single_img_bgr is not None:
            self._run_single_image()

    def _stop_webcam(self):
        self.webcam_running = False
        if self.webcam_cap is not None:
            try:
                self.webcam_cap.release()
            except Exception:
                pass
            self.webcam_cap = None
        self.btn_webcam.configure(text="Bật Webcam")
        self.btn_capture.configure(state="disabled")

    def _run_single_image(self):
        if not self.model_ready or self.alpr is None:
            messagebox.showinfo("Đang khởi tạo", "Mô hình AI đang tải, vui lòng đợi vài giây.", parent=self.root)
            return
        if self.single_img_bgr is None:
            messagebox.showwarning("Chưa có ảnh", "Vui lòng chọn ảnh, dán ảnh (Ctrl+V) hoặc bật Webcam trước.", parent=self.root)
            return

        self.var_status1.set("Đang nhận diện biển số...")
        img_copy = self.single_img_bgr.copy()

        def _worker():
            t0 = time.perf_counter()
            self.alpr.conf = DEFAULT_CONF
            self.alpr.min_area_ratio = DEFAULT_MIN_AREA_RATIO
            results, vis_bgr = self.alpr.process_image(img_copy)
            crops = _extract_plate_crops(img_copy, results)
            elapsed = time.perf_counter() - t0
            self.ui_queue.put(("single_done", (results, vis_bgr, crops, elapsed)))

        threading.Thread(target=_worker, daemon=True).start()

    def _build_tab_folder(self):
        ctrl = ttk.Frame(self.tab_folder)
        ctrl.pack(fill="x", pady=(0, 8))

        default_in = r"D:\xla\anhtesst" if os.path.isdir(r"D:\xla\anhtesst") else os.path.join(APP_DIR, "anh_test")
        ttk.Label(ctrl, text="Thư mục ảnh vào:", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.var_in_dir = tk.StringVar(value=default_in)
        ttk.Entry(ctrl, textvariable=self.var_in_dir, width=42).grid(row=0, column=1, sticky="ew", padx=(0, 4))
        ttk.Button(ctrl, text="Chọn...", style="Secondary.TButton", command=lambda: self._browse_dir(self.var_in_dir)).grid(row=0, column=2, padx=(0, 14))

        ttk.Label(ctrl, text="Thư mục kết quả:", font=("Segoe UI", 10, "bold")).grid(row=0, column=3, sticky="w", padx=(0, 6))
        self.var_out_dir = tk.StringVar(value=os.path.join(APP_DIR, "ket_qua"))
        ttk.Entry(ctrl, textvariable=self.var_out_dir, width=42).grid(row=0, column=4, sticky="ew", padx=(0, 4))
        ttk.Button(ctrl, text="Chọn...", style="Secondary.TButton", command=lambda: self._browse_dir(self.var_out_dir)).grid(row=0, column=5)

        ctrl.columnconfigure(1, weight=1)
        ctrl.columnconfigure(4, weight=1)

        btn_row = ttk.Frame(self.tab_folder)
        btn_row.pack(fill="x", pady=(0, 8))

        self.btn_scan_folder = ttk.Button(btn_row, text="Quét toàn bộ thư mục", style="Primary.TButton", command=self._start_folder_scan)
        self.btn_scan_folder.pack(side="left", padx=(0, 6))

        self.btn_stop_folder = ttk.Button(btn_row, text="Dừng quét", style="Stop.TButton", command=self._stop_folder_scan, state="disabled")
        self.btn_stop_folder.pack(side="left", padx=(0, 12))

        self.btn_open_out = ttk.Button(btn_row, text="Mở thư mục kết quả", style="Secondary.TButton", command=self._open_output_folder)
        self.btn_open_out.pack(side="left", padx=(0, 6))

        self.btn_open_xlsx = ttk.Button(btn_row, text="Mở file Excel (.XLSX)", style="Success.TButton", command=self._open_excel_file, state="disabled")
        self.btn_open_xlsx.pack(side="left", padx=(0, 12))

        self.var_status2 = tk.StringVar(value="Sẵn sàng quét thư mục ảnh.")
        ttk.Label(btn_row, textvariable=self.var_status2, foreground="#1D4ED8", font=("Segoe UI", 10, "bold")).pack(side="right")

        main_pane = ttk.PanedWindow(self.tab_folder, orient="horizontal")
        main_pane.pack(fill="both", expand=True)

        left_sub = ttk.Notebook(main_pane)
        main_pane.add(left_sub, weight=3)

        tab_list = ttk.Frame(left_sub, padding=8)
        tab_stats = ttk.Frame(left_sub, padding=8)
        left_sub.add(tab_list, text=" Danh sách ảnh & Biển số ")
        left_sub.add(tab_stats, text=" Thống kê & Biểu đồ ")

        flt_bar = ttk.Frame(tab_list)
        flt_bar.pack(fill="x", pady=(0, 6))
        ttk.Label(flt_bar, text="Lọc hiển thị:").pack(side="left", padx=(0, 6))
        self.var_filter = tk.StringVar(value="ALL")
        for text, val in [("Tất cả", "ALL"), ("Nhận diện được", "OK"), ("Không nhận diện được", "FAIL")]:
            ttk.Radiobutton(flt_bar, text=text, variable=self.var_filter, value=val, command=self._refresh_folder_tree).pack(side="left", padx=(0, 10))

        ttk.Label(flt_bar, text="Tìm tên file / biển số:").pack(side="left", padx=(10, 4))
        self.var_search = tk.StringVar()
        self.var_search.trace_add("write", lambda *_: self._refresh_folder_tree())
        ttk.Entry(flt_bar, textvariable=self.var_search, width=22).pack(side="left")

        tree_wrap = ttk.Frame(tab_list)
        tree_wrap.pack(fill="both", expand=True)

        f_cols = ("stt", "fname", "plate", "province")
        self.tree_folder = ttk.Treeview(tree_wrap, columns=f_cols, show="headings")
        self.tree_folder.heading("stt", text="STT")
        self.tree_folder.heading("fname", text="Tên file")
        self.tree_folder.heading("plate", text="Biển số")
        self.tree_folder.heading("province", text="Tỉnh / Thành phố")

        self.tree_folder.column("stt", width=52, anchor="center")
        self.tree_folder.column("fname", width=170, anchor="w")
        self.tree_folder.column("plate", width=160, anchor="center")
        self.tree_folder.column("province", width=220, anchor="w")

        self.tree_folder.tag_configure("fail", background="#FEE2E2", foreground="#991B1B")
        self.tree_folder.tag_configure("ok_even", background="#F8FAFC", foreground="#0F172A")
        self.tree_folder.tag_configure("ok_odd", background="#FFFFFF", foreground="#0F172A")

        y_scroll = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.tree_folder.yview)
        self.tree_folder.configure(yscrollcommand=y_scroll.set)
        self.tree_folder.pack(side="left", fill="both", expand=True)
        y_scroll.pack(side="right", fill="y")

        self.tree_folder.bind("<<TreeviewSelect>>", self._on_select_folder_row)
        self._bind_tree_copy(self.tree_folder, plate_col_index=2)

        kpi_row = tk.Frame(tab_stats, bg="#F1F5F9")
        kpi_row.pack(fill="x", pady=(0, 8))
        self.var_kpi_imgs = tk.StringVar(value="0 / 0")
        self.var_kpi_plates = tk.StringVar(value="0")
        self.var_kpi_rate = tk.StringVar(value="0.0%")
        self.var_kpi_speed = tk.StringVar(value="0.0s")

        kpi_specs = [
            ("ẢNH ĐÃ QUÉT", self.var_kpi_imgs, "#1D4ED8"),
            ("BIỂN SỐ QUÉT ĐƯỢC", self.var_kpi_plates, "#15803D"),
            ("TỶ LỆ THÀNH CÔNG", self.var_kpi_rate, "#0F766E"),
            ("THỜI GIAN XỬ LÝ", self.var_kpi_speed, "#7C3AED"),
        ]
        for idx, (title_k, var_k, color_k) in enumerate(kpi_specs):
            card = tk.Frame(kpi_row, bg="#FFFFFF", bd=1, relief="solid", padx=10, pady=8)
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0))
            kpi_row.columnconfigure(idx, weight=1)
            tk.Label(card, text=title_k, bg="#FFFFFF", fg="#64748B", font=("Segoe UI", 8, "bold")).pack(anchor="w")
            tk.Label(card, textvariable=var_k, bg="#FFFFFF", fg=color_k, font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(2, 0))

        self.lbl_chart_img = tk.Label(
            tab_stats,
            text="Biểu đồ phân bố theo Tỉnh/Thành phố sẽ hiển thị tại đây sau khi quét.",
            bg="#FFFFFF",
            fg="#64748B",
            relief="solid",
            bd=1,
        )
        self.lbl_chart_img.pack(fill="both", expand=True, pady=(0, 8))

        ttk.Label(tab_stats, text="Danh sách ảnh không nhận diện thành công:", font=("Segoe UI", 10, "bold"), foreground="#991B1B").pack(anchor="w")
        self.txt_failed_list = tk.Text(tab_stats, height=3, font=("Segoe UI", 9), wrap="word", bg="#FEF2F2", fg="#7F1D1D")
        self.txt_failed_list.pack(fill="x", pady=(2, 0))

        right_preview = ttk.LabelFrame(main_pane, text=" Xem trước ảnh & Biển số đã nắn phẳng ", padding=8)
        main_pane.add(right_preview, weight=2)

        self.var_preview_title = tk.StringVar(value="Bấm vào một dòng bên trái để xem ảnh & biển số cắt ra")
        ttk.Label(
            right_preview,
            textvariable=self.var_preview_title,
            font=("Segoe UI", 10, "bold"),
            foreground="#1D4ED8",
            background="#FFFFFF",
        ).pack(anchor="w", pady=(0, 4))

        self.lbl_folder_preview = tk.Label(
            right_preview,
            text="Khung xem trước ảnh kết quả",
            bg="#0F172A",
            fg="#94A3B8",
            font=("Segoe UI", 10),
        )
        self.lbl_folder_preview.pack(fill="both", expand=True)

        ttk.Label(
            right_preview,
            text="Biển số đã cắt & nắn thẳng (bấm vào thẻ để sao chép):",
            font=("Segoe UI", 10, "bold"),
            foreground="#1D4ED8",
            background="#FFFFFF",
        ).pack(anchor="w", pady=(8, 3))
        self.strip_tab2 = CroppedPlatesStrip(right_preview, height=148, on_copy_plate=self._copy_plate_to_clipboard)
        self.strip_tab2.pack(fill="x")

    def _browse_dir(self, var: tk.StringVar):
        cur = var.get().strip()
        initial = cur if (cur and os.path.isdir(cur)) else APP_DIR
        selected = filedialog.askdirectory(parent=self.root, initialdir=initial, title="Chọn thư mục")
        if selected:
            var.set(os.path.normpath(selected))

    def _open_output_folder(self):
        out_dir = self.var_out_dir.get().strip()
        if os.path.isdir(out_dir):
            os.startfile(out_dir)
        else:
            messagebox.showwarning("Thư mục chưa tồn tại", f"Không tìm thấy thư mục:\n{out_dir}", parent=self.root)

    def _open_excel_file(self):
        if self.last_xlsx_path and os.path.isfile(self.last_xlsx_path):
            os.startfile(self.last_xlsx_path)
        else:
            messagebox.showwarning("Chưa có file Excel", "Chưa có file Excel kết quả nào được xuất.", parent=self.root)

    def _start_folder_scan(self):
        if not self.model_ready or self.alpr is None:
            messagebox.showinfo("Đang khởi tạo", "Mô hình AI đang tải, vui lòng đợi vài giây.", parent=self.root)
            return
        if self.folder_scanning:
            return

        folder_path = self.var_in_dir.get().strip().strip('"').strip("'")
        output_dir = self.var_out_dir.get().strip().strip('"').strip("'")
        if not os.path.isdir(folder_path):
            messagebox.showerror("Lỗi đường dẫn", f"Thư mục đầu vào không tồn tại:\n{folder_path}", parent=self.root)
            return

        os.makedirs(output_dir, exist_ok=True)
        crops_dir = os.path.join(output_dir, "bien_so_cat")
        os.makedirs(crops_dir, exist_ok=True)

        self.stop_folder_flag = False
        self.folder_scanning = True
        self.folder_records.clear()
        self.folder_all_rows.clear()
        self.last_xlsx_path = None

        for item in self.tree_folder.get_children():
            self.tree_folder.delete(item)
        self.strip_tab2.show_empty("Đang quét...")
        self.txt_failed_list.delete("1.0", "end")

        self.btn_scan_folder.configure(state="disabled")
        self.btn_stop_folder.configure(state="normal")
        self.btn_open_xlsx.configure(state="disabled")

        def _worker():
            start_time = time.perf_counter()
            self.alpr.conf = DEFAULT_CONF
            self.alpr.min_area_ratio = DEFAULT_MIN_AREA_RATIO

            exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
            image_paths = sorted([
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if f.lower().endswith(exts)
            ])
            total_imgs = len(image_paths)
            if total_imgs == 0:
                self.ui_queue.put(("folder_empty", folder_path))
                return

            table_rows = []
            failed_files = []
            province_counter = Counter()
            total_plates = 0
            success_imgs = 0
            processed_imgs = 0
            xlsx_path = os.path.abspath(os.path.join(output_dir, "ket_qua_bien_so.xlsx"))

            for idx, path in enumerate(image_paths, start=1):
                if self.stop_folder_flag:
                    break

                fname = os.path.basename(path)
                img_bgr = _imread_unicode(path)
                if img_bgr is None:
                    processed_imgs += 1
                    failed_files.append(f"{fname} (lỗi đọc file)")
                    continue

                results, vis_bgr = self.alpr.process_image(img_bgr)
                vis_out_path = os.path.join(output_dir, fname)
                _imwrite_unicode(vis_out_path, vis_bgr)

                crops = _extract_plate_crops(img_bgr, results)
                base_name, _ = os.path.splitext(fname)
                for c_idx, (res, crop_bgr) in enumerate(crops, start=1):
                    crop_fname = f"{base_name}_plate{c_idx}_{res.text}.jpg"
                    _imwrite_unicode(os.path.join(crops_dir, crop_fname), crop_bgr)

                processed_imgs += 1
                new_rows = []
                if results:
                    success_imgs += 1
                    total_plates += len(results)
                    for r in results:
                        prov = r.province or "Không xác định"
                        province_counter[prov] += 1
                        table_rows.append([fname, r.formatted, prov])
                        new_rows.append((fname, r.formatted, prov, True))
                else:
                    failed_files.append(fname)
                    table_rows.append([fname, FAIL_TEXT, "-"])
                    new_rows.append((fname, FAIL_TEXT, "-", False))

                elapsed = time.perf_counter() - start_time
                self.ui_queue.put((
                    "folder_step",
                    {
                        "fname": fname,
                        "vis_path": vis_out_path,
                        "crops": crops,
                        "new_rows": new_rows,
                        "processed": processed_imgs,
                        "total": total_imgs,
                        "success": success_imgs,
                        "plates": total_plates,
                        "failed_count": len(failed_files),
                        "elapsed": elapsed,
                    },
                ))

            total_elapsed = time.perf_counter() - start_time
            saved_xlsx = None
            if table_rows:
                saved_xlsx = _export_to_excel(
                    xlsx_path,
                    table_rows,
                    province_counter,
                    processed_imgs,
                    total_imgs,
                    success_imgs,
                    total_plates,
                    failed_files,
                    total_elapsed,
                )

            self.ui_queue.put((
                "folder_done",
                {
                    "processed": processed_imgs,
                    "total": total_imgs,
                    "success": success_imgs,
                    "plates": total_plates,
                    "failed_files": failed_files,
                    "province_counter": province_counter,
                    "elapsed": total_elapsed,
                    "stopped": bool(self.stop_folder_flag),
                    "xlsx_path": saved_xlsx,
                    "output_dir": output_dir,
                },
            ))

        threading.Thread(target=_worker, daemon=True).start()

    def _stop_folder_scan(self):
        self.stop_folder_flag = True
        self.var_status2.set("Đang dừng quét... Sẽ xuất báo cáo Excel ngay sau ảnh hiện tại.")
        self.btn_stop_folder.configure(state="disabled")

    def _refresh_folder_tree(self):
        flt = self.var_filter.get()
        kw = self.var_search.get().strip().lower()

        for item in self.tree_folder.get_children():
            self.tree_folder.delete(item)

        stt = 0
        for fname, plate, prov, is_ok in self.folder_all_rows:
            if flt == "OK" and not is_ok:
                continue
            if flt == "FAIL" and is_ok:
                continue
            if kw and (kw not in fname.lower() and kw not in plate.lower() and kw not in prov.lower()):
                continue
            stt += 1
            tag = ("ok_even" if stt % 2 == 0 else "ok_odd") if is_ok else "fail"
            self.tree_folder.insert("", "end", values=(stt, fname, plate, prov), tags=(tag,))

    def _display_folder_record(self, fname: str):
        rec = self.folder_records.get(fname)
        if not rec:
            return
        vis_bgr = _imread_unicode(rec["vis_path"])
        if vis_bgr is not None:
            self._tab2_preview_photo = _cv2_to_photo(vis_bgr, max_w=470, max_h=370)
            self.lbl_folder_preview.configure(image=self._tab2_preview_photo, text="")

        crops = rec.get("crops", [])
        if crops:
            plates_str = ", ".join(r.formatted for r, _ in crops)
            self.var_preview_title.set(f"{fname}  ->  {plates_str}")
        else:
            self.var_preview_title.set(f"{fname}  ->  {FAIL_TEXT}")

        self.strip_tab2.set_crops(crops)

    def _on_select_folder_row(self, event=None):
        sel = self.tree_folder.selection()
        if not sel:
            return
        vals = self.tree_folder.item(sel[0], "values")
        if vals and len(vals) >= 2:
            self._display_folder_record(str(vals[1]))

    def _build_tab_video(self):
        v_top = ttk.Frame(self.tab_video)
        v_top.pack(fill="x", pady=(0, 8))

        ttk.Button(v_top, text="Chọn file Video...", style="Secondary.TButton", command=self._choose_video).pack(side="left", padx=(0, 8))
        self.var_video_name = tk.StringVar(value="Chưa chọn video")
        ttk.Label(v_top, textvariable=self.var_video_name, foreground="#334155", font=("Segoe UI", 10, "bold")).pack(side="left", padx=(0, 16))

        ttk.Label(v_top, text="Bước nhảy khung hình (Frame skip):").pack(side="left", padx=(0, 4))
        self.var_frame_skip = tk.IntVar(value=3)
        ttk.Spinbox(v_top, from_=1, to=15, textvariable=self.var_frame_skip, width=5).pack(side="left", padx=(0, 14))

        self.btn_run_video = ttk.Button(v_top, text="Phân tích Video", style="Primary.TButton", command=self._start_video_analysis)
        self.btn_run_video.pack(side="left", padx=(0, 6))

        self.btn_stop_video = ttk.Button(v_top, text="Dừng", style="Stop.TButton", command=self._stop_video_analysis, state="disabled")
        self.btn_stop_video.pack(side="left", padx=(0, 12))

        self.var_status3 = tk.StringVar(value="Sẵn sàng phân tích video.")
        ttk.Label(v_top, textvariable=self.var_status3, foreground="#1D4ED8", font=("Segoe UI", 10, "bold")).pack(side="right")

        v_pane = ttk.PanedWindow(self.tab_video, orient="horizontal")
        v_pane.pack(fill="both", expand=True)

        v_left = ttk.LabelFrame(v_pane, text=" Khung hình Video đang xử lý ", padding=8)
        v_right = ttk.LabelFrame(v_pane, text=" Biển số cắt ra & Danh sách phương tiện ", padding=8)
        v_pane.add(v_left, weight=3)
        v_pane.add(v_right, weight=2)

        self.lbl_video_frame = tk.Label(
            v_left,
            text="Khung hình video phân tích sẽ hiển thị trực tiếp tại đây",
            bg="#0F172A",
            fg="#94A3B8",
            font=("Segoe UI", 10),
        )
        self.lbl_video_frame.pack(fill="both", expand=True)

        ttk.Label(
            v_right,
            text="Các biển số đã cắt & nắn thẳng từ video:",
            font=("Segoe UI", 10, "bold"),
            foreground="#1D4ED8",
            background="#FFFFFF",
        ).pack(anchor="w", pady=(0, 4))
        self.strip_tab3 = CroppedPlatesStrip(v_right, height=148, on_copy_plate=self._copy_plate_to_clipboard)
        self.strip_tab3.pack(fill="x", pady=(0, 8))

        v_cols = ("plate", "province", "time")
        self.tree_video = ttk.Treeview(v_right, columns=v_cols, show="headings")
        self.tree_video.heading("plate", text="Biển số")
        self.tree_video.heading("province", text="Tỉnh / Thành phố")
        self.tree_video.heading("time", text="Thời điểm")

        self.tree_video.column("plate", width=150, anchor="center")
        self.tree_video.column("province", width=200, anchor="w")
        self.tree_video.column("time", width=90, anchor="center")
        self.tree_video.tag_configure("even", background="#F8FAFC")
        self.tree_video.tag_configure("odd", background="#FFFFFF")
        self.tree_video.pack(fill="both", expand=True)
        self._bind_tree_copy(self.tree_video, plate_col_index=0)

    def _choose_video(self):
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Chọn file video",
            filetypes=[("Video", "*.mp4 *.avi *.mkv *.mov *.wmv"), ("Tất cả", "*.*")],
        )
        if path:
            self.video_path = path
            self.var_video_name.set(os.path.basename(path))

    def _start_video_analysis(self):
        if not self.model_ready or self.alpr is None:
            messagebox.showinfo("Đang khởi tạo", "Mô hình AI đang tải, vui lòng đợi vài giây.", parent=self.root)
            return
        if not self.video_path or not os.path.isfile(self.video_path):
            messagebox.showwarning("Chưa chọn video", "Vui lòng chọn file video trước.", parent=self.root)
            return
        if self.video_running:
            return

        self.stop_video_flag = False
        self.video_running = True
        self.btn_run_video.configure(state="disabled")
        self.btn_stop_video.configure(state="normal")
        self.strip_tab3.show_empty("Đang quét video...")
        for item in self.tree_video.get_children():
            self.tree_video.delete(item)

        step = max(1, int(self.var_frame_skip.get()))
        vid_path = self.video_path

        def _worker():
            t0 = time.perf_counter()
            self.alpr.conf = DEFAULT_CONF
            self.alpr.min_area_ratio = DEFAULT_MIN_AREA_RATIO
            cap = cv2.VideoCapture(vid_path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

            out_video = os.path.abspath(os.path.join(APP_DIR, "alpr_video_result.mp4"))
            writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

            seen_plates = {}
            seen_crops = []
            seen_timestamps = []
            last_boxes = []
            frame_idx = 0

            while True:
                if self.stop_video_flag:
                    break
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % step == 0:
                    results, vis = self.alpr.process_image(frame)
                    last_boxes = results
                    sec = int(frame_idx / fps)
                    ts = f"{sec // 60:02d}:{sec % 60:02d}"
                    crops = _extract_plate_crops(frame, results)
                    new_found = False

                    for r, crop_bgr in crops:
                        if r.text not in seen_plates:
                            seen_plates[r.text] = (
                                r.formatted,
                                r.province or "Không xác định",
                                ts,
                            )
                            seen_crops.append((r, crop_bgr))
                            seen_timestamps.append(ts)
                            new_found = True

                    self.ui_queue.put((
                        "video_step",
                        {
                            "vis": vis,
                            "frame_idx": frame_idx + 1,
                            "total_frames": total_frames,
                            "new_found": new_found,
                            "rows": list(seen_plates.values()),
                            "crops": list(seen_crops),
                            "timestamps": list(seen_timestamps),
                        },
                    ))
                else:
                    vis = frame.copy()
                    for r in last_boxes:
                        x1, y1, bw, bh = r.bbox
                        cv2.rectangle(vis, (x1, y1), (x1 + bw, y1 + bh), (0, 220, 0), 3)
                        cv2.putText(vis, r.formatted, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)

                writer.write(vis)
                frame_idx += 1

            cap.release()
            writer.release()
            elapsed = time.perf_counter() - t0
            self.ui_queue.put(("video_done", (len(seen_plates), elapsed, out_video)))

        threading.Thread(target=_worker, daemon=True).start()

    def _stop_video_analysis(self):
        self.stop_video_flag = True
        self.btn_stop_video.configure(state="disabled")

    def _poll_queue(self):
        try:
            while True:
                msg_type, payload = self.ui_queue.get_nowait()

                if msg_type == "model_loaded":
                    self.alpr = payload
                    self.model_ready = True
                    dev = getattr(self.alpr, "device", "cpu").upper()
                    self.lbl_engine_status.configure(text=f"Sẵn sàng ({dev})", bg="#16A34A", fg="#FFFFFF")

                elif msg_type == "model_error":
                    self.lbl_engine_status.configure(text="Lỗi tải model", bg="#DC2626", fg="#FFFFFF")
                    messagebox.showerror("Lỗi khởi tạo ALPR", f"Không thể tải mô hình nhận diện:\n{payload}", parent=self.root)

                elif msg_type == "single_done":
                    results, vis_bgr, crops, elapsed = payload
                    self._tab1_out_photo = _cv2_to_photo(vis_bgr, max_w=600, max_h=340)
                    self.lbl_out_img.configure(image=self._tab1_out_photo, text="")
                    self.strip_tab1.set_crops(crops)

                    for item in self.tree_single.get_children():
                        self.tree_single.delete(item)
                    for idx, r in enumerate(results, start=1):
                        kind_str = "1 dòng" if r.kind == "one_line" else "2 dòng"
                        tag = "even" if idx % 2 == 0 else "odd"
                        self.tree_single.insert(
                            "",
                            "end",
                            values=(idx, r.formatted, r.province or "Không xác định", kind_str),
                            tags=(tag,),
                        )

                    if results:
                        self.var_status1.set(f"Nhận diện được {len(results)} biển số ({_format_duration(elapsed)})")
                    else:
                        self.var_status1.set(f"{FAIL_TEXT} ({_format_duration(elapsed)})")

                elif msg_type == "folder_empty":
                    self.folder_scanning = False
                    self.btn_scan_folder.configure(state="normal")
                    self.btn_stop_folder.configure(state="disabled")
                    self.var_status2.set(f"Không tìm thấy ảnh nào trong: {payload}")

                elif msg_type == "folder_step":
                    fname = payload["fname"]
                    self.folder_records[fname] = {
                        "vis_path": payload["vis_path"],
                        "crops": payload["crops"],
                    }
                    flt = self.var_filter.get()
                    kw = self.var_search.get().strip().lower()

                    for row in payload["new_rows"]:
                        self.folder_all_rows.append(row)
                        r_fn, r_pl, r_pr, is_ok = row
                        show = True
                        if flt == "OK" and not is_ok:
                            show = False
                        elif flt == "FAIL" and is_ok:
                            show = False
                        elif kw and (kw not in r_fn.lower() and kw not in r_pl.lower() and kw not in r_pr.lower()):
                            show = False
                        if show:
                            stt = len(self.tree_folder.get_children()) + 1
                            tag = ("ok_even" if stt % 2 == 0 else "ok_odd") if is_ok else "fail"
                            iid = self.tree_folder.insert("", "end", values=(stt, r_fn, r_pl, r_pr), tags=(tag,))
                            self.tree_folder.see(iid)

                    if not self.tree_folder.selection():
                        self._display_folder_record(fname)

                    proc = payload["processed"]
                    tot = payload["total"]
                    succ = payload["success"]
                    pls = payload["plates"]
                    fcnt = payload["failed_count"]
                    el = payload["elapsed"]
                    rate = (succ / proc * 100.0) if proc > 0 else 0.0

                    self.var_status2.set(
                        f"{_format_duration(el)} | Đang quét: {proc}/{tot} ảnh | Quét được {pls} biển | Sót: {fcnt} ảnh"
                    )
                    self.var_kpi_imgs.set(f"{proc} / {tot}")
                    self.var_kpi_plates.set(f"{pls}")
                    self.var_kpi_rate.set(f"{rate:.1f}%")
                    self.var_kpi_speed.set(_format_duration(el))

                elif msg_type == "folder_done":
                    self.folder_scanning = False
                    self.btn_scan_folder.configure(state="normal")
                    self.btn_stop_folder.configure(state="disabled")

                    proc = payload["processed"]
                    tot = payload["total"]
                    succ = payload["success"]
                    pls = payload["plates"]
                    failed_files = payload["failed_files"]
                    prov_counter = payload["province_counter"]
                    el = payload["elapsed"]
                    stopped = payload["stopped"]
                    xlsx_path = payload["xlsx_path"]

                    self.last_xlsx_path = xlsx_path
                    if xlsx_path and os.path.isfile(xlsx_path):
                        self.btn_open_xlsx.configure(state="normal")

                    rate = (succ / proc * 100.0) if proc > 0 else 0.0
                    state_txt = "Đã dừng giữa chừng" if stopped else "Hoàn tất quét"

                    self.var_status2.set(
                        f"{state_txt}: {proc}/{tot} ảnh ({_format_duration(el)}) | {pls} biển | Sót: {len(failed_files)} ảnh"
                    )
                    self.var_kpi_imgs.set(f"{proc} / {tot}")
                    self.var_kpi_plates.set(f"{pls}")
                    self.var_kpi_rate.set(f"{rate:.1f}%")
                    self.var_kpi_speed.set(_format_duration(el))

                    self.txt_failed_list.delete("1.0", "end")
                    if failed_files:
                        self.txt_failed_list.insert("1.0", ", ".join(failed_files))
                    else:
                        self.txt_failed_list.insert("1.0", "Tất cả các ảnh đã quét đều nhận diện thành công.")

                    chart_photo = _create_province_chart_image(prov_counter, width_px=640, height_px=340)
                    if chart_photo is not None:
                        self._tab2_chart_photo = chart_photo
                        self.lbl_chart_img.configure(image=self._tab2_chart_photo, text="")

                elif msg_type == "video_step":
                    self._tab3_frame_photo = _cv2_to_photo(payload["vis"], max_w=720, max_h=520)
                    self.lbl_video_frame.configure(image=self._tab3_frame_photo, text="")
                    self.var_status3.set(f"Đang phân tích khung hình {payload['frame_idx']}/{payload['total_frames']}...")

                    if payload["new_found"]:
                        self.strip_tab3.set_crops(payload["crops"], extra_labels=payload["timestamps"])
                        for item in self.tree_video.get_children():
                            self.tree_video.delete(item)
                        for idx, row in enumerate(payload["rows"], start=1):
                            tag = "even" if idx % 2 == 0 else "odd"
                            self.tree_video.insert("", "end", values=row, tags=(tag,))

                elif msg_type == "video_done":
                    count, elapsed, out_vid = payload
                    self.video_running = False
                    self.btn_run_video.configure(state="normal")
                    self.btn_stop_video.configure(state="disabled")
                    self.var_status3.set(
                        f"Hoàn tất video trong {_format_duration(elapsed)} • Ghi nhận {count} biển số (Lưu: {os.path.basename(out_vid)})"
                    )

        except queue.Empty:
            pass
        finally:
            self.root.after(50, self._poll_queue)

    def _on_close(self):
        self.stop_folder_flag = True
        self.stop_video_flag = True
        self._stop_webcam()
        self.root.destroy()


if __name__ in ("__main__", "external_app"):
    root = tk.Tk()
    app = ALPRDesktopApp(root)
    root.mainloop()