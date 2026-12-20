import os
import re
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROVINCE_CODES = {
    "11": "Cao Bằng", "12": "Lạng Sơn", "14": "Quảng Ninh", "15": "Hải Phòng", "16": "Hải Phòng",
    "17": "Thái Bình", "18": "Nam Định", "19": "Phú Thọ", "20": "Thái Nguyên", "21": "Yên Bái",
    "22": "Tuyên Quang", "23": "Hà Giang", "24": "Lào Cai", "25": "Lai Châu", "26": "Sơn La",
    "27": "Điện Biên", "28": "Hòa Bình", "29": "Hà Nội", "30": "Hà Nội", "31": "Hà Nội",
    "32": "Hà Nội", "33": "Hà Nội", "40": "Hà Nội", "34": "Hải Dương", "35": "Ninh Bình",
    "36": "Thanh Hóa", "37": "Nghệ An", "38": "Hà Tĩnh", "43": "Đà Nẵng", "47": "Đắk Lắk",
    "48": "Đắk Nông", "49": "Lâm Đồng", "50": "TP. Hồ Chí Minh", "51": "TP. Hồ Chí Minh",
    "52": "TP. Hồ Chí Minh", "53": "TP. Hồ Chí Minh", "54": "TP. Hồ Chí Minh", "55": "TP. Hồ Chí Minh",
    "56": "TP. Hồ Chí Minh", "57": "TP. Hồ Chí Minh", "58": "TP. Hồ Chí Minh", "59": "TP. Hồ Chí Minh",
    "41": "TP. Hồ Chí Minh", "60": "Đồng Nai", "39": "Đồng Nai", "61": "Bình Dương", "62": "Long An",
    "63": "Tiền Giang", "64": "Vĩnh Long", "65": "Cần Thơ", "66": "Đồng Tháp", "67": "An Giang",
    "68": "Kiên Giang", "69": "Cà Mau", "70": "Tây Ninh", "71": "Bến Tre", "72": "Bà Rịa - Vũng Tàu",
    "73": "Quảng Bình", "74": "Quảng Trị", "75": "Thừa Thiên Huế", "76": "Quảng Ngãi", "77": "Bình Định",
    "78": "Phú Yên", "79": "Khánh Hòa", "80": "Cơ quan Trung ương", "81": "Gia Lai", "82": "Kon Tum",
    "83": "Sóc Trăng", "84": "Trà Vinh", "85": "Ninh Thuận", "86": "Bình Thuận", "88": "Vĩnh Phúc",
    "89": "Hưng Yên", "90": "Hà Nam", "92": "Quảng Nam", "93": "Bình Phước", "94": "Bạc Liêu",
    "95": "Hậu Giang", "97": "Bắc Kạn", "98": "Bắc Giang", "99": "Bắc Ninh",
}

CHAR_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8"}
DIGIT_TO_CHAR = {"0": "D", "1": "I", "2": "Z", "3": "C", "4": "A", "5": "S", "6": "G", "8": "B"}
TWO_LETTER_SERIES = {"LD", "DA", "KT", "MK", "MD", "TD", "HC", "NG", "NN", "QT", "CV", "LB"}


@dataclass
class PlateResult:
    bbox: Tuple[int, int, int, int]
    text: str
    formatted: str
    province: Optional[str]
    det_conf: float
    ocr_conf: float
    kind: str
    crop_img: Optional[np.ndarray]


class MultiPlateALPR:
    MIN_OCR_CONF = 0.28
    _GAMMA_LUT = np.array([((i / 255.0) ** 0.80) * 255 for i in range(256)], dtype="uint8")

    def __init__(
        self,
        model_path: str = "models/plate_yolov8.pt",
        ocr_model_path: str = "models/ocr_yolov8.pt",
        conf: float = 0.45,
        ocr_conf: float = 0.40,
        min_area_ratio: float = 0.0005,
        use_gpu: Optional[bool] = None,
    ):
        self.conf = conf
        self.ocr_conf = ocr_conf
        self.min_area_ratio = min_area_ratio
        self.device = "cuda" if ((use_gpu if use_gpu is not None else True) and torch.cuda.is_available()) else "cpu"
        self.yolo = self._load_yolo(model_path, "phát hiện biển số")
        self.ocr_yolo = self._load_yolo(ocr_model_path, "OCR")

    def _load_yolo(self, model_path: str, desc: str) -> YOLO:
        base = os.path.basename(model_path)
        sdir = os.path.dirname(os.path.abspath(__file__))
        meipass = getattr(sys, "_MEIPASS", "")
        for p in [
            model_path,
            os.path.join(meipass, "models", base),
            os.path.join(meipass, base),
            os.path.join(sdir, "models", base),
            os.path.join(sdir, "_internal", "models", base),
            os.path.join(sdir, "_internal", base),
            os.path.join(sdir, base),
        ]:
            if p and os.path.isfile(p):
                m = YOLO(p)
                m.to(self.device)
                return m
        raise FileNotFoundError(f"Không tìm thấy model {desc}: {model_path}")

    @staticmethod
    def _order_points(pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype="float32").reshape(4, 2)
        center = pts.mean(axis=0)
        (_, _), (rw, rh), angle = cv2.minAreaRect(pts)
        if rw < rh:
            angle -= 90.0
        rad = np.deg2rad(-angle)
        rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]], dtype="float32")
        local = (pts - center) @ rot.T
        top_idx, bot_idx = np.argsort(local[:, 1])[:2], np.argsort(local[:, 1])[2:]
        tl, tr = pts[top_idx[np.argsort(local[top_idx, 0])]]
        bl, br = pts[bot_idx[np.argsort(local[bot_idx, 0])]]
        return np.array([tl, tr, br, bl], dtype="float32")

    def _warp_from_mask(self, img: np.ndarray, poly_xy: np.ndarray, kind: str, pad_x: float = 0.02) -> Optional[np.ndarray]:
        if poly_xy is None or len(poly_xy) < 4:
            return None
        hull = cv2.convexHull(poly_xy.astype(np.float32).reshape(-1, 1, 2))
        hull_area, peri = cv2.contourArea(hull), cv2.arcLength(hull, True)
        if hull_area < 50 or peri <= 0:
            return None

        quad = None
        for eps in (0.02, 0.03, 0.05, 0.07):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4 and cv2.contourArea(approx) >= 0.86 * hull_area:
                quad = self._order_points(approx)
                break
        if quad is None:
            quad = self._order_points(cv2.boxPoints(cv2.minAreaRect(hull)))

        tl, tr, br, bl = quad
        pts = np.array([
            tl - pad_x * (tr - tl) - 0.05 * (bl - tl),
            tr + pad_x * (tr - tl) - 0.05 * (br - tr),
            br + pad_x * (br - bl) + 0.05 * (br - tr),
            bl - pad_x * (br - bl) + 0.05 * (bl - tl),
        ], dtype="float32")

        dst_w = max(int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))), 20)
        dst_h = max(int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))), 12)
        dst_w = max(dst_w, int(dst_h * (3.6 if kind == "one_line" else 1.3)))

        dst = np.array([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype="float32")
        return cv2.warpPerspective(img, cv2.getPerspectiveTransform(pts, dst), (dst_w, dst_h),
                                   flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    @classmethod
    def _get_variants(cls, crop: np.ndarray) -> List[np.ndarray]:
        h, w = crop.shape[:2]
        scale = max(1.0, 270.0 / max(h, w, 1))
        base = cv2.resize(crop, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

        lab = cv2.cvtColor(base, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.cvtColor(cv2.merge([cv2.createCLAHE(2.0, (4, 4)).apply(l), a, b]), cv2.COLOR_LAB2BGR)

        blur = cv2.GaussianBlur(base, (0, 0), 1.5)
        sharp = cv2.addWeighted(base, 1.6, blur, -0.6, 0)

        _, g, r = cv2.split(base)
        rg = cv2.cvtColor(cv2.max(r, g), cv2.COLOR_GRAY2BGR)

        anti_glare = cv2.LUT(base, cls._GAMMA_LUT)
        return [base, clahe, sharp, anti_glare, rg]

    def _read_chars(self, proc: np.ndarray, kind: str) -> Tuple[str, str, float, int]:
        ph, pw = proc.shape[:2]
        det = self.ocr_yolo(proc, conf=0.08, iou=0.45, agnostic_nms=True, verbose=False)[0]
        if det.boxes is None or len(det.boxes) < 6:
            det2 = self.ocr_yolo(proc, conf=0.02, iou=0.45, agnostic_nms=True, verbose=False)[0]
            if det2.boxes is not None and len(det2.boxes) > (len(det.boxes) if det.boxes is not None else 0):
                det = det2
        if det.boxes is None or len(det.boxes) == 0:
            return "", "", 0.0, 0

        raw = []
        for box in det.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
            lbl = re.sub(r"[^A-Z0-9]", "", str(self.ocr_yolo.names.get(int(box.cls[0]), "")).upper())
            if not lbl or bh < ph * 0.12 or bw / bh > 1.35:
                continue
            if bw / bh < 0.20 and lbl not in ("1", "I"):
                continue
            raw.append(((x1 + x2) / 2, (y1 + y2) / 2, bh, lbl, float(box.conf[0]), x1, x2))
        if not raw:
            return "", "", 0.0, 0

        ref_h = float(np.percentile([c[2] for c in raw], 75))
        chars = [c for c in raw if ref_h * 0.60 <= c[2] <= ref_h * 1.48] or raw

        deduped = []
        for c in sorted(chars, key=lambda x: x[4], reverse=True):
            if all(np.hypot(c[0] - k[0], c[1] - k[1]) > ref_h * 0.32 for k in deduped):
                deduped.append(c)

        chars_y = sorted(deduped, key=lambda x: x[1])
        is_two_row, split_idx = False, -1
        if (pw / max(ph, 1)) <= 2.2 and len(chars_y) >= 4:
            gaps = [(chars_y[i + 1][1] - chars_y[i][1], i) for i in range(len(chars_y) - 1)]
            max_gap, split_idx = max(gaps, key=lambda g: g[0])
            if (kind == "two_line" and max_gap > ref_h * 0.25) or (max_gap > ref_h * 0.50):
                top_c, bot_c = chars_y[:split_idx + 1], chars_y[split_idx + 1:]
                if len(top_c) >= 2 and len(bot_c) >= 2:
                    if min(max(c[0] for c in top_c), max(c[0] for c in bot_c)) > max(min(c[0] for c in top_c), min(c[0] for c in bot_c)):
                        is_two_row = True

        if is_two_row:
            top = sorted(chars_y[:split_idx + 1], key=lambda x: x[0])
            bot = sorted(chars_y[split_idx + 1:], key=lambda x: x[0])
            top_str, bot_str = "".join(c[3] for c in top), "".join(c[3] for c in bot)

            top_span = max(c[6] for c in top) - min(c[5] for c in top)
            bot_span = max(c[6] for c in bot) - min(c[5] for c in bot)
            is_old_4digit = (len(top) == 2 and any(c.isalpha() for c in bot_str))
            if (not is_old_4digit) and len(top) <= 2 and len(bot) >= 4 and top_span < bot_span * 0.62:
                return "", "", 0.0, 0
            ordered = top + bot
        else:
            med_y = float(np.median([c[1] for c in deduped]))
            row = [c for c in deduped if abs(c[1] - med_y) <= ref_h * 0.45] or deduped
            if len(row) > 9:
                row = sorted(row, key=lambda x: x[4], reverse=True)[:9]
            ordered = sorted(row, key=lambda x: x[0])
            top_str, bot_str = "".join(c[3] for c in ordered), ""

        return top_str, bot_str, sum(c[4] for c in ordered) / len(ordered), len(ordered)

    @staticmethod
    def _normalize_plate(top_raw: str, bot_raw: str) -> Tuple[str, str, Optional[str], bool]:
        top = re.sub(r"[^A-Z0-9]", "", top_raw.upper())
        bot = re.sub(r"[^A-Z0-9]", "", bot_raw.upper())

        if bot:
            if len(top) == 2 and len(bot) in (4, 5) and any(c.isalpha() for c in bot):
                t = [CHAR_TO_DIGIT.get(c, c) for c in top]
                b = list(bot)
                for i in range(min(3, len(b))):
                    b[i] = CHAR_TO_DIGIT.get(b[i], b[i])
                if len(b) > 3:
                    b[3] = DIGIT_TO_CHAR.get(b[3], b[3])
                prefix, suffix = "".join(t), "".join(b)
                clean = prefix + suffix
                return clean, f"{prefix}-{suffix}", PROVINCE_CODES.get(prefix), (prefix in PROVINCE_CODES and suffix[:3].isdigit())

            if len(top) in (3, 4) and len(bot) in (4, 5):
                t = list(top)
                t[0] = CHAR_TO_DIGIT.get(t[0], t[0])
                t[1] = CHAR_TO_DIGIT.get(t[1], t[1])
                t[2] = DIGIT_TO_CHAR.get(t[2], t[2])
                if len(t) == 4 and t[3] in ("I", "O", "Q"):
                    t[3] = {"I": "1", "O": "0", "Q": "0"}[t[3]]
                prefix = "".join(t)
                nums = "".join(CHAR_TO_DIGIT.get(c, c) for c in bot)
                clean = prefix + nums
                fmt = f"{prefix}-{nums[:3]}.{nums[3:]}" if len(nums) == 5 else f"{prefix}-{nums}"
                valid = (clean[:2] in PROVINCE_CODES) and prefix[2].isalpha() and nums.isdigit()
                return clean, fmt, PROVINCE_CODES.get(clean[:2]), valid

            return top + bot, top + bot, None, False

        if not (7 <= len(top) <= 9):
            return top, top, None, False
        chars = list(top)
        chars[0] = CHAR_TO_DIGIT.get(chars[0], chars[0])
        chars[1] = CHAR_TO_DIGIT.get(chars[1], chars[1])
        c2_alpha = DIGIT_TO_CHAR.get(chars[2], chars[2])

        if len(chars) == 9:
            prov_12 = chars[1] + chars[2]
            tail_str = "".join(chars[4:])
            if prov_12 in PROVINCE_CODES and chars[3].isalpha() and tail_str.isdigit():
                chars.pop(0)
            elif (chars[0] + chars[1]) in PROVINCE_CODES and c2_alpha.isalpha() and chars[3].isdigit() and tail_str.isdigit():
                chars.pop(3)
            elif (chars[0] + chars[1]) in PROVINCE_CODES and c2_alpha.isalpha() and chars[3] == "0" and len(tail_str) >= 4:
                series_2 = c2_alpha + "D"
                if series_2 in TWO_LETTER_SERIES:
                    chars[3] = "D"

        chars[2] = DIGIT_TO_CHAR.get(chars[2], chars[2])
        split = 4 if (len(chars) >= 8 and chars[3].isalpha()) else 3
        if split == 4 and chars[3] in ("I", "O", "Q"):
            chars[3] = {"I": "1", "O": "0", "Q": "0"}[chars[3]]

        prefix = "".join(chars[:split])
        nums = "".join(CHAR_TO_DIGIT.get(c, c) for c in chars[split:])
        clean = prefix + nums
        fmt = f"{prefix}-{nums[:3]}.{nums[3:]}" if len(nums) == 5 else f"{prefix}-{nums}"
        valid = (clean[:2] in PROVINCE_CODES) and prefix[2].isalpha() and nums.isdigit() and (4 <= len(nums) <= 5)
        return clean, fmt, PROVINCE_CODES.get(clean[:2]), valid

    @staticmethod
    def _draw_label(vis: np.ndarray, box: Tuple[int, int, int, int], text: str, bg: Tuple[int, int, int], fg: Tuple[int, int, int]):
        h, w = vis.shape[:2]
        x1, y1, x2, y2 = box
        scale = float(np.clip(max(h, w) / 1100.0, 0.42, 1.05))
        thick = max(1, int(round(scale * 2.2)))
        pad = max(4, int(round(scale * 6)))

        cv2.rectangle(vis, (x1, y1), (x2, y2), bg, max(2, int(round(scale * 3.0))))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        ty = y1 if y1 >= th + pad * 2 else min(h - 2, y2 + th + pad * 2)
        cv2.rectangle(vis, (x1, ty - th - pad * 2), (x1 + tw + pad * 2, ty), bg, -1)
        cv2.putText(vis, text, (x1 + pad, ty - pad), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, thick, cv2.LINE_AA)

    def _collect_candidates(self, crops: List[np.ndarray], kind: str) -> List[dict]:
        cands = []
        for crop in crops:
            for proc in self._get_variants(crop):
                top, bot, o_conf, n_chars = self._read_chars(proc, kind)
                clean, fmt, prov, valid = self._normalize_plate(top, bot)
                if valid and o_conf >= self.MIN_OCR_CONF and n_chars >= 6:
                    cands.append({"clean": clean, "fmt": fmt, "prov": prov, "conf": o_conf})
                    if sum(1 for c in cands if c["clean"] == clean) >= 2:
                        return cands
        return cands

    def process_image(self, img_bgr: np.ndarray) -> Tuple[List[PlateResult], np.ndarray]:
        vis = img_bgr.copy()
        h, w = img_bgr.shape[:2]
        det = self.yolo(img_bgr, conf=self.conf, iou=0.5, agnostic_nms=True, retina_masks=True, verbose=False)[0]
        results: List[PlateResult] = []
        if det.boxes is None:
            return results, vis

        masks_xy = det.masks.xy if getattr(det, "masks", None) is not None else None

        for idx, box in enumerate(det.boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0 or (bw * bh) / (h * w) < self.min_area_ratio:
                continue

            if x1 <= 4 or x2 >= w - 4:
                self._draw_label(vis, (x1, y1, x2, y2), "LOI", (0, 140, 255), (255, 255, 255))
                continue

            kind = "one_line" if (bw / max(bh, 1)) > 2.2 else "two_line"
            crops = []
            mask_crop = self._warp_from_mask(img_bgr, masks_xy[idx], kind, pad_x=0.02) if (masks_xy is not None and idx < len(masks_xy)) else None
            if mask_crop is not None and mask_crop.size > 0:
                crops.append(mask_crop)
            bbox_crop = img_bgr[max(0, y1 - 8):min(h, y2 + 8), max(0, x1 - 8):min(w, x2 + 8)].copy()
            if bbox_crop.size > 0:
                crops.append(bbox_crop)

            cands = self._collect_candidates(crops, kind)

            # Pass 2: nếu chưa đủ độ tin cậy, thử crop nới nhẹ biên ngang cho ca bị che/mờ
            if not cands and masks_xy is not None and idx < len(masks_xy):
                wide_crop = self._warp_from_mask(img_bgr, masks_xy[idx], kind, pad_x=0.06)
                if wide_crop is not None and wide_crop.size > 0:
                    cands = self._collect_candidates([wide_crop], kind)
                    if wide_crop is not None and mask_crop is None:
                        mask_crop = wide_crop

            if cands:
                counts = {}
                for c in cands:
                    counts[c["clean"]] = counts.get(c["clean"], 0) + 1
                best = max(
                    cands,
                    key=lambda c: (
                        counts[c["clean"]],
                        1 if c["prov"] else 0,
                        c["conf"],
                    ),
                )
                disp_crop = mask_crop if (mask_crop is not None and mask_crop.size > 0) else bbox_crop

                results.append(PlateResult(
                    bbox=(x1, y1, bw, bh), text=best["clean"], formatted=best["fmt"],
                    province=best["prov"], det_conf=float(box.conf[0]), ocr_conf=best["conf"],
                    kind=kind, crop_img=disp_crop
                ))
                self._draw_label(vis, (x1, y1, x2, y2), best["fmt"], (0, 220, 0), (15, 23, 42))
            else:
                self._draw_label(vis, (x1, y1, x2, y2), "LOI", (0, 140, 255), (255, 255, 255))

        return results, vis