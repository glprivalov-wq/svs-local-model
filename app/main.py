
import re, json, sqlite3, subprocess, time, os, hashlib, threading
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
import zxingcpp
from fastapi import FastAPI, Form, Body
from fastapi.responses import HTMLResponse, StreamingResponse, Response
from .local_model import ProductLabelModel
from .trainer import train_local_model, TrainingReport

try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
except Exception:
    PaddleOCR = None
    PADDLE_AVAILABLE = False

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.json"
DB = ROOT / "data" / "svs.db"
SNAP = ROOT / "scans" / "snapshots"
BG = ROOT / "scans" / "background" / "empty_table.jpg"
CROPS = ROOT / "scans" / "object_crops"
DATASET = ROOT / "dataset" / "confirmed"
YOLO_IMAGES = ROOT / "dataset" / "yolo" / "images"
YOLO_LABELS = ROOT / "dataset" / "yolo" / "labels"
for p in [SNAP, BG.parent, CROPS, DB.parent, DATASET, YOLO_IMAGES, YOLO_LABELS]:
    p.mkdir(parents=True, exist_ok=True)

def load_config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

def save_config(c):
    CONFIG_PATH.write_text(json.dumps(c, indent=2), encoding="utf-8")

def public_config():
    return json.loads(json.dumps(config))

config = load_config()
app = FastAPI()
local_model = ProductLabelModel(
    ROOT / config.get("local_model", {}).get("path", "models/product_label_region_v0.joblib"),
    threshold=float(config.get("local_model", {}).get("confidence_threshold", 0.58)),
    max_labels=int(config.get("local_model", {}).get("max_labels", 20)),
)
last_frame = None
last_overlay = None
last_scan = {"objects": [], "summary": {}}
last_snapshot_path = None
last_ai_result = None
training_lock = threading.Lock()
training_report = TrainingReport().dict()
training_thread = None

ocr = None
if config["features"].get("paddleocr_enabled", True) and PADDLE_AVAILABLE:
    try:
        ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    except Exception:
        try:
            ocr = PaddleOCR(use_angle_cls=True, lang="en")
        except Exception:
            ocr = None

def init_db():
    con = sqlite3.connect(DB)
    cur = con.cursor()
    cur.execute("create table if not exists items(id integer primary key autoincrement, ref text, item_no text, name text, description text, unit_weight_lb real default 0, created_at text)")
    cur.execute("create table if not exists aliases(id integer primary key autoincrement, item_id integer, alias_value text unique)")
    con.commit()
    con.close()
init_db()

def ffmpeg_exe():
    p = ROOT / config["camera"].get("ffmpeg_path", "tools/ffmpeg/bin/ffmpeg.exe")
    return str(p) if p.exists() else "ffmpeg"

def rotate(img):
    r = int(config["camera"].get("rotate_degrees", 0))
    if r == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if r == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if r == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img

def _capture_commands(cam, path):
    """Build DirectShow commands in preferred and fallback order.

    DirectShow does not support the v4l2-style ``-input_format`` option.
    When an input codec is requested (for example MJPEG), FFmpeg expects it
    as ``-vcodec`` before ``-i``. Some cameras negotiate correctly without a
    forced codec, so a second automatic command is kept as a fallback.
    """
    base = [
        ffmpeg_exe(),
        "-y",
        "-f", "dshow",
        "-video_size", str(cam.get("video_size", "1920x1080")),
        "-framerate", str(cam.get("framerate", "30")),
    ]
    tail = [
        "-i", f"video={cam.get('device_name', '').strip()}",
        "-frames:v", "1",
        "-q:v", str(cam.get("snapshot_quality", 2)),
        str(path),
    ]

    requested_codec = str(
        cam.get("input_codec", cam.get("input_format", "")) or ""
    ).strip()

    commands = []
    if requested_codec and requested_codec.lower() not in {"auto", "default", "none"}:
        commands.append(base + ["-vcodec", requested_codec] + tail)
    commands.append(base + tail)
    return commands


def capture_ffmpeg(prefix):
    cam = config["camera"]
    dev = cam.get("device_name", "").strip()
    if not dev:
        return {"ok": False, "error": "camera.device_name is empty. Use Service -> List Cameras and copy exact name."}

    path = SNAP / f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
    commands = _capture_commands(cam, path)
    try:
        attempts = []
        r = None
        cmd = None
        for cmd in commands:
            if path.exists():
                path.unlink()
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            attempts.append({
                "cmd": subprocess.list2cmdline(cmd),
                "returncode": r.returncode,
                "error": r.stderr[-2500:],
            })
            if r.returncode == 0 and path.exists() and path.stat().st_size > 0:
                break

        if r is None or cmd is None or r.returncode != 0 or not path.exists() or path.stat().st_size == 0:
            if path.exists():
                path.unlink()
            return {
                "ok": False,
                "error": attempts[-1]["error"] if attempts else "FFmpeg did not run",
                "cmd": attempts[-1]["cmd"] if attempts else "",
                "attempts": attempts,
            }
        img = cv2.imread(str(path))
        if img is None:
            return {"ok": False, "error": "snapshot created but cannot read jpg", "path": str(path)}
        img = rotate(img)
        cv2.imwrite(str(path), img)
        return {
            "ok": True,
            "path": str(path),
            "frame": img,
            "width": img.shape[1],
            "height": img.shape[0],
            "cmd": subprocess.list2cmdline(cmd),
            "attempts": attempts,
        }
    except Exception as e:
        if path.exists():
            path.unlink()
        return {
            "ok": False,
            "error": str(e),
            "cmd": subprocess.list2cmdline(cmd) if cmd else "",
        }

def check_system():
    try:
        r = subprocess.run([ffmpeg_exe(), "-version"], capture_output=True, text=True, timeout=8)
        return {
            "ok": r.returncode == 0,
            "ffmpeg": ffmpeg_exe(),
            "stdout": r.stdout[:900],
            "stderr": r.stderr[:900],
            "paddle_available": PADDLE_AVAILABLE,
            "paddle_loaded": ocr is not None,
            "local_model_loaded": local_model.loaded,
            "local_model_error": local_model.error,
            "local_model_path": str(local_model.model_path)
        }
    except Exception as e:
        return {"ok": False, "ffmpeg": ffmpeg_exe(), "error": str(e), "paddle_available": PADDLE_AVAILABLE, "paddle_loaded": ocr is not None, "local_model_loaded": local_model.loaded, "local_model_error": local_model.error}

def list_devices():
    try:
        r = subprocess.run([ffmpeg_exe(), "-list_devices", "true", "-f", "dshow", "-i", "dummy"], capture_output=True, text=True, timeout=15)
        return {"ok": True, "ffmpeg": ffmpeg_exe(), "stdout": r.stdout, "stderr": r.stderr}
    except Exception as e:
        return {"ok": False, "ffmpeg": ffmpeg_exe(), "error": str(e)}

def find_objects(frame):
    cfg = config["vision"]
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if config["features"].get("background_subtraction_enabled", True) and BG.exists():
        bg = cv2.imread(str(BG))
        if bg.shape[:2] != frame.shape[:2]:
            bg = cv2.resize(bg, (w, h))
        diff = cv2.absdiff(gray, cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY))
        _, mask = cv2.threshold(diff, int(cfg["background_diff_threshold"]), 255, cv2.THRESH_BINARY)
    else:
        mask = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 130)

    k = int(cfg["morph_kernel"])
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_a = int(cfg["object_min_area"])
    max_a = int(w * h * float(cfg["object_max_area_ratio"]))
    ex = int(cfg["object_expand_px"])
    rects = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < min_a or a > max_a:
            continue
        x, y, ww, hh = cv2.boundingRect(c)
        if ww < 35 or hh < 35 or ww > .98 * w or hh > .98 * h:
            continue
        x0, y0 = max(0, x - ex), max(0, y - ex)
        x1, y1 = min(w, x + ww + ex), min(h, y + hh + ex)
        rects.append({"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0, "area": int(a)})
    return sorted(rects, key=lambda r: r["area"], reverse=True)[:int(cfg["max_objects"])]

def _rotate_image(img, angle):
    angle = int(angle) % 360
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
    bx0, by0, bx1, by1 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union else 0.0


def detect_label_regions(crop):
    """Find likely printed-label rectangles inside one physical object.

    This is intentionally only a candidate generator. OCR and DataMatrix
    decoding still receive the full object as a fallback, so a missed label
    contour does not make the item unreadable.
    """
    cfg = config.get("vision", {})
    if not cfg.get("label_detection_enabled", True):
        return []

    h, w = crop.shape[:2]
    image_area = max(1, h * w)
    min_ratio = float(cfg.get("label_min_area_ratio", 0.015))
    max_ratio = float(cfg.get("label_max_area_ratio", 0.88))
    expand = int(cfg.get("label_expand_px", 10))
    max_labels = int(cfg.get("max_labels_per_object", 3))

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    masks = []
    # White/low-saturation labels on colored packaging.
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    low_sat = cv2.inRange(hsv, np.array([0, 0, 115]), np.array([179, 105, 255]))
    masks.append(low_sat)

    # Printed rectangular borders and strong label edges.
    edges = cv2.Canny(blur, 35, 110)
    masks.append(edges)

    candidates = []
    for mask in masks:
        kx = max(3, int(round(w * 0.012)))
        ky = max(3, int(round(h * 0.012)))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
        work = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        work = cv2.morphologyEx(work, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
        cnts, _ = cv2.findContours(work, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, ww, hh = cv2.boundingRect(c)
            box_area = ww * hh
            ratio = box_area / image_area
            if ratio < min_ratio or ratio > max_ratio:
                continue
            if ww < 55 or hh < 30:
                continue
            aspect = ww / max(1, hh)
            if aspect < 0.18 or aspect > 5.5:
                continue
            contour_area = cv2.contourArea(c)
            rectangularity = contour_area / max(1, box_area)
            if rectangularity < 0.20:
                continue

            x0, y0 = max(0, x - expand), max(0, y - expand)
            x1, y1 = min(w, x + ww + expand), min(h, y + hh + expand)
            cx = (x0 + x1) / 2 / max(1, w)
            cy = (y0 + y1) / 2 / max(1, h)
            center_bonus = 1.0 - min(1.0, abs(cx - 0.5) + abs(cy - 0.5))
            score = ratio * 2.0 + rectangularity + center_bonus * 0.25
            candidates.append({
                "x": int(x0), "y": int(y0), "w": int(x1 - x0), "h": int(y1 - y0),
                "score": float(score), "area_ratio": float(ratio),
            })

    # Non-maximum suppression keeps distinct labels instead of nested contours.
    selected = []
    for r in sorted(candidates, key=lambda x: x["score"], reverse=True):
        if any(_iou(r, kept) > 0.58 for kept in selected):
            continue
        selected.append(r)
        if len(selected) >= max_labels:
            break
    return selected


def _candidate_crops(crop, label_regions):
    out = [("object", crop)]
    h, w = crop.shape[:2]

    for idx, r in enumerate(label_regions, 1):
        x, y, ww, hh = r["x"], r["y"], r["w"], r["h"]
        part = crop[y:y + hh, x:x + ww]
        if part.size:
            out.append((f"label_{idx}", part))

    # A broad center crop is useful for white-on-white labels whose border is
    # too faint to create a reliable contour (common on dental-disc boxes).
    if w >= 220 and h >= 160:
        x0, x1 = int(w * 0.07), int(w * 0.93)
        y0, y1 = int(h * 0.12), int(h * 0.88)
        center = crop[y0:y1, x0:x1]
        if center.size:
            out.append(("center", center))
    return out


def read_codes(crop, label_regions=None):
    if not config["features"].get("barcode_enabled", True):
        return []
    label_regions = label_regions or []
    out = {}
    rotations = config.get("vision", {}).get("ocr_rotations", [0, 90, 180, 270])

    for source, candidate in _candidate_crops(crop, label_regions):
        for angle in rotations:
            rotated = _rotate_image(candidate, angle)
            gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
            variants = [("color", rotated), ("gray", gray)]
            max_dim = max(gray.shape[:2])
            if max_dim < 1400:
                scale = min(3.0, 1800.0 / max(1, max_dim))
                if scale > 1.15:
                    variants.append(("upscaled", cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)))
            for method, img in variants:
                try:
                    for code in zxingcpp.read_barcodes(img):
                        value = (code.text or "").strip()
                        if value:
                            out[value] = {
                                "value": value,
                                "type": str(code.format),
                                "method": f"{source}:{angle}:{method}",
                            }
                except Exception:
                    pass
    return list(out.values())


def _enhance_ocr_image(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    sharp = cv2.addWeighted(gray, 1.65, blur, -0.65, 0)
    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)


def _extract_paddle_lines(result):
    """Normalize PaddleOCR 2.x and 3.x result shapes."""
    lines = []

    def walk(node):
        if node is None:
            return
        if isinstance(node, dict):
            texts = node.get("rec_texts")
            if texts is None:
                texts = node.get("texts")
            scores = node.get("rec_scores")
            if scores is None:
                scores = node.get("scores")
            boxes = node.get("dt_polys")
            if boxes is None:
                boxes = node.get("boxes")
            if texts is not None and len(texts) > 0:
                for i, text in enumerate(texts):
                    conf = float(scores[i]) if scores is not None and i < len(scores) else 0.0
                    box = boxes[i] if boxes is not None and i < len(boxes) else []
                    lines.append({"text": str(text), "confidence": conf, "box": box})
                return
            for value in node.values():
                walk(value)
            return
        if isinstance(node, (list, tuple)):
            # PaddleOCR 2.x row: [box, (text, confidence)]
            if len(node) >= 2 and isinstance(node[1], (list, tuple)) and len(node[1]) >= 2 and isinstance(node[1][0], str):
                try:
                    lines.append({"text": node[1][0], "confidence": float(node[1][1]), "box": node[0]})
                    return
                except Exception:
                    pass
            for value in node:
                walk(value)

    walk(result)
    return lines


def read_ocr(crop, label_regions=None):
    if ocr is None:
        return {"ok": False, "text": "", "lines": [], "attempts": [], "error": "PaddleOCR not loaded"}

    label_regions = label_regions or []
    cfg = config.get("vision", {})
    rotations = cfg.get("ocr_rotations", [0, 90, 180, 270])
    min_conf = float(cfg.get("ocr_min_confidence", 0.35))
    base_scale = float(cfg.get("ocr_upscale", 3))
    required = cfg.get("required_fields", ["ref", "lot"])
    attempts = []
    all_lines = {}
    completed = False

    for source, candidate in _candidate_crops(crop, label_regions):
        for angle in rotations:
            try:
                img = _rotate_image(candidate, angle)
                max_dim = max(img.shape[:2])
                scale = min(base_scale, 2600.0 / max(1, max_dim))
                if scale > 1.05:
                    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                img = _enhance_ocr_image(img)
                try:
                    result = ocr.ocr(img, cls=True)
                except (TypeError, ValueError):
                    # PaddleOCR 3.x removed the cls argument and routes through predict().
                    result = ocr.predict(img) if hasattr(ocr, "predict") else ocr.ocr(img)
                lines = _extract_paddle_lines(result)
                kept = []
                for line in lines:
                    text = re.sub(r"\s+", " ", str(line.get("text", ""))).strip()
                    conf = float(line.get("confidence", 0.0))
                    if not text or conf < min_conf:
                        continue
                    key = re.sub(r"[^A-Z0-9]+", "", text.upper())
                    if not key:
                        continue
                    old = all_lines.get(key)
                    enriched = {
                        "text": text,
                        "confidence": conf,
                        "box": line.get("box", []),
                        "source": source,
                        "rotation": int(angle),
                    }
                    if old is None or conf > old["confidence"]:
                        all_lines[key] = enriched
                    kept.append(enriched)
                attempts.append({
                    "source": source,
                    "rotation": int(angle),
                    "lines": len(kept),
                    "mean_confidence": float(np.mean([x["confidence"] for x in kept])) if kept else 0.0,
                })

                # Stop as soon as the configured identity fields are readable.
                # This keeps upright labels fast while still trying every angle
                # and inner-label crop when the first pass fails.
                current_text = "\n".join(value["text"] for value in all_lines.values())
                current_fields = parse_fields(current_text)
                if required and all(current_fields.get(key) for key in required):
                    completed = True
                    break
            except Exception as e:
                attempts.append({"source": source, "rotation": int(angle), "lines": 0, "error": str(e)})
        if completed:
            break

    # Keep first-seen reading order. Re-sorting by confidence separates small
    # boxed labels such as REF/LOT from the value printed immediately beside them.
    lines = list(all_lines.values())
    text = "\n".join(line["text"] for line in lines)
    return {"ok": True, "text": text, "lines": lines, "attempts": attempts, "early_stop": completed, "error": ""}

def _clean_value(value):
    value = re.sub(r"\s+", " ", value or "").strip(" .,:;|[]()")
    return value if value else None


def _normalize_date(value):
    value = re.sub(r"[^0-9]", "", value or "")
    if len(value) == 8 and value.startswith("20"):
        return f"{value[:4]}-{value[4:6]}-{value[6:8]}"
    return None

def _parse_machine_code(upper, fields):
    """Extract product fields directly from locally decoded DataMatrix text."""
    if not fields.get("ref"):
        m = re.search(r"(?:^|[^A-Z0-9])(GC\d{6,}|T\d{8})(?:[^A-Z0-9]|$)", upper)
        if not m:
            # KERA payload example: +EDWAT100452081/$2511-00387/14D20401110P
            m = re.search(r"(?:EDWA)?(T\d{8})\d?", upper)
        if m:
            fields["ref"] = m.group(1)
    if not fields.get("lot"):
        m = re.search(r"/\$([A-Z0-9][A-Z0-9._-]{4,})", upper)
        if not m:
            m = re.search(r"\b(L\d{6,}|\d{4}-\d{5})\b", upper)
        if m:
            fields["lot"] = m.group(1)
    if not fields.get("date"):
        m = re.search(r"14D(20\d{6})", upper)
        if m:
            fields["date"] = _normalize_date(m.group(1))
    if not fields.get("sn"):
        m = re.search(r"(?:^|[/;$])(R\d{7,}|S\d{7,})(?:[/;$]|$)", upper)
        if m:
            fields["sn"] = m.group(1)

def parse_fields(text):
    raw = (text or "").replace("\\n", "\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines() if line.strip()]
    upper_lines = [line.upper() for line in lines]
    upper = "\n".join(upper_lines)

    fields = {"ref": None, "lot": None, "sn": None, "date": None, "name": None, "notice": ""}
    _parse_machine_code(upper, fields)

    # Read labelled values line by line. The optional second token supports
    # references printed as "G 7113" without swallowing the next field label.
    label_patterns = {
        "ref": r"(?:^|\b)(?:REF|P/N|PN)\s*[:#-]?\s*([A-Z0-9][A-Z0-9._/-]*(?:\s+[A-Z0-9][A-Z0-9._/-]*)?)(?=\s+(?:LOT|L0T|SN|S/N|DATE|EXP)\b|$)",
        "lot": r"(?:^|\b)(?:LOT|L0T)\s*[:#-]?\s*([A-Z0-9][A-Z0-9._/-]*(?:\s+[A-Z0-9][A-Z0-9._/-]*)?)(?=\s+(?:REF|SN|S/N|DATE|EXP)\b|$)",
        "sn": r"(?:^|\b)(?:SN|S/N|SERIAL)\s*[:#-]?\s*([A-Z0-9][A-Z0-9._/-]*(?:\s+[A-Z0-9][A-Z0-9._/-]*)?)(?=\s+(?:REF|LOT|L0T|DATE|EXP)\b|$)",
    }
    for key, pattern in label_patterns.items():
        for line in upper_lines:
            match = re.search(pattern, line)
            if match:
                fields[key] = _clean_value(match.group(1))
                break

    # Paddle may return a boxed field caption and its value as two OCR lines.
    split_labels = {
        "ref": re.compile(r"^(?:REF|P/N|PN)\W*$"),
        "lot": re.compile(r"^(?:LOT|L0T)\W*$"),
        "sn": re.compile(r"^(?:SN|S/N|SERIAL)\W*$"),
    }
    any_label = re.compile(r"^(?:REF|P/N|PN|LOT|L0T|SN|S/N|SERIAL|DATE|EXP)\W*$")
    for key, label_re in split_labels.items():
        if fields[key]:
            continue
        for index, line in enumerate(upper_lines[:-1]):
            if not label_re.fullmatch(line):
                continue
            for candidate in upper_lines[index + 1:index + 3]:
                if any_label.fullmatch(candidate):
                    continue
                match = re.search(r"[A-Z0-9][A-Z0-9._/-]*(?:\s+[A-Z0-9][A-Z0-9._/-]*)?", candidate)
                if match:
                    fields[key] = _clean_value(match.group(0))
                    break
            if fields[key]:
                break

    # Fallbacks for common product-specific formats when OCR drops the field label.
    if not fields["ref"]:
        for pattern in [r"\b(GC\d{5,})\b", r"\b(T\d{7,})\b"]:
            match = re.search(pattern, upper)
            if match:
                fields["ref"] = match.group(1)
                break
    if not fields["lot"]:
        for pattern in [r"\b(L\d{6,})\b", r"\b(\d{4}-\d{4,6})\b"]:
            match = re.search(pattern, upper)
            if match:
                fields["lot"] = match.group(1)
                break
    if not fields["sn"]:
        for pattern in [r"\b(R\d{6,})\b", r"\b(S\d{6,})\b"]:
            match = re.search(pattern, upper)
            if match:
                fields["sn"] = match.group(1)
                break

    date_match = re.search(r"\b(20\d{2}[-/.]\d{2}[-/.]\d{2})\b", upper)
    if date_match:
        fields["date"] = date_match.group(1).replace("/", "-").replace(".", "-")

    if "G-CAM" in upper or "GRAPHENE" in upper:
        fields["name"] = "G-CAM / Graphene nanoreinforced biopolymer disc"
    elif "KERA" in upper and ("TI 5" in upper or "TI5" in upper):
        fields["name"] = "KERA Ti 5-DISC"
    elif "KERA" in upper:
        fields["name"] = "KERA"
    elif "DD CUBEX" in upper or "CUBEX" in upper:
        fields["name"] = "DD cubeX2"

    required = config.get("vision", {}).get("required_fields", ["ref", "lot"])
    missing = [str(key).upper() for key in required if key in fields and not fields[key]]
    if missing:
        fields["notice"] = "CHECK MANUALLY: missing " + ", ".join(missing)
    return fields

def lookup(ref, codes):
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    cur = con.cursor()
    if ref:
        cur.execute("select * from items where ref=? or item_no=?", (ref, ref))
        r = cur.fetchone()
        if r:
            con.close()
            return dict(r)
    for c in codes:
        cur.execute("select items.* from items join aliases on aliases.item_id=items.id where aliases.alias_value=?", (c["value"],))
        r = cur.fetchone()
        if r:
            con.close()
            return dict(r)
    con.close()
    return None

def _absolute_rect(parent, child):
    return {
        "x": int(parent["x"] + child["x"]),
        "y": int(parent["y"] + child["y"]),
        "w": int(child["w"]),
        "h": int(child["h"]),
        "area": int(child["w"] * child["h"]),
    }


def _identity_key(fields, codes, rect):
    for key in ("ref", "sn", "lot"):
        value = (fields.get(key) or "").strip().upper()
        if value:
            return f"{key}:{value}"
    for code in codes:
        value = (code.get("value") or "").strip().upper()
        if value:
            return f"code:{value}"
    # Geometry fallback only prevents exact duplicate nested label candidates.
    return f"rect:{rect['x']//20}:{rect['y']//20}:{rect['w']//20}:{rect['h']//20}"



def _point_xy(point):
    try:
        return int(point.x), int(point.y)
    except Exception:
        text = str(point)
        m = re.search(r"(-?\d+)x(-?\d+)", text)
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)

def _inverse_rotated_point(x, y, rotation, original_h, original_w):
    if rotation == 90:
        return int(y), int(original_h - 1 - x)
    if rotation == 180:
        return int(original_w - 1 - x), int(original_h - 1 - y)
    if rotation == 270:
        return int(original_w - 1 - y), int(x)
    return int(x), int(y)


def detect_product_codes_full_frame(frame):
    """Decode all spatially separate product codes at 0/90/180/270 degrees.

    Identical payloads on different physical labels remain separate items. The
    dedupe key combines payload and position, not payload alone.
    """
    h, w = frame.shape[:2]
    found = {}
    rotations = [
        (0, frame),
        (90, cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)),
        (180, cv2.rotate(frame, cv2.ROTATE_180)),
        (270, cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)),
    ]
    for rotation, rotated in rotations:
        gray = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
        variants = [("color", rotated), ("gray", gray)]
        # Upscaling helps small DataMatrix codes, especially upside-down labels.
        if max(gray.shape[:2]) < 2600:
            scale = min(2.0, 2600.0 / max(1, max(gray.shape[:2])))
            if scale > 1.10:
                variants.append(("upscaled", cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)))
        for method, image in variants:
            sx = rotated.shape[1] / image.shape[1]
            sy = rotated.shape[0] / image.shape[0]
            try:
                results = zxingcpp.read_barcodes(image)
            except Exception:
                results = []
            for code in results:
                value = (code.text or "").strip()
                if not value or value.lower().startswith(("http://", "https://", "www.")):
                    continue
                fields = parse_fields(value)
                if not any(fields.get(k) for k in ("ref", "lot", "sn")):
                    continue
                rotated_pts = [_point_xy(code.position.top_left), _point_xy(code.position.top_right),
                               _point_xy(code.position.bottom_left), _point_xy(code.position.bottom_right)]
                pts=[]
                for px,py in rotated_pts:
                    px=int(px*sx); py=int(py*sy)
                    pts.append(_inverse_rotated_point(px,py,rotation,h,w))
                xs=[p[0] for p in pts]; ys=[p[1] for p in pts]
                x0,x1=max(0,min(xs)),min(w,max(xs)); y0,y1=max(0,min(ys)),min(h,max(ys))
                bw,bh=max(20,x1-x0),max(20,y1-y0)
                rx0=max(0,int(x0-3.0*bw)); ry0=max(0,int(y0-2.0*bh))
                rx1=min(w,int(x1+3.5*bw)); ry1=min(h,int(y1+3.5*bh))
                cx=(x0+x1)//2; cy=(y0+y1)//2
                # Spatial bucket preserves identical codes on separate boxes.
                key=f"{value.upper()}:{cx//35}:{cy//35}"
                found[key]={
                    "value":value,"type":str(code.format),
                    "method":f"full_frame:{rotation}:{method}","fields":fields,
                    "rect":{"x":rx0,"y":ry0,"w":max(1,rx1-rx0),"h":max(1,ry1-ry0),
                            "confidence":0.99,"source":"local_code_decoder"},
                }
    # Merge only geometrically overlapping repeats from multiple rotations.
    selected=[]
    for item in found.values():
        if any(item['value'].upper()==old['value'].upper() and _iou(item['rect'],old['rect'])>.45 for old in selected):
            continue
        selected.append(item)
    return selected

def _analyze_item_crop(crop, rect, object_id, source_name):
    cp = CROPS / f"crop_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{object_id}.jpg"
    cv2.imwrite(str(cp), crop)

    # The crop itself is already a label candidate, so OCR/code readers should
    # not recursively search for more inner labels here.
    codes = read_codes(crop, [])
    ocr_result = read_ocr(crop, [])
    code_text = "\n".join(code.get("value", "") for code in codes if code.get("value"))
    combined_text = "\n".join(part for part in [ocr_result.get("text", ""), code_text] if part)
    fields = parse_fields(combined_text)
    dbitem = lookup(fields.get("ref"), codes)

    # Official item name comes from the database/Business Central mapping.
    if dbitem:
        fields["name"] = dbitem.get("name") or dbitem.get("description") or fields.get("name")

    has_readable_data = any(fields.get(key) for key in ("ref", "lot", "sn", "date", "name")) or bool(codes)
    status = "green" if dbitem else ("yellow" if has_readable_data else "red")
    return {
        "object_id": object_id,
        "rect": rect,
        "status": status,
        "fields": fields,
        "codes": codes,
        "ocr": ocr_result,
        "label_regions": [],
        "db_item": dbitem,
        "crop_path": str(cp),
        "source": source_name,
    }


def analyze(frame):
    physical_rects = find_objects(frame)
    label_rects = local_model.detect(frame) if local_model.loaded else []
    objs = []
    seen_items = []

    # First trust locally decoded product codes. They provide exact identity
    # without cloud tokens and remain readable at arbitrary label rotations.
    for decoded in detect_product_codes_full_frame(frame):
        rect = decoded["rect"]
        fields = decoded["fields"]
        dbitem = lookup(fields.get("ref"), [{"value": decoded["value"]}])
        if dbitem:
            fields["name"] = dbitem.get("name") or dbitem.get("description") or fields.get("name")
        item = {
            "object_id": len(objs)+1, "rect": rect,
            "status": "green" if dbitem else "yellow",
            "fields": fields,
            "codes": [{"value": decoded["value"], "type": decoded["type"], "method": decoded["method"]}],
            "ocr": {"ok": False, "text": "", "lines": [], "attempts": [], "error": "not required; product code decoded"},
            "label_regions": [], "db_item": dbitem, "crop_path": "",
            "source": "local_code_decoder", "model_confidence": 0.99,
        }
        key = _identity_key(fields, item["codes"], rect)
        seen_items.append((key, rect, fields))
        objs.append(item)

    # Then use the learned visual detector as fallback when no product code was
    # decoded. Overlapping candidates are suppressed against stronger code hits.
    for rect in label_rects:
        if any(_iou(rect, old_rect) > 0.12 for _, old_rect, _ in seen_items):
            continue
        x, y, w, h = rect["x"], rect["y"], rect["w"], rect["h"]
        crop = frame[y:y+h, x:x+w].copy()
        if crop.size == 0:
            continue
        item = _analyze_item_crop(crop, rect, len(objs)+1, "local_model")
        item["model_confidence"] = float(rect.get("confidence", 0.0))
        identity = any(item["fields"].get(k) for k in ("ref", "lot", "sn")) or any(
            c.get("value") and not str(c.get("value")).lower().startswith(("http://", "https://"))
            for c in item.get("codes", [])
        )
        if not identity:
            # A high-confidence learned region is still useful even when OCR has
            # not read the changing LOT/REF yet. Keep it as a yellow Review item
            # instead of incorrectly reporting LABEL NOT VISIBLE.
            if item["model_confidence"] < max(0.68, float(config.get("local_model", {}).get("confidence_threshold", 0.50))):
                continue
            item["status"] = "yellow"
            item["fields"]["notice"] = "Product-data region detected; verify or correct REF / LOT / SN / DATE."
        fields = item["fields"]
        # Same REF/LOT/SN on another spatially separate label is another
        # physical item. Suppress only overlapping predictions of one region.
        if any(_iou(rect, old_rect) > 0.45 for _, old_rect, _ in seen_items):
            continue
        identity_key = _identity_key(fields, item["codes"], rect)
        seen_items.append((identity_key, rect, fields))
        item["object_id"] = len(objs)+1
        objs.append(item)

    summary = {
        "objects_total": len(objs),
        "known_green": sum(obj["status"] == "green" for obj in objs),
        "unknown_yellow": sum(obj["status"] == "yellow" for obj in objs),
        "unreadable_red": 0,
        "physical_regions": len(physical_rects),
        "label_candidates": len(label_rects),
        "label_not_visible": max(0, len(physical_rects) - len(objs)),
    }
    return {
        "objects": objs, "physical_objects": physical_rects, "label_candidates": label_rects,
        "summary": summary,
        "debug": {
            "paddle_available": PADDLE_AVAILABLE, "paddle_loaded": ocr is not None,
            "background_loaded": BG.exists(),
            "recognition_mode": "local product-code decoder + ML product-data detector v1 + local OCR",
            "local_model_loaded": local_model.loaded, "local_model_error": local_model.error,
            "local_model_path": str(local_model.model_path),
            "confirmed_training_images": len(list(DATASET.glob("*.json"))),
        },
    }


def draw(frame, result):
    """Draw every stage so the operator can see exactly what was recognized."""
    out=frame.copy()
    font=cv2.FONT_HERSHEY_SIMPLEX

    # Physical-object regions: thin gray frame.
    for i,r in enumerate(result.get("physical_objects",[]),1):
        x,y,w,h=r["x"],r["y"],r["w"],r["h"]
        cv2.rectangle(out,(x,y),(x+w,y+h),(150,150,150),2)
        cv2.putText(out,f"PHYSICAL {i}",(x,max(24,y-7)),font,.62,(210,210,210),2,cv2.LINE_AA)

    item_rects=[o.get("rect",{}) for o in result.get("objects",[])]
    # Model candidates not accepted as items: red, so misses are visible.
    for i,r in enumerate(result.get("label_candidates",[]),1):
        if any(_iou(r,q)>.45 for q in item_rects if q):
            continue
        x,y,w,h=r["x"],r["y"],r["w"],r["h"]
        cv2.rectangle(out,(x,y),(x+w,y+h),(0,80,255),3)
        cv2.putText(out,f"CANDIDATE {i} - NOT READ",(x,max(25,y-8)),font,.62,(0,80,255),2,cv2.LINE_AA)

    # Accepted items: one numbered frame per physical label, even if values match.
    for idx,obj in enumerate(result.get("objects",[]),1):
        r=obj.get("rect",{}); x,y,w,h=r.get("x",0),r.get("y",0),r.get("w",0),r.get("h",0)
        status=obj.get("status")
        color=(40,210,70) if status=="green" else (0,210,255) if status=="yellow" else (0,60,255)
        cv2.rectangle(out,(x,y),(x+w,y+h),color,4)
        f=obj.get("fields",{})
        label=f"ITEM {idx}  {f.get('ref') or 'REVIEW'}"
        cv2.putText(out,label,(x,max(28,y-10)),font,.72,color,2,cv2.LINE_AA)
        second="  ".join(v for v in [f.get('lot'),f.get('sn')] if v)
        if second:
            cv2.putText(out,second,(x,min(out.shape[0]-10,y+h+25)),font,.58,color,2,cv2.LINE_AA)

    summary=result.get("summary",{})
    text=f"Physical: {summary.get('physical_regions',0)}   Items: {summary.get('objects_total',0)}   Candidates: {summary.get('label_candidates',0)}"
    cv2.rectangle(out,(10,10),(min(out.shape[1]-10,720),55),(20,20,20),-1)
    cv2.putText(out,text,(22,43),font,.85,(255,255,255),2,cv2.LINE_AA)
    return out

@app.get("/api/settings")
def settings():
    return {"config": public_config()}

@app.post("/api/settings")
def save_settings(payload: dict = Body(...)):
    global config
    config.update(payload)
    save_config(config)
    return {"ok": True, "config": config}


@app.get("/api/overlay.jpg")
def api_overlay_jpg():
    frame = last_overlay if last_overlay is not None else last_frame
    if frame is None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.putText(frame, "No scan result", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    if not ok:
        return Response(status_code=500)
    return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control":"no-store, no-cache, must-revalidate, max-age=0"})

@app.get("/api/frame.jpg")
def api_frame_jpg():
    if last_frame is None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        cv2.putText(frame, "No captured frame", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2)
    else:
        frame = last_frame
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    if not ok:
        return Response(status_code=500)
    return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control":"no-store"})

@app.post("/api/dataset/save")
def api_dataset_save(payload: dict = Body(default_factory=dict)):
    if not last_snapshot_path or last_frame is None:
        return {"ok": False, "error": "No scan available"}

    regions = payload.get("regions", []) or []
    no_product_region = bool(payload.get("no_product_region", False))
    h, w = last_frame.shape[:2]
    clean_regions = []
    for idx, region in enumerate(regions, 1):
        try:
            x = max(0, min(w - 1, int(round(float(region.get("x", 0))))))
            y = max(0, min(h - 1, int(round(float(region.get("y", 0))))))
            rw = max(1, min(w - x, int(round(float(region.get("w", 0))))))
            rh = max(1, min(h - y, int(round(float(region.get("h", 0))))))
        except Exception:
            continue
        if rw < 12 or rh < 12:
            continue
        fields = region.get("fields", {}) or {}
        normalized = {k: str(fields.get(k, "")).strip() for k in ("ref", "lot", "sn", "date", "name")}
        normalized["ref"] = normalized["ref"].upper().replace(" ", "")
        normalized["lot"] = normalized["lot"].upper().replace(" ", "")
        normalized["sn"] = normalized["sn"].upper().replace(" ", "")
        normalized["date"] = normalized["date"].replace("--", "-")
        clean_regions.append({
            "id": idx, "class": "product_data_region",
            "x": x, "y": y, "w": rw, "h": rh,
            "fields": normalized,
        })

    if not clean_regions and not no_product_region:
        return {"ok": False, "error": "Draw at least one product-data region or select No valid product label"}

    # Prevent accidental repeated clicks from storing identical samples.
    image_hash = hashlib.sha256(last_frame.tobytes()).hexdigest()
    annotation_key = json.dumps({"regions": clean_regions, "negative": no_product_region}, sort_keys=True)
    annotation_hash = hashlib.sha256((image_hash + annotation_key).encode("utf-8")).hexdigest()
    for old_meta in DATASET.glob("*.json"):
        try:
            previous = json.loads(old_meta.read_text(encoding="utf-8"))
            if previous.get("annotation_hash") == annotation_hash:
                return {"ok": True, "duplicate": True, "regions_saved": len(clean_regions), "metadata": str(old_meta)}
        except Exception:
            pass

    stem = datetime.now().strftime("sample_%Y%m%d_%H%M%S_%f")
    image_path = DATASET / f"{stem}.jpg"
    meta_path = DATASET / f"{stem}.json"
    yolo_image = YOLO_IMAGES / f"{stem}.jpg"
    yolo_label = YOLO_LABELS / f"{stem}.txt"
    cv2.imwrite(str(image_path), last_frame)
    cv2.imwrite(str(yolo_image), last_frame)

    yolo_lines = []
    for r in clean_regions:
        cx = (r["x"] + r["w"] / 2) / w
        cy = (r["y"] + r["h"] / 2) / h
        nw = r["w"] / w
        nh = r["h"] / h
        yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    yolo_label.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

    meta = {
        "image": image_path.name,
        "saved_at": datetime.now().isoformat(),
        "source_snapshot": str(last_snapshot_path),
        "image_width": w, "image_height": h,
        "annotation_type": "manual_product_data_region",
        "regions": clean_regions,
        "no_product_region": no_product_region,
        "scan_before_correction": last_scan,
        "model_version": config.get("local_model", {}).get("version", "unknown"),
        "operator_confirmed": True,
        "annotation_hash": annotation_hash,
        "yolo_image": str(yolo_image.relative_to(ROOT)),
        "yolo_label": str(yolo_label.relative_to(ROOT)),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "ok": True, "image": str(image_path), "metadata": str(meta_path),
        "regions_saved": len(clean_regions), "negative_sample": no_product_region,
        "yolo_label": str(yolo_label),
    }


@app.get("/api/training/status")
def api_training_status():
    confirmed = list(DATASET.glob("*.json"))
    hashes = set(); positives = negatives = duplicates = 0
    for jf in confirmed:
        ip = jf.with_suffix(".jpg")
        if not ip.exists():
            continue
        try:
            h = hashlib.sha256(ip.read_bytes()).hexdigest()
            if h in hashes:
                duplicates += 1
                continue
            hashes.add(h)
            d = json.loads(jf.read_text(encoding="utf-8"))
            if d.get("regions"):
                positives += 1
            else:
                negatives += 1
        except Exception:
            pass
    return {
        "ok": True,
        "training": training_report,
        "dataset": {"saved": len(confirmed), "unique": len(hashes), "positive": positives, "negative": negatives, "duplicates": duplicates},
        "active_model": {"path": str(local_model.model_path), "loaded": local_model.loaded, "error": local_model.error},
    }

@app.post("/api/training/start")
def api_training_start():
    global training_thread, training_report
    if training_thread and training_thread.is_alive():
        return {"ok": False, "error": "Training is already running", "training": training_report}
    def worker():
        global local_model, config, training_report
        def notify(rep):
            global training_report
            training_report = rep.dict()
        with training_lock:
            rep = train_local_model(ROOT, notify)
            training_report = rep.dict()
            if rep.ok:
                rel = str(Path(rep.model_path).relative_to(ROOT)).replace("\\", "/")
                config["local_model"]["path"] = rel
                config["local_model"]["version"] = rep.model_version
                save_config(config)
                local_model = ProductLabelModel(
                    ROOT / rel,
                    threshold=float(config.get("local_model", {}).get("confidence_threshold", 0.50)),
                    max_labels=int(config.get("local_model", {}).get("max_labels", 8)),
                )
    training_report = TrainingReport(stage="queued", message="Training queued", progress=0).dict()
    training_thread = threading.Thread(target=worker, daemon=True)
    training_thread.start()
    return {"ok": True, "message": "Local training started"}

@app.get("/api/check_system")
def api_check():
    return check_system()

@app.get("/api/list_cameras")
def api_list():
    return list_devices()

@app.post("/api/capture_preview")
def api_preview():
    global last_frame, last_overlay
    res = capture_ffmpeg("preview")
    if res.get("ok"):
        last_frame = res["frame"]
        last_overlay = None
        res.pop("frame", None)
    return res

@app.post("/api/calibrate_empty_table")
def api_cal():
    global last_frame, last_overlay
    res = capture_ffmpeg("calibrate")
    if not res.get("ok"):
        return res
    last_frame = res["frame"]
    last_overlay = None
    cv2.imwrite(str(BG), last_frame)
    res.pop("frame", None)
    return {"ok": True, "background": str(BG), "snapshot": res}

@app.post("/api/scan_table")
def api_scan():
    global last_frame, last_overlay, last_scan, last_snapshot_path, last_ai_result
    res = capture_ffmpeg("scan")
    if not res.get("ok"):
        return res
    frame = res["frame"]
    last_frame = frame
    last_snapshot_path = res.get("path")
    result = analyze(frame)
    last_scan = result
    last_ai_result = None
    last_overlay = draw(frame, last_scan)
    res.pop("frame", None)
    return {"ok": True, "snapshot": res, "result": last_scan}

HTML = r"""<!doctype html><html><head><title>SVS Label Intelligence</title><style>
*{box-sizing:border-box}body{font-family:Arial;background:#101010;color:white;margin:0;padding:12px}h1{margin:0 0 10px}button{padding:12px 16px;margin:4px;border:0;border-radius:8px;font-size:15px;cursor:pointer}.blue{background:#3498db;color:white}.green{background:#2ecc71;color:#081208}.yellow{background:#f1c40f;color:#151000}.red{background:#e74c3c;color:white}.gray{background:#666;color:white}.tab{display:none}.tab.active{display:block}.tabs{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px}.tabs button.active{background:#0aa}.layout{display:grid;grid-template-columns:minmax(0,58%) minmax(340px,42%);gap:12px}.video{width:100%;border:2px solid #444;border-radius:10px;display:block}.actions{display:flex;flex-wrap:wrap;gap:4px;margin-top:8px}.card{background:#202020;border-radius:10px;padding:12px;margin-bottom:10px}textarea,input,select{width:100%;padding:9px;background:#111;color:white;border:1px solid #555;border-radius:6px}label{display:block;margin:8px 0 4px;color:#bbb}pre{background:#111;padding:10px;border-radius:8px;white-space:pre-wrap;max-height:520px;overflow:auto}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}.metric{background:#111;padding:10px;border-radius:8px;text-align:center}.num{font-size:28px;font-weight:bold}.row{background:#111;padding:10px;margin:6px 0;border-left:8px solid #888;border-radius:6px}.greenRow{border-color:#2ecc71}.yellowRow{border-color:#f1c40f}.redRow{border-color:#e74c3c}.aiBadge{display:inline-block;padding:3px 7px;border-radius:999px;background:#5b2c6f;margin-left:6px;font-size:12px}.warn{color:#ffd166}.small{font-size:12px;color:#aaa}.settingsGrid{display:grid;grid-template-columns:repeat(2,minmax(260px,1fr));gap:12px}.statusLine{display:flex;gap:12px;flex-wrap:wrap}.statusPill{background:#111;padding:7px 10px;border-radius:999px}.editor{display:none}.editor.active{display:block}.annotWrap{position:relative;width:100%;background:#050505;border:2px solid #555;border-radius:10px;overflow:hidden}.annotWrap img{display:block;width:100%;height:auto}.annotWrap canvas{position:absolute;inset:0;width:100%;height:100%;cursor:crosshair}.editorGrid{display:grid;grid-template-columns:minmax(0,65%) minmax(280px,35%);gap:12px}.regionList button{display:block;width:100%;text-align:left}.fieldGrid{display:grid;grid-template-columns:1fr 1fr;gap:8px}.hint{padding:10px;border-left:5px solid #f1c40f;background:#171717;border-radius:6px}.checkline{display:flex;align-items:center;gap:8px;margin:10px 0}.checkline input{width:auto}@media(max-width:1000px){.layout,.editorGrid{grid-template-columns:1fr}.settingsGrid{grid-template-columns:1fr}.grid{grid-template-columns:repeat(2,1fr)}}
</style></head>
<body><h1>SVS v1 — Label Intelligence</h1><div class=tabs><button class=active onclick="tab('main',this)">Main</button><button onclick="tab('dataset',this)">Dataset</button><button onclick="tab('debug',this)">Debug</button><button onclick="tab('settings',this)">Settings</button><button onclick="tab('service',this)">Service</button></div>
<div id=main class="tab active"><div class=layout><div><img id=mainImage class=video src=/video><div class=actions><button class=blue onclick=preview()>CAPTURE PREVIEW</button><button class=blue onclick=calibrate()>CALIBRATE EMPTY TABLE</button><button class=yellow onclick=scan()>SCAN TABLE</button><button class=green onclick=openEditor()>CORRECT / SAVE SAMPLE</button></div><div class="card statusLine"><span id=msg>Ready</span><span id=aiState class=statusPill>Local model: checking...</span></div></div><div><div class=card><div class=grid><div class=metric>Physical<div id=pcount class=num>0</div></div><div class=metric>Items<div id=o class=num>0</div></div><div class=metric>Known<div id=g class=num>0</div></div><div class=metric>Review<div id=y class=num>0</div></div></div></div><div class=card><h2>Detected items</h2><div class=small>Every separate frame = one physical item, even when REF/LOT/SN are identical. Green/yellow frames were accepted; red candidates were not read.</div><div id=list></div></div></div></div></div>
<div id=dataset class=tab><div class=editorGrid><div><div class=hint><b>Draw the whole product-data region</b> containing REF / LOT / SN / DATE / DataMatrix. It may be printed directly on the box; it does not need to be a sticker.</div><div class=annotWrap id=annotWrap><img id=annotImage><canvas id=annotCanvas></canvas></div><div class=actions><button class=blue onclick=addRegionMode()>DRAW NEW REGION</button><button class=red onclick=deleteRegion()>DELETE SELECTED</button><button class=gray onclick=clearRegions()>CLEAR ALL</button></div></div><div><div class=card><h2>Training annotation</h2><div class=checkline><input id=noRegion type=checkbox onchange=toggleNegative()><label for=noRegion style="margin:0">No valid product-data region is visible</label></div><div id=regionPanel><div class=regionList id=regionList></div><div class=fieldGrid><div><label>REF</label><input id=fRef oninput=updateFields()></div><div><label>LOT</label><input id=fLot oninput=updateFields()></div><div><label>SN</label><input id=fSn oninput=updateFields()></div><div><label>DATE</label><input id=fDate oninput=updateFields()></div></div><label>Product name (optional)</label><input id=fName oninput=updateFields()><p class=small>Use official values when known. The image and YOLO-format box annotation are saved locally.</p></div><button class=green style="width:100%" onclick=saveCorrectedSample()>SAVE CONFIRMED TRAINING SAMPLE</button><div id=saveResult class=statusPill style="margin-top:10px">Not saved</div></div><div class=card><h2>Local model training</h2><div id=datasetStats class=statusPill>Checking dataset...</div><div style="height:12px;background:#111;border-radius:8px;margin:12px 0;overflow:hidden"><div id=trainBar style="height:100%;width:0%;background:#16c172"></div></div><div id=trainText class=small>Ready</div><button id=trainButton class=green style="width:100%;margin-top:12px" onclick=startTraining()>TRAIN NEW MODEL</button><p class=small>The new version is trained locally and activated automatically. Exact duplicate frames are skipped. The previous model remains in the models folder.</p></div></div></div></div>
<div id=debug class=tab><pre id=dbg></pre></div>
<div id=settings class=tab><div class=settingsGrid><div class=card><h2>Local model</h2><p>No API key or tokens.</p><div id=modelInfo class=statusPill>Checking model...</div><p class=small>Confirmed manual regions are stored under dataset/confirmed and dataset/yolo.</p></div><div class=card><h2>Advanced configuration</h2><textarea id=set style="height:500px;font-family:monospace"></textarea><br><button class=green onclick=saveSettings()>SAVE ADVANCED SETTINGS</button></div></div></div>
<div id=service class=tab><button class=blue onclick=check()>CHECK SYSTEM</button><button class=blue onclick=listcams()>LIST CAMERAS</button><pre id=svc></pre></div>
<script>
let st=null, regions=[], selected=-1, drawing=false, startPt=null, drawMode=true;
const canvas=document.getElementById('annotCanvas'), ctx=canvas.getContext('2d'), img=document.getElementById('annotImage');
function tab(n,b){document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));document.querySelectorAll('.tabs button').forEach(x=>x.classList.remove('active'));document.getElementById(n).classList.add('active');b.classList.add('active');if(n=='settings')loadSettings();if(n=='dataset')loadAnnotationImage()}
function esc(v){return String(v??'').replace(/[&<>"']/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[m]))}
async function refresh(){let d=await (await fetch('/api/status')).json();st=d;let s=d.last_scan.summary||{};pcount.textContent=s.physical_regions||0;o.textContent=s.objects_total||0;g.textContent=s.known_green||0;y.textContent=s.unknown_yellow||0;dbg.textContent=JSON.stringify(d,null,2);let a=d.local_model||{};aiState.textContent='Local model: '+(a.loaded?('loaded '+(a.version||'')):'ERROR');if(document.getElementById('modelInfo'))modelInfo.textContent=a.loaded?('Loaded: '+a.path):('Error: '+(a.error||'unknown'));list.innerHTML='';if((s.label_not_visible||0)>0){let n=document.createElement('div');n.className='row yellowRow';n.innerHTML='<b>PRODUCT DATA REGION NOT FOUND</b><br>Open Dataset and draw the correct region.';list.appendChild(n)};(d.last_scan.objects||[]).forEach(x=>{let f=x.fields||{};let div=document.createElement('div');div.className='row '+(x.status=='green'?'greenRow':x.status=='yellow'?'yellowRow':'redRow');let title=(x.db_item&&(x.db_item.name||x.db_item.description))||f.name||f.ref||'UNKNOWN ITEM';let confidence=x.model_confidence!==undefined?'<span class=aiBadge>MODEL '+Math.round(x.model_confidence*100)+'%</span>':'';let warning=f.notice?'<div class=warn>'+esc(f.notice)+'</div>':'';div.innerHTML='<b>'+esc(title)+'</b>'+confidence+'<br>REF: '+esc(f.ref||'')+' &nbsp; LOT: '+esc(f.lot||'')+'<br>SN: '+esc(f.sn||'')+' &nbsp; DATE: '+esc(f.date||'')+warning;list.appendChild(div)})}
async function preview(){msg.textContent='Capturing preview...';let d=await (await fetch('/api/capture_preview',{method:'POST'})).json();dbg.textContent=JSON.stringify(d,null,2);msg.textContent=d.ok?'Preview captured':'Preview failed — open Debug';if(d.ok)mainImage.src='/api/frame.jpg?t='+Date.now();refresh()}
async function calibrate(){msg.textContent='Calibrating empty table...';let d=await (await fetch('/api/calibrate_empty_table',{method:'POST'})).json();dbg.textContent=JSON.stringify(d,null,2);msg.textContent=d.ok?'Empty table calibrated':'Calibration failed — open Debug';if(d.ok)mainImage.src='/api/frame.jpg?t='+Date.now()}
async function scan(){msg.textContent='Scanning locally...';let d=await (await fetch('/api/scan_table',{method:'POST'})).json();dbg.textContent=JSON.stringify(d,null,2);msg.textContent=d.ok?'Scan complete — frames shown':'Scan failed — open Debug';if(d.ok)mainImage.src='/api/overlay.jpg?t='+Date.now();refresh()}
async function loadSettings(){let d=await (await fetch('/api/settings')).json();set.value=JSON.stringify(d.config,null,2)}
async function saveSettings(){let d=await (await fetch('/api/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:set.value})).json();svc.textContent=JSON.stringify(d,null,2)}
async function check(){let d=await (await fetch('/api/check_system')).json();svc.textContent=JSON.stringify(d,null,2)}
async function listcams(){let d=await (await fetch('/api/list_cameras')).json();svc.textContent=JSON.stringify(d,null,2)}
function openEditor(){document.querySelectorAll('.tabs button')[1].click()}
function loadAnnotationImage(){regions=[];selected=-1;drawMode=false;noRegion.checked=false;img.onload=()=>{resizeCanvas();seedModelRegions();drawCanvas();renderRegionList()};img.src='/api/frame.jpg?t='+Date.now()}
function resizeCanvas(){canvas.width=img.naturalWidth||1;canvas.height=img.naturalHeight||1}
function seedModelRegions(){let objs=(st&&st.last_scan&&st.last_scan.objects)||[];regions=objs.map((o,i)=>({x:o.rect.x,y:o.rect.y,w:o.rect.w,h:o.rect.h,fields:{ref:o.fields?.ref||'',lot:o.fields?.lot||'',sn:o.fields?.sn||'',date:o.fields?.date||'',name:o.fields?.name||''}}));if(regions.length){selected=0;loadFields()}}
function canvasPoint(ev){let r=canvas.getBoundingClientRect();return{x:(ev.clientX-r.left)*canvas.width/r.width,y:(ev.clientY-r.top)*canvas.height/r.height}}
canvas.addEventListener('mousedown',ev=>{if(noRegion.checked)return;let p=canvasPoint(ev);for(let i=regions.length-1;i>=0;i--){let q=regions[i];if(p.x>=q.x&&p.x<=q.x+q.w&&p.y>=q.y&&p.y<=q.y+q.h){selected=i;loadFields();renderRegionList();drawCanvas();if(!drawMode)return}}drawing=true;startPt=p;drawMode=true});
canvas.addEventListener('mousemove',ev=>{if(!drawing)return;let p=canvasPoint(ev);drawCanvas({x:Math.min(startPt.x,p.x),y:Math.min(startPt.y,p.y),w:Math.abs(p.x-startPt.x),h:Math.abs(p.y-startPt.y)})});
canvas.addEventListener('mouseup',ev=>{if(!drawing)return;drawing=false;let p=canvasPoint(ev),q={x:Math.round(Math.min(startPt.x,p.x)),y:Math.round(Math.min(startPt.y,p.y)),w:Math.round(Math.abs(p.x-startPt.x)),h:Math.round(Math.abs(p.y-startPt.y)),fields:{ref:'',lot:'',sn:'',date:'',name:''}};if(q.w>15&&q.h>15){regions.push(q);selected=regions.length-1;loadFields();renderRegionList()}drawMode=false;drawCanvas()});
function drawCanvas(temp){ctx.clearRect(0,0,canvas.width,canvas.height);regions.forEach((q,i)=>{ctx.strokeStyle=i===selected?'#00ff66':'#ffd400';ctx.lineWidth=Math.max(3,canvas.width/500);ctx.strokeRect(q.x,q.y,q.w,q.h);ctx.fillStyle=ctx.strokeStyle;ctx.font=Math.max(18,canvas.width/65)+'px Arial';ctx.fillText('REGION '+(i+1),q.x,Math.max(24,q.y-6))});if(temp){ctx.strokeStyle='#00aaff';ctx.lineWidth=4;ctx.strokeRect(temp.x,temp.y,temp.w,temp.h)}}
function addRegionMode(){noRegion.checked=false;toggleNegative();drawMode=true;saveResult.textContent='Drag a box around the complete product-data region'}
function deleteRegion(){if(selected>=0){regions.splice(selected,1);selected=Math.min(selected,regions.length-1);loadFields();renderRegionList();drawCanvas()}}
function clearRegions(){regions=[];selected=-1;loadFields();renderRegionList();drawCanvas()}
function renderRegionList(){regionList.innerHTML='';regions.forEach((q,i)=>{let b=document.createElement('button');b.className=i===selected?'green':'gray';b.textContent='Region '+(i+1)+' — '+(q.fields.ref||q.fields.lot||'unlabeled');b.onclick=()=>{selected=i;loadFields();renderRegionList();drawCanvas()};regionList.appendChild(b)});regionPanel.style.opacity=noRegion.checked?'.35':'1'}
function loadFields(){let f=selected>=0?regions[selected].fields:{};fRef.value=f.ref||'';fLot.value=f.lot||'';fSn.value=f.sn||'';fDate.value=f.date||'';fName.value=f.name||''}
function updateFields(){if(selected<0)return;regions[selected].fields={ref:fRef.value.trim(),lot:fLot.value.trim(),sn:fSn.value.trim(),date:fDate.value.trim(),name:fName.value.trim()};renderRegionList()}
function toggleNegative(){if(noRegion.checked){regions=[];selected=-1;loadFields();drawCanvas()}renderRegionList()}
async function saveCorrectedSample(){updateFields();saveResult.textContent='Saving...';let payload={regions:regions,no_product_region:noRegion.checked};let d=await (await fetch('/api/dataset/save',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)})).json();dbg.textContent=JSON.stringify(d,null,2);saveResult.textContent=d.ok?('Saved: '+d.regions_saved+' region(s)'):(d.error||'Save failed')}

async function trainingStatus(){
  try{
    let d=await (await fetch('/api/training/status')).json();
    let ds=d.dataset||{},t=d.training||{};
    if(document.getElementById('datasetStats')) datasetStats.textContent='Saved: '+(ds.saved||0)+' | Unique: '+(ds.unique||0)+' | Positive: '+(ds.positive||0)+' | Negative: '+(ds.negative||0)+' | Duplicates: '+(ds.duplicates||0);
    if(document.getElementById('trainBar')) trainBar.style.width=(t.progress||0)+'%';
    if(document.getElementById('trainText')) trainText.textContent=(t.message||'Ready')+(t.elapsed_seconds?(' — '+t.elapsed_seconds+' s'):'');
    if(document.getElementById('trainButton')) trainButton.disabled=['queued','validating','building','training','saving'].includes(t.stage);
    if(t.stage==='complete'){aiState.textContent='Local model: loaded '+(t.model_version||'new');}
  }catch(e){}
}
async function startTraining(){
  if(!confirm('Train a new local model from confirmed samples? This can heavily use the CPU for several minutes.'))return;
  trainText.textContent='Starting local training...'; trainButton.disabled=true;
  let d=await (await fetch('/api/training/start',{method:'POST'})).json();
  if(!d.ok){trainText.textContent=d.error||'Could not start training';trainButton.disabled=false}
  trainingStatus();
}

setInterval(refresh,1500);setInterval(trainingStatus,1500);refresh();trainingStatus()
</script></body></html>"""

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML

@app.get("/api/status")
def api_status():
    return {
        "ok": True,
        "last_scan": last_scan,
        "last_snapshot_path": last_snapshot_path,
        "local_model": {
            "loaded": local_model.loaded,
            "error": local_model.error,
            "path": str(local_model.model_path),
            "version": config.get("local_model", {}).get("version", ""),
        },
        "training": training_report,
    }

def _video_frames():
    while True:
        frame = last_overlay if last_overlay is not None else last_frame
        if frame is None:
            frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            cv2.putText(frame, "CAPTURE PREVIEW OR SCAN TABLE", (90, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (220,220,220), 3, cv2.LINE_AA)
        width = int(config.get("camera", {}).get("preview_width", 1280))
        if width > 0 and frame.shape[1] != width:
            scale = width / frame.shape[1]
            shown = cv2.resize(frame, (width, max(1, round(frame.shape[0]*scale))), interpolation=cv2.INTER_AREA)
        else:
            shown = frame
        ok, jpg = cv2.imencode(".jpg", shown, [int(cv2.IMWRITE_JPEG_QUALITY), int(config.get("camera", {}).get("jpeg_quality", 90))])
        if ok:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
        time.sleep(0.20)

@app.get("/video")
def video():
    return StreamingResponse(_video_frames(), media_type="multipart/x-mixed-replace; boundary=frame")
