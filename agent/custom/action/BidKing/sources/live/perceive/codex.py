# -*- coding: utf-8 -*-
"""拍卖之王 —— 藏品图鉴扫描（纯感知/合并逻辑，0b1c3）。

本模块不接触 Maa / OCR / 文件选择框，只处理 1280×720 的图鉴截图：

- 定位右侧完整卡片（过滤被裁切的半张卡片）；
- 从卡片底色判定品质，从右下角形状角标解码 ``(列数, 行数)``；
- 抠出图标并打包为 64×64 RGBA；
- 解析 OCR 文本（名称/价格）；
- 与现有物品库合并，生成新增/变更/未扫到的差异报告；
- 写出 ``items.csv`` / ``items_icons.npz``。

图标库与物品表路径解析在 ``core.library_paths``；图鉴 UI 交互在
``sources.live.actions.codex_update``。
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
from dataclasses import dataclass, field as dc_field, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import cv2
import numpy as np

try:  # 实机：custom.action.BidKing.sources.live.perceive
    from ....core.catalog import Catalog, CatalogItem, QUALITIES
except ImportError:  # 离线：BidKing/ 在 sys.path 上，顶层包导入
    from core.catalog import Catalog, CatalogItem, QUALITIES

CODEX_SCAN_VERSION = "0b1c3.1"
LIBRARY_VERSION = "0b1c3.1"

# ===========================================================================
# 1280×720 图鉴界面布局
# ===========================================================================

CODEX_FRAME_SIZE = (1280, 720)

# 右侧列表视口（只用于卡片检测；比整块面板略收，避开滚动条）
CODEX_LIST_ROI = (400, 112, 785, 460)
# 等画面稳定时只看卡片区域，避免鼠标指针/边框动画干扰
CODEX_LIST_STABLE_ROI = (405, 115, 775, 455)
# 中性停留点：不压卡片、不触发滚动（拖拽结束后把指针停回这里，避免悬停影响识别）
CODEX_SCROLL_POINT = (1185, 128)
# 列表鼠标拖拽：从列表内向下按住并向上拖，内容随之向下滚动；
# 每次拖动 130px（小于一行卡片 pitch≈170；即使滚动手感有 2× 放大，位移也
# 远小于「视口高度-卡片高度≈300」的安全间隔，避免跳过整行卡片）。
CODEX_DRAG_START = (790, 500)
CODEX_DRAG_END = (790, 370)
CODEX_DRAG_STEPS = 12
CODEX_DRAG_STEP_DELAY = 0.03
CODEX_DRAG_HOLD_SECONDS = 0.18

# 左侧类型筛选按钮中心（顺序 = 图鉴从左到右、从上到下）
CODEX_TYPE_ORDER = ("古董类", "宝石类", "科技类", "食品类", "日用类", "异象类")
CODEX_TYPE_BUTTONS: dict[str, tuple[int, int]] = {
    "古董类": (125, 261),
    "宝石类": (175, 261),
    "科技类": (230, 261),
    "食品类": (285, 261),
    "日用类": (333, 261),
    "异象类": (129, 308),
}

# 清空筛选按钮中心（点击后筛选全部清空且列表自动回到顶部）
CODEX_CLEAR_CENTER = (499, 612)
# 图鉴面板右上角关闭按钮中心
CODEX_CLOSE_CENTER = (1234, 42)

# 每类型最多翻页数（拖拽步长 200px，60 页可覆盖约 12000px 列表）
MAX_PAGES_PER_TYPE = 60

# 完整卡片尺寸过滤（被裁切的卡片行高约 99~107，远小于 140）
CARD_MASK_THRESHOLD = 35  # 白卡暗灰底约 40~63、接缝约 33~41；面板底约 19
CARD_MIN_WIDTH = 210
CARD_MAX_WIDTH = 285
# 实测完整卡片高度 156~158；底部被视口裁掉几像素的卡片虽然高度仍 >=145，
# 但价格数字/价格条会被截断导致 OCR 只读出一两位数字，必须当作不完整卡片过滤。
CARD_MIN_HEIGHT = 155
CARD_MAX_HEIGHT = 178
# 被列表视口上沿裁掉一点的卡片仍可能高度 >145，用顶部留白再挡一层
CARD_MIN_TOP_OFFSET = 6

# 卡片品质底色判定
WHITE_CARD_MAX_SAT = 50
QUALITY_HUE_PROTOTYPES: tuple[tuple[str, int], ...] = (
    ("红", 0),
    ("金", 9),
    ("绿", 90),
    ("蓝", 110),
    ("紫", 148),
)
QUALITY_MAX_HUE_DISTANCE = 30

# 形状角标：亮色小方格，横向/纵向节距 6px（1..5 格对应 bbox 5,11,17,23,29 或 30）
SHAPE_CELL_PITCH = 6.0
SHAPE_CELL_GROW = 1.0
SHAPE_MAX_SIDE = 5

# 类型按钮选中态：图标外圈粉色圆角描边
TYPE_SELECTED_ROI_HALF = 28
TYPE_SELECTED_MIN_PINK_PIXELS = 40
# 左侧筛选面板（品质点/类型按钮/形状按钮）选中态都会出现粉色描边
FILTER_PANEL_ROI = (80, 100, 290, 480)
ACTIVE_FILTER_MIN_PINK_PIXELS = 50

# 卡片图标抠图
ICON_SIZE = 64
ICON_ERODE_PX = 2
COLOR_CARD_DIFF_THRESHOLD = 35
WHITE_CARD_DIFF_THRESHOLD = 14

# 图标相似度（用于识别 OCR 名称误读、报告图标变化）
SIM_HIST_BINS = 64
SIM_ALPHA_FG = 76
SIM_CANON_SIZE = 36
SIM_TIGHT_ALPHA = 20
SIM_CANON_ALPHA = 0.35
ICON_SAME_HIST = 0.55
ICON_SAME_IOU = 0.55
ICON_CHANGE_HIST = 0.65
ICON_CHANGE_IOU = 0.60
DUPLICATE_HIST = 0.85
DUPLICATE_IOU = 0.80

_FULLWIDTH = {ord("０") + i: ord("0") + i for i in range(10)}
_FULLWIDTH.update({ord("，"): ord(","), ord("．"): ord("."), ord("　"): ord(" ")})
_PRICE_TRIM = "¥$￥|:：。. "
_THOUSANDS_RE = re.compile(r"\d{1,3}(?:[,.]\d{3})+")
_PLAIN_PRICE_RE = re.compile(r"\d{1,8}")
_MAX_PRICE = 99_999_999

OCRTextFn = Callable[[tuple[int, int, int, int]], Optional[str]]


# ===========================================================================
# 基础数据结构
# ===========================================================================


@dataclass
class CodexCard:
    """图鉴里的一张完整卡片。"""

    bbox: tuple[int, int, int, int]  # 绝对 x, y, w, h
    quality: str
    shape: tuple[int, int]  # (列数, 行数)
    icon: np.ndarray  # 64×64×4 RGBA
    item_type: str = ""
    name: Optional[str] = None
    raw_name_text: Optional[str] = None
    price: Optional[int] = None
    raw_price_text: Optional[str] = None
    price_candidates: list[str] = dc_field(default_factory=list)
    page: int = 0

    @property
    def size_text(self) -> str:
        """按游戏/CSV 习惯的「行×列」文本。"""
        return f"{self.shape[1]}×{self.shape[0]}"

    @property
    def key(self) -> tuple[tuple[int, int], str, str]:
        return (self.shape, self.quality, self.name or "")

    def to_brief(self) -> dict:
        return {
            "name": self.name,
            "quality": self.quality,
            "shape": [int(self.shape[0]), int(self.shape[1])],
            "size": self.size_text,
            "price": self.price,
            "type": self.item_type,
        }


@dataclass
class CodexPage:
    """一帧里解析出的卡片与解析失败提示。"""

    cards: list[CodexCard] = dc_field(default_factory=list)
    issues: list[str] = dc_field(default_factory=list)
    page: int = 0


@dataclass
class MergeResult:
    """扫描结果与旧库合并后的完整产物（含审核数据）。"""

    rows: list[CatalogItem]
    icons: dict[tuple[tuple[int, int], str, str], np.ndarray]
    report: dict
    review_state: dict = dc_field(default_factory=dict)
    review_icons: dict[str, np.ndarray] = dc_field(default_factory=dict)


# ===========================================================================
# 文本解析
# ===========================================================================


def clean_name_text(text: Optional[str]) -> Optional[str]:
    """清洗卡片名称 OCR 文本；空文本返回 None。"""
    if not text:
        return None
    cleaned = re.sub(r"\s+", "", str(text).strip())
    return cleaned or None


def parse_codex_price(text: Optional[str]) -> Optional[int]:
    """解析图鉴价格条 OCR 文本；不符合写法返回 None，不猜测。"""
    if not text:
        return None
    cleaned = str(text).translate(_FULLWIDTH).strip(_PRICE_TRIM).strip()
    cleaned = re.sub(r"\s+", "", cleaned)
    if _THOUSANDS_RE.fullmatch(cleaned):
        value = int(re.sub(r"[,.]", "", cleaned))
    elif _PLAIN_PRICE_RE.fullmatch(cleaned):
        value = int(cleaned)
    else:
        return None
    if value <= 0 or value > _MAX_PRICE:
        return None
    return value


def select_majority_price(
    raw_texts: Sequence[Optional[str]], expected: Optional[int] = None
) -> Optional[int]:
    """从多个 OCR 候选文本中决定价格；至少 2 次一致才接受，不猜测。

    - 若旧库 known 价格出现在任一候选中，按旧价格确认（消除单次误读）；
    - 否则要求至少两个候选解析出同一个值，避免只读出一两位数字。
    """
    parsed = [parse_codex_price(text) for text in raw_texts]
    values = [value for value in parsed if value is not None]
    if expected is not None and expected in values:
        return expected
    if not values:
        return None
    counts: dict[int, int] = {}
    order: list[int] = []
    for value in values:
        if value not in counts:
            order.append(value)
        counts[value] = counts.get(value, 0) + 1
    best = max(order, key=lambda v: (counts[v], order.index(v)))
    return best if counts[best] >= 2 else None


def name_roi(bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """卡片标题 OCR 区域（绝对坐标）。"""
    x, y, w, h = bbox
    return (int(x + 10), int(y + 4), int(w - 64), min(32, int(h * 0.24)))


def price_roi(bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """卡片价格数字 OCR 区域（避开左侧贝壳图标与底部边缘）。"""
    x, y, w, h = bbox
    return (
        int(x + w * 0.375),
        int(y + h * 0.765),
        int(w * 0.54),
        min(int(h * 0.22), max(1, int(h - h * 0.765))),
    )


# ===========================================================================
# 卡片检测 / 品质 / 形状 / 抠图
# ===========================================================================


def detect_codex_cards(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """检测列表视口中完整可见的卡片，按阅读顺序返回绝对 bbox。"""
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return []
    height, width = frame.shape[:2]
    rx, ry, rw, rh = CODEX_LIST_ROI
    x1, y1 = max(0, rx), max(0, ry)
    x2, y2 = min(width, rx + rw), min(height, ry + rh)
    if x2 <= x1 or y2 <= y1:
        return []
    roi = frame[y1:y2, x1:x2]
    if roi.shape[2] == 4:
        roi = cv2.cvtColor(roi, cv2.COLOR_BGRA2BGR)

    mask = (roi.max(axis=2) > CARD_MASK_THRESHOLD).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes: list[tuple[int, int, int, int]] = []
    for i in range(1, count):
        bx, by, bw, bh, area = (int(v) for v in stats[i])
        if not (CARD_MIN_WIDTH <= bw <= CARD_MAX_WIDTH):
            continue
        if not (CARD_MIN_HEIGHT <= bh <= CARD_MAX_HEIGHT):
            continue
        if by < CARD_MIN_TOP_OFFSET:
            continue
        if area < bw * bh * 0.5:
            continue
        boxes.append((x1 + bx, y1 + by, bw, bh))

    # 行分组后按从左到右排序
    boxes.sort(key=lambda box: (box[1], box[0]))
    rows: list[list[tuple[int, int, int, int]]] = []
    for box in boxes:
        cy = box[1] + box[3] / 2.0
        if rows:
            ref = rows[-1][0]
            ref_cy = ref[1] + ref[3] / 2.0
            if abs(cy - ref_cy) <= 30:
                rows[-1].append(box)
                continue
        rows.append([box])
    ordered: list[tuple[int, int, int, int]] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda box: box[0]))
    return ordered


def _hue_distance(hue: int, ref: int) -> int:
    diff = abs(int(hue) - int(ref))
    return min(diff, 180 - diff)


def classify_card_quality(card: np.ndarray) -> Optional[str]:
    """按卡片左右边缘底色判断品质。"""
    if card is None or getattr(card, "ndim", 0) != 3:
        return None
    height, width = card.shape[:2]
    y0, y1 = int(height * 0.35), int(height * 0.60)
    left = card[y0:y1, 4:14].reshape(-1, 3)
    right = card[y0:y1, max(0, width - 14) : max(1, width - 4)].reshape(-1, 3)
    band = np.concatenate([left, right], axis=0)
    if len(band) == 0:
        return None
    median = np.median(band, axis=0).astype(np.uint8)
    hsv = cv2.cvtColor(np.uint8([[median]]), cv2.COLOR_BGR2HSV)[0, 0]
    if int(hsv[1]) < WHITE_CARD_MAX_SAT:
        return "白"
    hue = int(hsv[0])
    best_quality = ""
    best_distance = 999
    for quality, ref_hue in QUALITY_HUE_PROTOTYPES:
        distance = _hue_distance(hue, ref_hue)
        if distance < best_distance:
            best_quality, best_distance = quality, distance
    if best_distance > QUALITY_MAX_HUE_DISTANCE:
        return None
    return best_quality


def decode_shape_badge(card: np.ndarray) -> Optional[tuple[int, int]]:
    """从卡片右下角亮色方格角标解码形状 ``(列数, 行数)``。"""
    if card is None or getattr(card, "ndim", 0) != 3:
        return None
    height, width = card.shape[:2]
    x0, x1 = int(width * 0.75), width - 2
    y0, y1 = int(height * 0.44), int(height * 0.80)
    if x1 <= x0 or y1 <= y0:
        return None
    roi = card[y0:y1, x0:x1]
    if roi.shape[2] == 4:
        roi = roi[:, :, :3]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    bright = ((hsv[:, :, 1] < 140) & (hsv[:, :, 2] > 135)).astype(np.uint8) * 255

    # 如果 ROI 底部扫到了白色价格条，按整行亮像素占比剔除
    row_frac = (bright > 0).mean(axis=1)
    bright[row_frac > 0.75, :] = 0

    if not np.any(bright):
        return None
    # 用膨胀把相邻小格连成一个整体，选最大连通域，剔除零散亮斑
    dilated = cv2.dilate(bright, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dilated, 8)
    if count <= 1:
        return None
    best_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cells = (labels == best_label) & (bright > 0)
    ys, xs = np.where(cells)
    if len(xs) == 0:
        return None
    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)

    cols = int(round((bw + SHAPE_CELL_GROW) / SHAPE_CELL_PITCH))
    rows = int(round((bh + SHAPE_CELL_GROW) / SHAPE_CELL_PITCH))
    if not (1 <= cols <= SHAPE_MAX_SIDE and 1 <= rows <= SHAPE_MAX_SIDE):
        return None
    expected_w = cols * SHAPE_CELL_PITCH - 1
    expected_h = rows * SHAPE_CELL_PITCH - 1
    if abs(bw - expected_w) > 2.5 or abs(bh - expected_h) > 2.5:
        return None
    return cols, rows


def _tight_alpha(rgba: np.ndarray, threshold: int = SIM_TIGHT_ALPHA) -> Optional[np.ndarray]:
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha > threshold)
    if len(xs) == 0:
        return None
    return rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()


def _resize_premult(rgba: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    f = rgba.astype(np.float32)
    alpha = f[:, :, 3] / 255.0
    premult = f[:, :, :3] * alpha[:, :, None]
    p = cv2.resize(premult, (width, height), interpolation=cv2.INTER_AREA)
    a = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_AREA)
    rgb = np.where(a[:, :, None] > 1e-3, p / np.maximum(a[:, :, None], 1e-3), 0.0)
    return np.clip(rgb, 0, 255).astype(np.uint8), np.clip(a * 255.0, 0, 255).astype(np.uint8)


def pack_icon(rgba: np.ndarray, size: int = ICON_SIZE) -> Optional[np.ndarray]:
    """把任意尺寸 RGBA 图标裁紧后等比缩放并居中打包为 size×size。"""
    tight = _tight_alpha(rgba)
    if tight is None:
        return None
    height, width = tight.shape[:2]
    scale = min(1.0, size / max(height, width))
    nh, nw = max(1, round(height * scale)), max(1, round(width * scale))
    rgb, alpha = _resize_premult(tight, nw, nh)
    out = np.zeros((size, size, 4), np.uint8)
    oy, ox = (size - nh) // 2, (size - nw) // 2
    out[oy : oy + nh, ox : ox + nw, :3] = rgb
    out[oy : oy + nh, ox : ox + nw, 3] = alpha
    return out


LONG_CARD_W = 488
LONG_CARD_H = 316
LONG_WHITE_THRESHOLD = 6
LONG_COLOR_THRESHOLD = 40


def _long_bg_threshold(card: np.ndarray) -> int:
    y = 100 if card.shape[0] > 120 else card.shape[0] // 2
    band = np.concatenate(
        [card[y, 12:34], card[y, card.shape[1] - 30 : card.shape[1] - 10]], axis=0
    )
    hsv = cv2.cvtColor(np.uint8([[np.median(band, axis=0)]]), cv2.COLOR_BGR2HSV)[0, 0]
    return LONG_WHITE_THRESHOLD if int(hsv[1]) < 45 else LONG_COLOR_THRESHOLD


def _extract_long_card_icon_rgba(card: np.ndarray) -> Optional[np.ndarray]:
    """与 build_item_icons.extract_long_card_icon 相同的 488×316 长图抠图逻辑。"""
    height, width = card.shape[:2]
    bg = np.zeros((height, 3), np.float32)
    for y in range(height):
        yc = min(max(y, 54), 240)
        band = np.concatenate(
            [card[yc, 12:34], card[yc, width - 30 : width - 10]], axis=0
        )
        bg[y] = np.median(band, axis=0)
    diff = np.abs(card.astype(np.int16) - bg[:, None, :].astype(np.int16)).max(axis=2)
    fg = (diff > _long_bg_threshold(card)).astype(np.uint8) * 255
    region = np.zeros_like(fg)
    region[35:246, 20 : width - 18] = 255
    fg = cv2.bitwise_and(fg, region)
    fg[:72, width - 112 :] = 0  # 星标
    fg[165:, width - 104 :] = 0  # 形状角标
    fg[244:, :] = 0  # 价格条
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    keep = np.zeros_like(fg)
    areas = [
        stats[i, cv2.CC_STAT_AREA]
        for i in range(1, count)
        if stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] > 78
    ]
    max_area = max(areas) if areas else 0
    for i in range(1, count):
        _, y0, _, h0, area = stats[i]
        if y0 + h0 <= 78:
            continue
        if area < max(100, 0.04 * max_area):
            continue
        keep[labels == i] = 255
    contours, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(keep)
    for contour in contours:
        if cv2.contourArea(contour) >= 100:
            cv2.drawContours(filled, [contour], -1, 255, -1)
    filled = cv2.bitwise_or(filled, keep)
    points = cv2.findNonZero(filled)
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    return np.dstack([card[y : y + h, x : x + w], filled[y : y + h, x : x + w]])


def extract_card_icon(card: np.ndarray, quality: Optional[str] = None) -> Optional[np.ndarray]:
    """从实时图鉴卡片抠出图标：卡片放大到 488×316 后复用旧长图逻辑。

    旧图标库由 488×316 长截图生成，同一套抠图逻辑在低分辨率卡面上会因为
    图标与卡底色接近而丢块/带背景；这里把实时 245×156 卡片统一缩放到旧
    长图尺寸，直接复用经过验证的旧抠图流程。
    """
    if card is None or getattr(card, "ndim", 0) != 3:
        return None
    if card.shape[2] == 4:
        card = card[:, :, :3]
    height, width = card.shape[:2]
    if height < 60 or width < 60:
        return None
    canonical = cv2.resize(
        card, (LONG_CARD_W, LONG_CARD_H), interpolation=cv2.INTER_CUBIC
    )
    rgba = _extract_long_card_icon_rgba(canonical)
    if rgba is None:
        return None
    return pack_icon(rgba)


# ===========================================================================
# 图标相似度
# ===========================================================================


def _color_hist(rgba: np.ndarray) -> np.ndarray:
    mask = rgba[:, :, 3] > SIM_ALPHA_FG
    pixels = rgba[:, :, :3][mask]
    if len(pixels) < 12:
        return np.zeros(SIM_HIST_BINS, np.float32)
    quant = np.clip(pixels.astype(np.int32) // 64, 0, 3)
    idx = quant[:, 0] * 16 + quant[:, 1] * 4 + quant[:, 2]
    hist = np.bincount(idx, minlength=SIM_HIST_BINS).astype(np.float32)
    hist /= float(hist.sum()) + 1e-6
    return hist


def _canonical_mask(rgba: np.ndarray) -> Optional[np.ndarray]:
    tight = _tight_alpha(rgba)
    if tight is None:
        return None
    f = tight.astype(np.float32)
    alpha = f[:, :, 3] / 255.0
    premult = f[:, :, :3] * alpha[:, :, None]
    p = cv2.resize(premult, (SIM_CANON_SIZE, SIM_CANON_SIZE), interpolation=cv2.INTER_AREA)
    a = cv2.resize(alpha, (SIM_CANON_SIZE, SIM_CANON_SIZE), interpolation=cv2.INTER_AREA)
    p = cv2.GaussianBlur(p, (3, 3), 0)
    a = cv2.GaussianBlur(a, (3, 3), 0)
    return (a > SIM_CANON_ALPHA).astype(bool)


def _best_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """允许 ±1px 平移的 alpha 轮廓 IoU，消除抠图 1px 抖动。"""
    size = SIM_CANON_SIZE
    best = 0.0
    if not mask_a.any() or not mask_b.any():
        return 0.0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted = np.zeros_like(mask_a)
            sy0, sy1 = max(0, -dy), size - max(0, dy)
            sx0, sx1 = max(0, -dx), size - max(0, dx)
            shifted[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] = mask_a[sy0:sy1, sx0:sx1]
            overlap = int((shifted & mask_b).sum())
            union = int((shifted | mask_b).sum())
            if union > 0:
                best = max(best, overlap / union)
    return best


def icon_similarity(icon_a: np.ndarray, icon_b: np.ndarray) -> tuple[float, float]:
    """返回 (颜色直方图交并, alpha 轮廓 IoU)。两张图标都应为 RGBA。"""
    if (
        icon_a is None
        or icon_b is None
        or getattr(icon_a, "ndim", 0) != 3
        or getattr(icon_b, "ndim", 0) != 3
        or icon_a.shape[2] < 4
        or icon_b.shape[2] < 4
    ):
        return 0.0, 0.0
    hist_a = _color_hist(icon_a)
    hist_b = _color_hist(icon_b)
    hist_score = float(np.minimum(hist_a, hist_b).sum())
    mask_a = _canonical_mask(icon_a)
    mask_b = _canonical_mask(icon_b)
    if mask_a is None or mask_b is None:
        return hist_score, 0.0
    return hist_score, float(_best_mask_iou(mask_a, mask_b))


def icons_same(a: np.ndarray, b: np.ndarray) -> bool:
    hist, iou = icon_similarity(a, b)
    return hist >= ICON_SAME_HIST and iou >= ICON_SAME_IOU


def icons_duplicate(a: np.ndarray, b: np.ndarray) -> bool:
    hist, iou = icon_similarity(a, b)
    return hist >= DUPLICATE_HIST and iou >= DUPLICATE_IOU


# ===========================================================================
# 帧解析 / 列表比较 / 类型选中态
# ===========================================================================


def parse_codex_frame(frame: np.ndarray, item_type: str = "", page: int = 0) -> CodexPage:
    """解析一帧图鉴列表：只做几何/品质/形状/图标，不做 OCR。"""
    result = CodexPage(page=page)
    if frame is None or getattr(frame, "ndim", 0) != 3:
        result.issues.append("截图无效")
        return result
    bboxes = detect_codex_cards(frame)
    for bbox in bboxes:
        x, y, w, h = bbox
        card = frame[y : y + h, x : x + w]
        if card.shape[2] == 4:
            card = cv2.cvtColor(card, cv2.COLOR_BGRA2BGR)
        quality = classify_card_quality(card)
        if quality is None:
            result.issues.append(f"品质识别失败：卡片 {bbox}")
            continue
        shape = decode_shape_badge(card)
        if shape is None:
            result.issues.append(f"形状角标识别失败：卡片 {bbox}")
            continue
        icon = extract_card_icon(card, quality)
        if icon is None:
            result.issues.append(f"图标抠取失败：卡片 {bbox}")
            continue
        result.cards.append(
            CodexCard(
                bbox=bbox,
                quality=quality,
                shape=shape,
                icon=icon,
                item_type=item_type,
                page=page,
            )
        )
    return result


def fill_card_ocr(card: CodexCard, frame: np.ndarray, ocr_fn: OCRTextFn) -> CodexCard:
    """对一张已解析几何信息的卡片补上名称/价格 OCR。"""
    raw_name = ocr_fn(name_roi(card.bbox))
    raw_price = ocr_fn(price_roi(card.bbox))
    card.raw_name_text = raw_name
    card.raw_price_text = raw_price
    card.name = clean_name_text(raw_name)
    card.price = parse_codex_price(raw_price)
    return card


def is_type_selected(frame: np.ndarray, item_type: str) -> bool:
    """检测类型按钮是否处于粉色描边选中态。"""
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return False
    center = CODEX_TYPE_BUTTONS.get(item_type)
    if center is None:
        return False
    cx, cy = center
    half = TYPE_SELECTED_ROI_HALF
    height, width = frame.shape[:2]
    x0, x1 = max(0, cx - half), min(width, cx + half)
    y0, y1 = max(0, cy - half), min(height, cy + half)
    roi = frame[y0:y1, x0:x1]
    if roi.shape[2] == 4:
        roi = roi[:, :, :3]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    pink = (
        (hsv[:, :, 0] >= 150)
        & (hsv[:, :, 0] <= 179)
        & (hsv[:, :, 1] > 90)
        & (hsv[:, :, 2] > 100)
    )
    return int(pink.sum()) >= TYPE_SELECTED_MIN_PINK_PIXELS


def has_active_filter(frame: np.ndarray) -> bool:
    """左侧筛选面板是否存在任一选中态（清空筛选后应为 False）。"""
    if frame is None or getattr(frame, "ndim", 0) != 3:
        return False
    x, y, w, h = FILTER_PANEL_ROI
    height, width = frame.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    if roi.shape[2] == 4:
        roi = roi[:, :, :3]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    pink = (
        (hsv[:, :, 0] >= 150)
        & (hsv[:, :, 0] <= 179)
        & (hsv[:, :, 1] > 90)
        & (hsv[:, :, 2] > 100)
    )
    return int(pink.sum()) >= ACTIVE_FILTER_MIN_PINK_PIXELS


def list_region_same(
    prev_frame: np.ndarray,
    cur_frame: np.ndarray,
    roi: tuple[int, int, int, int] = CODEX_LIST_ROI,
    max_change_ratio: float = 0.0005,
) -> bool:
    """比较两帧列表区域是否基本相同（用于判断滚轮已到列表底部）。"""
    if prev_frame is None or cur_frame is None:
        return False
    if prev_frame.shape != cur_frame.shape:
        return False
    x, y, w, h = roi
    height, width = prev_frame.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    a = prev_frame[y1:y2, x1:x2]
    b = cur_frame[y1:y2, x1:x2]
    if a.size == 0 or b.shape != a.shape:
        return False
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    changed = float(np.count_nonzero(diff > 10)) / float(diff.size)
    return changed <= max_change_ratio


# ===========================================================================
# 合并 / 差异报告 / 写文件
# ===========================================================================


def _normalize_name(name: str) -> str:
    translated = (name or "").translate(
        str.maketrans({"『": "「", "』": "」", "(": "（", ")": "）"})
    )
    return re.sub(r"\s+", "", translated).casefold()


def _name_match_ratio(a: str, b: str) -> float:
    na, nb = _normalize_name(a), _normalize_name(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ratio = SequenceMatcher(None, na, nb).ratio()
    if len(na) >= 2 and len(nb) >= 2 and (na in nb or nb in na):
        shorter, longer = sorted((len(na), len(nb)))
        ratio = max(ratio, 0.75 + 0.25 * shorter / longer)
    return ratio


def _item_size_text(shape: tuple[int, int]) -> str:
    return f"{shape[1]}×{shape[0]}"


def _image_code(shape: tuple[int, int]) -> str:
    return f"{shape[1]}{shape[0]}"


def _item_key(item: CatalogItem) -> tuple[tuple[int, int], str, str]:
    return (item.shape, item.quality, item.name)


def new_item_record(item: CatalogItem) -> dict:
    return {
        "name": item.name,
        "quality": item.quality,
        "shape": [int(item.shape[0]), int(item.shape[1])],
        "size": _item_size_text(item.shape),
        "price": item.price,
        "type": item.type,
    }


def _normalize_name(name: str) -> str:
    translated = (name or "").translate(
        str.maketrans({"『": "「", "』": "」", "(": "（", ")": "）"})
    )
    return re.sub(r"\s+", "", translated).casefold()


def _name_match_ratio(a: str, b: str) -> float:
    na, nb = _normalize_name(a), _normalize_name(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ratio = SequenceMatcher(None, na, nb).ratio()
    if len(na) >= 2 and len(nb) >= 2 and (na in nb or nb in na):
        shorter, longer = sorted((len(na), len(nb)))
        ratio = max(ratio, 0.75 + 0.25 * shorter / longer)
    return ratio


def merge_codex_scan(
    baseline_catalog: Catalog | Sequence[CatalogItem],
    baseline_icons: Mapping[tuple[tuple[int, int], str, str], np.ndarray],
    scanned: Sequence[CodexCard],
    issues: Optional[Sequence[str]] = None,
) -> MergeResult:
    """把扫描结果与旧库合并，生成保守结果与审核数据。

    保守策略：
    - 旧库已有物品：名称/价格/图标默认保留旧值；仅「未知类→扫描类型」自动补全；
      扫描到的价格/类型/图标差异只作为审核建议。
    - 未扫到的旧物品：保留旧条目。
    - 名称 OCR 少字/错字且同形状同品质图标吻合的，自动归并回旧物品。
    - 真正新增物品：价格有效则加入结果，否则作为 excluded 候选供审核补录。
    """
    baseline_items = list(
        baseline_catalog.items if isinstance(baseline_catalog, Catalog) else baseline_catalog
    )
    by_key: dict[tuple[tuple[int, int], str, str], CatalogItem] = {}
    by_group: dict[tuple[tuple[int, int], str], list[CatalogItem]] = {}
    for item in baseline_items:
        key = _item_key(item)
        by_key[key] = item
        by_group.setdefault((item.shape, item.quality), []).append(item)

    all_issues: list[str] = list(issues or [])
    added: list[dict] = []
    changes: list[dict] = []
    corrections: list[dict] = []
    seen_keys: set[tuple[tuple[int, int], str, str]] = set()
    price_votes: dict[tuple[tuple[int, int], str, str], list[int]] = {}

    review_items: list[dict] = []
    review_icons: dict[str, np.ndarray] = {}
    # 每个旧库条目对应的状态引用，便于后面应用扫描建议
    baseline_state: dict[tuple[tuple[int, int], str, str], dict] = {}
    baseline_change: dict[tuple[tuple[int, int], str, str], dict] = {}
    baseline_final_type: dict[tuple[tuple[int, int], str, str], str] = {}

    for idx, item in enumerate(baseline_items):
        key = _item_key(item)
        icon_id = f"icon:base:{idx}"
        icon = baseline_icons.get(key)
        if icon is not None:
            review_icons[icon_id] = np.asarray(icon, dtype=np.uint8)
        state_item = {
            "id": f"base:{idx}",
            "origin": "baseline",
            "included": True,
            "name": item.name,
            "rows": int(item.shape[1]),
            "cols": int(item.shape[0]),
            "quality": item.quality,
            "price": int(item.price),
            "type": item.type,
            "image": item.image,
            "icon_id": icon_id,
            "change": None,
        }
        baseline_state[key] = state_item
        baseline_final_type[key] = item.type
        review_items.append(state_item)

    new_counter = 0
    for card in scanned:
        if card.name is None:
            all_issues.append(
                f"名称 OCR 失败（{card.quality}·{card.size_text}），已跳过该卡片"
            )
            continue
        name = card.name
        key = (card.shape, card.quality, name)
        matched_baseline: Optional[CatalogItem] = by_key.get(key)

        # OCR 名称误读保护：同形状同品质下综合名称相似度与图标相似度找旧条目
        if matched_baseline is None:
            candidates = by_group.get((card.shape, card.quality), [])
            best = None
            best_score = -1.0
            for candidate in candidates:
                old_icon = baseline_icons.get(_item_key(candidate))
                ratio = _name_match_ratio(name, candidate.name)
                if old_icon is not None:
                    hist, iou = icon_similarity(card.icon, old_icon)
                    icon_ok = hist >= 0.45 and iou >= 0.50
                else:
                    hist, iou = 0.0, 0.0
                    icon_ok = False
                name_ok = ratio >= 0.55 or (ratio >= 0.35 and icon_ok) or ratio >= 0.80
                if not icon_ok and not (ratio >= 0.85 and hist >= 0.30):
                    continue
                if not name_ok:
                    continue
                score = ratio * 1.2 + hist + iou
                if score > best_score:
                    best, best_score = candidate, score
            if best is not None:
                matched_baseline = best
                key = _item_key(best)
                corrections.append({"from": name, "to": best.name})

        if key in seen_keys:
            if card.price is not None:
                price_votes.setdefault(key, []).append(int(card.price))
            continue
        seen_keys.add(key)

        if matched_baseline is None:
            # 真正的新物品：作为审核候选；价格有效才默认加入保守结果
            item_type = card.item_type if card.item_type in CODEX_TYPE_ORDER else "未知类"
            if item_type == "未知类":
                all_issues.append(f"新增物品缺少类型筛选信息：{name}")
            included = card.price is not None and int(card.price) > 0
            if not included:
                all_issues.append(
                    f"新增物品价格 OCR 失败，默认不加入：{name}（{card.quality}·{card.size_text}）"
                )
            new_id = f"new:{new_counter}"
            new_counter += 1
            icon_id = f"icon:{new_id}"
            review_icons[icon_id] = np.asarray(card.icon, dtype=np.uint8)
            review_items.append(
                {
                    "id": new_id,
                    "origin": "new",
                    "included": bool(included),
                    "name": name,
                    "rows": int(card.shape[1]),
                    "cols": int(card.shape[0]),
                    "quality": card.quality,
                    "price": int(card.price) if included else None,
                    "type": item_type,
                    "image": _image_code(card.shape),
                    "icon_id": icon_id,
                    "change": None,
                }
            )
            if included:
                new_item = CatalogItem(
                    name=name,
                    shape=card.shape,
                    quality=card.quality,
                    price=int(card.price),
                    type=item_type,
                    image=_image_code(card.shape),
                )
                added.append(new_item_record(new_item))
            price_votes[key] = [int(card.price)] if card.price is not None else []
            continue

        base_key = _item_key(matched_baseline)
        change = baseline_change.setdefault(
            base_key,
            {
                "price_old": int(matched_baseline.price),
                "price_ocr_failed": False,
                "type_old": matched_baseline.type,
                "icon_similarity": None,
                "icon_changed": False,
            },
        )

        # 价格：不自动覆盖；只记录扫描建议
        if card.price is None:
            change["price_ocr_failed"] = True
            if card.price_candidates:
                change["price_candidates"] = [
                    str(v) for v in card.price_candidates
                ]
            all_issues.append(
                f"价格 OCR 失败或结果不一致，保留旧价格：{matched_baseline.name}（{card.quality}·{card.size_text}）"
            )
        else:
            price_votes.setdefault(base_key, []).append(int(card.price))
            if int(card.price) != matched_baseline.price:
                change["price_scan"] = int(card.price)
                if card.price_candidates:
                    change["price_candidates"] = [
                        str(v) for v in card.price_candidates
                    ]

        # 类型：仅旧库「未知类」自动补全；其它差异只作为建议
        if card.item_type in CODEX_TYPE_ORDER and card.item_type != matched_baseline.type:
            change["type_scan"] = card.item_type
            if matched_baseline.type == "未知类":
                change["type_applied"] = True
                baseline_final_type[base_key] = card.item_type
                baseline_state[base_key]["type"] = card.item_type

        # 图标：默认保留旧图标；明显不一致时提供候选供审核选择
        old_icon = baseline_icons.get(base_key)
        if old_icon is None:
            hist, iou = 0.0, 0.0
            icon_changed = True
        else:
            hist, iou = icon_similarity(card.icon, old_icon)
            icon_changed = hist < ICON_CHANGE_HIST or iou < ICON_CHANGE_IOU
        change["icon_similarity"] = {
            "hist": round(float(hist), 3),
            "iou": round(float(iou), 3),
        }
        if icon_changed:
            change["icon_changed"] = True
            scan_icon_id = f"icon:scan:{baseline_state[base_key]['id']}"
            review_icons[scan_icon_id] = np.asarray(card.icon, dtype=np.uint8)
            change["icon_scan_id"] = scan_icon_id
            change["icon_old_id"] = baseline_state[base_key]["icon_id"]

    # 多页重叠时同一物品可能被重复扫到；价格 OCR 不一致时记提示
    for key, votes in price_votes.items():
        if len(votes) > 1 and len(set(votes)) > 1:
            all_issues.append(
                f"同一物品多次 OCR 价格不一致：{key[2]}（{sorted(set(votes))}）"
            )

    # 整理审核建议与旧库最终行
    rows: list[CatalogItem] = []
    icons: dict[tuple[tuple[int, int], str, str], np.ndarray] = {}
    missing: list[dict] = []

    for idx, item in enumerate(baseline_items):
        key = _item_key(item)
        state_item = baseline_state[key]
        final_type = baseline_final_type[key]
        change = baseline_change.get(key)
        if change is not None:
            # 只保留真正有建议/提示的 change
            has_suggestion = any(
                change.get(k) is not None
                for k in ("price_scan", "type_scan", "icon_scan_id")
            )
            if has_suggestion:
                state_item["change"] = change
                changes.append(
                    {
                        "name": item.name,
                        "quality": item.quality,
                        "shape": [int(item.shape[0]), int(item.shape[1])],
                        "size": _item_size_text(item.shape),
                        "price_old": change.get("price_old"),
                        "price_scan": change.get("price_scan"),
                        "type_old": change.get("type_old"),
                        "type_scan": change.get("type_scan"),
                        "type_applied": bool(change.get("type_applied")),
                        "icon_changed": bool(change.get("icon_changed")),
                        "icon_similarity": change.get("icon_similarity"),
                    }
                )
            else:
                state_item["change"] = None
        final_item = CatalogItem(
            name=item.name,
            shape=item.shape,
            quality=item.quality,
            price=int(item.price),
            type=final_type,
            image=item.image,
        )
        rows.append(final_item)
        icon = baseline_icons.get(key)
        if icon is None and change and change.get("icon_scan_id"):
            # 旧图标缺失时兜底用扫描图标，保证结果可写出
            icon = review_icons.get(change["icon_scan_id"])
            state_item["icon_id"] = change["icon_scan_id"]
        if icon is not None:
            icons[_item_key(final_item)] = np.asarray(icon, dtype=np.uint8)
        if key not in seen_keys:
            missing.append(
                {
                    "name": item.name,
                    "quality": item.quality,
                    "shape": [int(item.shape[0]), int(item.shape[1])],
                    "size": _item_size_text(item.shape),
                    "price": item.price,
                    "type": item.type,
                }
            )

    # 追加默认纳入的新物品（审核被拒绝的候选不写入保守结果）
    for state_item in review_items:
        if state_item["origin"] != "new" or not state_item["included"]:
            continue
        shape = (int(state_item["cols"]), int(state_item["rows"]))
        new_item = CatalogItem(
            name=state_item["name"],
            shape=shape,
            quality=state_item["quality"],
            price=int(state_item["price"]),
            type=state_item["type"],
            image=state_item["image"],
        )
        rows.append(new_item)
        icons[_item_key(new_item)] = review_icons[state_item["icon_id"]]

    scanned_valid = sum(1 for card in scanned if card.name is not None)
    report = {
        "version": CODEX_SCAN_VERSION,
        "baseline_count": len(baseline_items),
        "scanned_cards": len(scanned),
        "scanned_valid": scanned_valid,
        "total_after": len(rows),
        "added": added,
        "changes": changes,
        "missing": missing,
        "name_corrections": corrections,
        "issues": all_issues,
    }
    review_state = {
        "version": CODEX_SCAN_VERSION,
        "items": review_items,
        "missing": missing,
        "issues": all_issues,
        "name_corrections": corrections,
        "summary": {
            "baseline_count": len(baseline_items),
            "scanned_cards": len(scanned),
            "scanned_valid": scanned_valid,
            "total_after": len(rows),
            "added": len(added),
            "changes": len(changes),
            "missing": len(missing),
            "issues": len(all_issues),
        },
    }
    return MergeResult(
        rows=rows,
        icons=icons,
        report=report,
        review_state=review_state,
        review_icons=review_icons,
    )


def write_review_bundle(
    state_path: Path,
    icons_path: Path,
    state: Mapping,
    review_icons: Mapping[str, np.ndarray],
) -> None:
    """写出审核状态 JSON 与按 id 索引的图标 npz（供审核服务读取）。"""
    state_path = Path(state_path)
    icons_path = Path(icons_path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_state = state_path.with_name(state_path.name + ".tmp")
    tmp_icons = icons_path.with_name(icons_path.name + ".tmp")
    try:
        tmp_state.write_text(
            json.dumps(state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        ids = sorted(review_icons)
        with open(tmp_icons, "wb") as handle:
            np.savez_compressed(
                handle,
                ids=np.array(ids),
                icons=np.stack([np.asarray(review_icons[i], dtype=np.uint8) for i in ids])
                if ids
                else np.zeros((0, ICON_SIZE, ICON_SIZE, 4), np.uint8),
            )
        os.replace(tmp_state, state_path)
        os.replace(tmp_icons, icons_path)
    finally:
        for tmp in (tmp_state, tmp_icons):
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


def load_review_bundle(
    state_path: Path, icons_path: Path
) -> tuple[dict, dict[str, np.ndarray]]:
    state = json.loads(Path(state_path).read_text(encoding="utf-8"))
    with np.load(icons_path, allow_pickle=False) as data:
        ids = [str(v) for v in data["ids"]]
        arrays = data["icons"]
        icons = {
            icon_id: np.asarray(array, dtype=np.uint8)
            for icon_id, array in zip(ids, arrays)
        }
    return state, icons


def _validate_price(value) -> int:
    if isinstance(value, bool):
        raise ValueError("价格必须是正整数")
    if isinstance(value, int):
        price = value
    elif isinstance(value, str) and value.strip():
        cleaned = value.strip().replace(",", "").replace("，", "")
        if not cleaned.isdigit():
            raise ValueError("价格必须是正整数")
        price = int(cleaned)
    else:
        raise ValueError("价格必须是正整数")
    if price <= 0 or price > _MAX_PRICE:
        raise ValueError("价格超出有效范围")
    return price


def _validate_quality(value) -> str:
    quality = str(value or "").strip()
    if quality not in QUALITIES:
        raise ValueError(f"未知品质：{value}")
    return quality


_VALID_TYPES = set(CODEX_TYPE_ORDER) | {"未知类"}


def _validate_type(value) -> str:
    item_type = str(value or "").strip()
    if item_type not in _VALID_TYPES:
        raise ValueError(f"未知类型：{value}")
    return item_type


def _validate_side(value, label: str) -> int:
    try:
        side = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label}必须是 1~5 的整数")
    if not 1 <= side <= 5:
        raise ValueError(f"{label}必须是 1~5 的整数")
    return side


def apply_review_payload(
    state: Mapping,
    review_icons: Mapping[str, np.ndarray],
    payload: Mapping,
) -> tuple[list[CatalogItem], dict[tuple[tuple[int, int], str, str], np.ndarray], dict]:
    """应用审核页提交的修改，返回最终 rows/icons/更新后的 state。

    payload:
      new_items: [{id, include, name, price, quality, type, rows, cols}]
      existing_updates: [{id, price, type, icon_choice}]
    """
    state = json.loads(json.dumps(state, ensure_ascii=False))
    new_updates = {
        str(row.get("id")): row
        for row in (payload.get("new_items") or [])
        if isinstance(row, Mapping) and row.get("id")
    }
    existing_updates = {
        str(row.get("id")): row
        for row in (payload.get("existing_updates") or [])
        if isinstance(row, Mapping) and row.get("id")
    }

    rows: list[CatalogItem] = []
    icons: dict[tuple[tuple[int, int], str, str], np.ndarray] = {}
    seen_keys: dict[tuple[tuple[int, int], str, str], str] = {}

    for item in state.get("items", []):
        item_id = str(item["id"])
        origin = item.get("origin")
        icon_id = item.get("icon_id")
        if origin == "new":
            update = new_updates.get(item_id, {})
            include = bool(update.get("include", item.get("included", False)))
            item["included"] = include
            if include:
                name = clean_name_text(update.get("name", item.get("name")))
                if not name:
                    raise ValueError("新增物品名称不能为空")
                price = _validate_price(update.get("price", item.get("price")))
                quality = _validate_quality(update.get("quality", item.get("quality")))
                item_type = _validate_type(update.get("type", item.get("type")))
                rows_side = _validate_side(update.get("rows", item.get("rows")), "行数")
                cols_side = _validate_side(update.get("cols", item.get("cols")), "列数")
                item.update(
                    {
                        "name": name,
                        "price": price,
                        "quality": quality,
                        "type": item_type,
                        "rows": rows_side,
                        "cols": cols_side,
                    }
                )
                shape = (cols_side, rows_side)
                catalog_item = CatalogItem(
                    name=name,
                    shape=shape,
                    quality=quality,
                    price=price,
                    type=item_type,
                    image=_image_code(shape),
                )
            else:
                if not update and item.get("included") is False:
                    # 未提交修改且本来就是 excluded 的候选，直接跳过
                    continue
                continue
        else:
            update = existing_updates.get(item_id, {})
            name = str(item["name"])
            quality = str(item["quality"])
            rows_side = _validate_side(item.get("rows"), "行数")
            cols_side = _validate_side(item.get("cols"), "列数")
            shape = (cols_side, rows_side)
            price = _validate_price(update.get("price", item.get("price")))
            item_type = _validate_type(update.get("type", item.get("type")))
            icon_choice = update.get("icon_choice", "current")
            change = item.get("change") or {}
            old_icon_id = change.get("icon_old_id") or item.get("icon_id")
            scan_icon_id = change.get("icon_scan_id")
            if icon_choice == "new" and scan_icon_id in review_icons:
                icon_id = scan_icon_id
            elif icon_choice == "old" and old_icon_id in review_icons:
                icon_id = old_icon_id
            else:
                icon_id = item.get("icon_id")
            item.update({"price": price, "type": item_type, "icon_id": icon_id})
            catalog_item = CatalogItem(
                name=name,
                shape=shape,
                quality=quality,
                price=price,
                type=item_type,
                image=str(item.get("image") or _image_code(shape)),
            )

        key = _item_key(catalog_item)
        if key in seen_keys:
            raise ValueError(
                f"物品重复：{catalog_item.name}（{catalog_item.quality}·{_item_size_text(catalog_item.shape)}）"
            )
        seen_keys[key] = item_id
        if icon_id not in review_icons:
            raise ValueError(f"缺少图标：{catalog_item.name}")
        rows.append(catalog_item)
        icons[key] = np.asarray(review_icons[icon_id], dtype=np.uint8)

    if not rows:
        raise ValueError("物品库不能为空")
    return rows, icons, state


def load_icon_library(path: Path) -> dict[tuple[tuple[int, int], str, str], np.ndarray]:
    """读取 items_icons.npz 为以 (形状, 品质, 名称) 为键的图标字典。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少图标库: {path}")
    with np.load(path, allow_pickle=False) as data:
        names = data["names"]
        shapes = data["shapes"]
        qualities = data["qualities"]
        icons = data["icons"]
        if not (len(names) == len(shapes) == len(qualities) == len(icons)):
            raise ValueError("items_icons.npz 字段长度不一致")
        library: dict[tuple[tuple[int, int], str, str], np.ndarray] = {}
        for name, shape, quality, icon in zip(names, shapes, qualities, icons):
            key = ((int(shape[0]), int(shape[1])), str(quality), str(name))
            library[key] = np.asarray(icon, dtype=np.uint8)
    return library


# ===========================================================================
# 文件写出
# ===========================================================================


CSV_HEADER = ["图片", "尺寸", "面积", "物品名称", "品质", "价格", "种类"]


def library_csv_bytes(rows: Sequence[CatalogItem]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n")
    writer.writerow(CSV_HEADER)
    for item in rows:
        writer.writerow(
            [
                item.image,
                _item_size_text(item.shape),
                int(item.shape[0] * item.shape[1]),
                item.name,
                item.quality,
                f"{int(item.price):,}",
                item.type,
            ]
        )
    return b"\xef\xbb\xbf" + buffer.getvalue().encode("utf-8")


def write_library_files(
    rows: Sequence[CatalogItem],
    icons: Mapping[tuple[tuple[int, int], str, str], np.ndarray],
    csv_path: Path,
    npz_path: Path,
    version: str = LIBRARY_VERSION,
) -> None:
    """原子写出 items.csv + items_icons.npz（先写临时文件，再替换）。"""
    names: list[str] = []
    shapes: list[tuple[int, int]] = []
    qualities: list[str] = []
    arrays: list[np.ndarray] = []
    absent: list[str] = []
    for item in rows:
        key = _item_key(item)
        icon = icons.get(key)
        if icon is None:
            absent.append(item.name)
            continue
        names.append(item.name)
        shapes.append(item.shape)
        qualities.append(item.quality)
        arrays.append(np.asarray(icon, dtype=np.uint8))
    if absent:
        raise ValueError("以下物品缺少图标: " + "、".join(absent))
    if not arrays:
        raise ValueError("物品库为空，拒绝写出")

    csv_path = Path(csv_path)
    npz_path = Path(npz_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    csv_tmp = csv_path.with_name(csv_path.name + ".tmp")
    npz_tmp = npz_path.with_name(npz_path.name + ".tmp")
    try:
        csv_tmp.write_bytes(library_csv_bytes(rows))
        with open(npz_tmp, "wb") as handle:
            np.savez_compressed(
                handle,
                version=np.array(version),
                names=np.array(names),
                shapes=np.array(shapes, np.int16),
                qualities=np.array(qualities, dtype="U4"),
                icons=np.stack(arrays),
            )
        os.replace(npz_tmp, npz_path)
        os.replace(csv_tmp, csv_path)
    finally:
        for tmp in (csv_tmp, npz_tmp):
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


__all__ = [
    "CODEX_SCAN_VERSION",
    "LIBRARY_VERSION",
    "CODEX_LIST_ROI",
    "CODEX_LIST_STABLE_ROI",
    "CODEX_SCROLL_POINT",
    "CODEX_DRAG_START",
    "CODEX_DRAG_END",
    "CODEX_DRAG_STEPS",
    "CODEX_DRAG_STEP_DELAY",
    "CODEX_DRAG_HOLD_SECONDS",
    "CODEX_TYPE_ORDER",
    "CODEX_TYPE_BUTTONS",
    "CODEX_CLEAR_CENTER",
    "CODEX_CLOSE_CENTER",
    "MAX_PAGES_PER_TYPE",
    "CodexCard",
    "CodexPage",
    "MergeResult",
    "clean_name_text",
    "parse_codex_price",
    "select_majority_price",
    "name_roi",
    "price_roi",
    "detect_codex_cards",
    "classify_card_quality",
    "decode_shape_badge",
    "extract_card_icon",
    "icon_similarity",
    "icons_same",
    "icons_duplicate",
    "parse_codex_frame",
    "fill_card_ocr",
    "is_type_selected",
    "has_active_filter",
    "list_region_same",
    "merge_codex_scan",
    "new_item_record",
    "load_icon_library",
    "write_review_bundle",
    "load_review_bundle",
    "apply_review_payload",
    "library_csv_bytes",
    "write_library_files",
]
