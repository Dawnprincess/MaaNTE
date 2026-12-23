# -*- coding: utf-8 -*-
"""结算包裹的整卡分割与图标抠图（0b1c1）。

结算画面与局内仓库的视觉语法不同：

- 每件物品是一张品质色圆角卡片，图标居中；卡片外沿是比填充更亮的同色相描边。
- 偶数宽/高卡片的图标中心可能落在格子边界上，所以不能沿用局内
  ``detect_blocks`` 的“格间亮脊/暗谷逐格合并”，那会把大图标拆成几块。
- 相邻同品质卡的填充/描边可能粘连成一个外部轮廓；每张卡仍有自己的
  品质描边闭合环，卡片内部也只在真正的卡边界处出现品质描边/暗缝。

因此本模块分成四步：

1. 品质 mask：按 HSV 色相把填充+描边归到同一品质；白卡填充有亮白/暗灰
   两种，用“低饱和 + 中高亮”覆盖。
2. 候选：彩/白 mask 的外部轮廓（整卡）＋ 品质描边 mask 的“洞”（卡内区域），
   较大洞可覆盖被误拆的更小 external。
3. 拆分：在候选 bbox 内推断占用格，对每个相邻占用格扫描共享格子边界的
   “品质描边/暗缝 + 两侧填充”，用并查集把没有边界的格子合成一张卡。
   边界可以是整行/整列，也可以只覆盖一段（部分线 / L 形合并），
   拆出的连通分量必须是矩形；非矩形/边界灰区显式记 ``unresolved``，不猜。
4. 校验：面积、bbox 吸附、边缘填充覆盖、嵌套/重叠去重；最后按卡片填充/
   描边色抠出图标，输出带 alpha 的图标（彩色卡按填充—描边渐变线段判背景；
   白卡底色是低饱和灰，保留亮白/彩色图标，不能简单把低饱和都当背景）。

本模块只依赖 cv2/numpy、``core.geometry`` 和同包纯感知模块；不读物品表、
不做图标匹配、不写文件。会话读写/预览在 ``session.py``。
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import Optional, Sequence

import cv2
import numpy as np

try:  # 实机：custom.action.BidKing.sources.live.perceive.warehouse
    from .....core.geometry import (
        COLS,
        SETTLEMENT_SCROLLBAR_TRACK,
        SETTLEMENT_THUMB_TOP,
        SETTLEMENT_VIEW,
    )
except ImportError:  # 离线：BidKing/ 在 sys.path 上，顶层包导入
    from core.geometry import (
        COLS,
        SETTLEMENT_SCROLLBAR_TRACK,
        SETTLEMENT_THUMB_TOP,
        SETTLEMENT_VIEW,
    )

from .blocks import PAGE_BOUNDARY_ROWS
from .frames import build_canvas, detect_page_offsets
from .palette import COLOR_SPECS, QUALITY_NAMES, WHITE

SETTLEMENT_PERCEPTION_VERSION = "0b1c.1"

# 结算卡片填充色（BGR）。与局内调色板同色相，但卡片是独立绘制的圆角块。
CARD_FILL_BGR = {
    "白": (205, 212, 208),
    "绿": (16, 78, 47),
    "蓝": (117, 81, 20),
    "紫": (83, 27, 71),
    "金": (45, 95, 137),
    "红": (45, 15, 132),
}
# 结算卡片描边色（22 会话实帧采样；比填充亮一档，同色相）。
CARD_BORDER_BGR = {
    "白": (174, 174, 174),
    "绿": (33, 147, 78),
    "蓝": (165, 117, 29),
    "紫": (158, 58, 136),
    "金": (58, 121, 179),
    "红": (62, 23, 174),
}

# 候选卡片
MAX_CARD_CELLS = 5
MIN_CARD_PX = 18
MIN_CONTOUR_AREA = 260.0
MIN_AREA_RATIO_EXTERNAL = 0.40
MIN_AREA_RATIO_HOLE = 0.30
MIN_PERIMETER_SCORE = 0.42
MIN_HOLE_FILL_SCORE = 0.15
HOLE_FILL_LOW_SCORE = 0.30
MIN_EDGE_FILL_SCORE = 0.55
SNAP_TOL = 5.0
SNAP_TOL_EDGE = 7.0
BORDER_HOLE_TOL = 24
BORDER_HOLE_CLOSE = 2

# 格子边界：沿缝两端让 5px 避开卡片圆角；两侧各取 3px 填充带。
# 真实卡边界一定有一对品质描边（两张卡各一条），描边可能离格子边界
# 2–4px；暗缝单独不能拆卡（图标阴影/手柄也会形成暗线）。
SEAM_PAD = 5
SEAM_HALF = 1
SEAM_BORDER_HALF = 4
SEAM_SIDE_BAND = (3, 6)
SEAM_SIDE_FILL_MIN = 0.50
SEAM_SIDE_FILL_TOL = 38
SEAM_BORDER_TOL = 30
SEAM_DARK_VAL = 55
WALL_FRACTION = 0.60
WALL_RUN = 0.45
WALL_STRONG_BORDER = 0.85
WALL_STRONG_BORDER_RUN = 0.50
WALL_AMBIGUOUS_FRACTION = 0.55
WALL_AMBIGUOUS_BORDER = 0.70
WALL_AMBIGUOUS_RUN = 0.45
WALL_DARK_AMBIGUOUS_FRACTION = 0.85
WALL_DARK_AMBIGUOUS_RUN = 0.70
WALL_DARK_MIN_BORDER = 0.20

# 占用格：格子内缩 5px 后，品质 mask 覆盖率高于阈值才算卡的一部分；
# 被深色图标完全盖住的内部格（不连通候选 bbox 外沿）整体补洞。
# 这样 L 形误合并的缺角仍会保留，而 5×5 卡中心被图标盖住的 2×2 会补回。
OCCUPANCY_PAD = 5
OCCUPANCY_MIN = 0.08

# 图标抠图
ICON_INSET = 2
ICON_MIN_AREA_RATIO = 0.015
ICON_MIN_PIXELS = 12
ICON_FILL_TOL = 34
ICON_COLOR_SAMPLE_TOL = 28
ICON_CARD_FALLBACK_FLAGS = ("low_contrast",)


@dataclass(frozen=True)
class SeamScore:
    """一条格子边界的证据。

    ``border_fraction``/``dark_fraction`` 都要求两侧是卡片填充；
    ``border_any`` 只看边界附近是否有品质描边，不要求两侧（图标盖住
    两侧时仍可能拆出两张卡）。比例均为 0..1，``run`` 是最长连续段占比。
    """

    border_fraction: float
    dark_fraction: float
    fraction: float
    run: float
    border_any: float
    page_boundary: bool = False

    @property
    def evidence(self) -> float:
        return max(self.fraction, self.border_any)


@dataclass
class IconCrop:
    """一张卡片的图标裁剪结果。

    ``mode``：
      - ``cutout``：按卡片填充/描边色抠出前景，``image``/``alpha`` 同尺寸；
      - ``card``：前景不可靠（白卡白图标/低对比），退回整卡 crop；
      - ``none``：卡片 crop 为空。
    """

    bbox: Optional[tuple[int, int, int, int]] = None  # x, y, w, h（相对整卡）
    area: int = 0
    blobs: int = 0
    mode: str = "none"
    flags: list[str] = dc_field(default_factory=list)
    image: Optional[np.ndarray] = None  # BGR
    alpha: Optional[np.ndarray] = None  # uint8 0/255

    def to_dict(self) -> dict:
        return {
            "bbox": list(self.bbox) if self.bbox else None,
            "area": self.area,
            "blobs": self.blobs,
            "mode": self.mode,
            "flags": list(self.flags),
        }


@dataclass
class SettlementCard:
    """结算包裹里的一张品质卡。

    ``bbox`` 是 0 基闭区间的格子坐标 (r0, c0, r1, c1)，``pos`` 是
    (列, 行)，``shape`` 是 (列数, 行数) —— 与 ``KnownItem`` 一致。
    """

    card_id: str
    quality: str
    bbox: tuple[int, int, int, int]
    raw_bbox: tuple[int, int, int, int]  # 像素 x, y, w, h（拆分后为整格）
    area: float
    score: float
    edge_fill: float
    source: str  # external | holes
    flags: list[str] = dc_field(default_factory=list)
    occupied_cells: Optional[int] = None
    icon: Optional[IconCrop] = None

    @property
    def pos(self) -> tuple[int, int]:
        return self.bbox[1], self.bbox[0]

    @property
    def shape(self) -> tuple[int, int]:
        return self.bbox[3] - self.bbox[1] + 1, self.bbox[2] - self.bbox[0] + 1

    @property
    def cells(self) -> int:
        cols, rows = self.shape
        return cols * rows

    @property
    def unresolved(self) -> bool:
        return "unresolved" in self.flags

    def add_flag(self, name: str) -> None:
        if name not in self.flags:
            self.flags.append(name)

    def to_dict(self) -> dict:
        return {
            "id": self.card_id,
            "quality": self.quality,
            "bbox": list(self.bbox),
            "pos": list(self.pos),
            "shape": list(self.shape),
            "raw_bbox": list(self.raw_bbox),
            "area": round(self.area, 1),
            "score": round(self.score, 3),
            "edge_fill": round(self.edge_fill, 3),
            "source": self.source,
            "flags": list(self.flags),
            "unresolved": self.unresolved,
            "occupied_cells": self.occupied_cells,
            "icon": self.icon.to_dict() if self.icon else None,
        }


@dataclass
class SettlementDetection:
    """一帧结算包裹的分割结果。"""

    cards: list[SettlementCard]
    unresolved: list[dict]
    stats: dict

    def to_dict(self) -> dict:
        return {
            "perception_version": SETTLEMENT_PERCEPTION_VERSION,
            "stats": self.stats,
            "cards": [card.to_dict() for card in self.cards],
            "unresolved": [dict(entry) for entry in self.unresolved],
        }


@dataclass
class SettlementPerception:
    """结算三页 -> 合并画布 -> 卡片分割。"""

    pages: list[Optional[np.ndarray]]
    offsets: list[float]
    canvas: np.ndarray
    detection: SettlementDetection


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def _spec_map():
    return {spec.name: spec for spec in COLOR_SPECS}


def quality_masks(canvas: np.ndarray) -> dict[str, np.ndarray]:
    """按品质生成二值 mask（255 = 该品质的填充或描边）。"""
    hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0].astype(np.int16)
    sat = hsv[:, :, 1].astype(np.int16)
    val = hsv[:, :, 2].astype(np.int16)
    specs = _spec_map()
    masks: dict[str, np.ndarray] = {}
    for name in QUALITY_NAMES:
        if name == WHITE:
            # 白卡 fill 有亮白≈205 和暗灰≈93 两种，描边≈174；
            # V>=70 覆盖两者，仍排除暗背景/灰轮廓（V<60）。
            masks[name] = (((sat < 30) & (val >= 70)).astype(np.uint8) * 255)
            continue
        spec = specs[name]
        distance = np.abs(hue - spec.hue)
        distance = np.minimum(distance, 180 - distance)
        mask = (
            (distance <= spec.hue_tol)
            & (sat >= spec.sat_min)
            & (val >= spec.val_min)
        )
        masks[name] = (mask.astype(np.uint8) * 255)
    return masks


def _cell_size(canvas: np.ndarray) -> float:
    return canvas.shape[1] / COLS


def _snap_bbox(x: int, y: int, w: int, h: int, cell: float) -> tuple[int, int, int, int]:
    """像素 bbox -> 闭区间格子 bbox (r0, c0, r1, c1)。"""
    r0 = round(y / cell)
    c0 = round(x / cell)
    r1 = round((y + h) / cell) - 1
    c1 = round((x + w) / cell) - 1
    if r1 < r0:
        r1 = r0
    if c1 < c0:
        c1 = c0
    return r0, c0, r1, c1


def _clamp_bbox(bbox: tuple[int, int, int, int], rows: int, cols: int):
    r0, c0, r1, c1 = bbox
    return (
        max(0, min(rows - 1, r0)),
        max(0, min(cols - 1, c0)),
        max(0, min(rows - 1, r1)),
        max(0, min(cols - 1, c1)),
    )


def _pixel_bbox(bbox: tuple[int, int, int, int], cell: float) -> tuple[int, int, int, int]:
    r0, c0, r1, c1 = bbox
    x0 = int(round(c0 * cell))
    y0 = int(round(r0 * cell))
    x1 = int(round((c1 + 1) * cell))
    y1 = int(round((r1 + 1) * cell))
    return x0, y0, x1, y1


def _crop_card(canvas: np.ndarray, card: SettlementCard, cell: float) -> np.ndarray:
    x0, y0, x1, y1 = _pixel_bbox(card.bbox, cell)
    height, width = canvas.shape[:2]
    return canvas[max(0, y0) : min(height, y1), max(0, x0) : min(width, x1)].copy()


def card_crop(canvas: np.ndarray, card: SettlementCard) -> np.ndarray:
    """整卡像素裁剪（公开给会话落盘/contact sheet 用）。"""
    return _crop_card(canvas, card, _cell_size(canvas))


def _color_distance(pixels: np.ndarray, target) -> np.ndarray:
    target = np.array(target, dtype=np.int16)
    return np.abs(pixels.astype(np.int16) - target).max(axis=-1)


def _is_white_pixel(bgr: np.ndarray) -> np.ndarray:
    """低饱和中高亮：白卡填充/描边的共同特征。"""
    pixels = bgr.astype(np.int16)
    high = pixels.max(axis=-1)
    low = pixels.min(axis=-1)
    return (high - low <= 30) & (high >= 60)


def _edge_fill_coverage(
    canvas: np.ndarray, quality: str, bbox: tuple[int, int, int, int], cell: float
) -> float:
    """bbox 内沿 2–5px 一圈与卡片填充/描边色的接近程度。

    真实卡片外沿一圈是描边、往内是填充，覆盖率很高；被误当成卡片的
    图标碎片（例如彩卡上的白色图标）在这一圈仍是彩卡底色，覆盖率接近 0。
    """
    r0, c0, r1, c1 = bbox
    y0 = int(round(r0 * cell)) + 2
    y1 = int(round((r1 + 1) * cell)) - 2
    x0 = int(round(c0 * cell)) + 2
    x1 = int(round((c1 + 1) * cell)) - 2
    height, width = canvas.shape[:2]
    y0, y1 = max(0, y0), min(height, y1)
    x0, x1 = max(0, x0), min(width, x1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0
    pieces = []
    for yy in range(y0, y1):
        pieces.append(canvas[yy, x0 : x0 + 4])
        pieces.append(canvas[yy, x1 - 4 : x1])
    for xx in range(x0, x1):
        pieces.append(canvas[y0 : y0 + 4, xx])
        pieces.append(canvas[y1 - 4 : y1, xx])
    pixels = np.concatenate([piece.reshape(-1, 3) for piece in pieces if piece.size])
    if not len(pixels):
        return 0.0
    if quality == WHITE:
        return float(_is_white_pixel(pixels).mean())
    fill = CARD_FILL_BGR[quality]
    border = CARD_BORDER_BGR[quality]
    distance = np.minimum(
        _color_distance(pixels, fill), _color_distance(pixels, border)
    )
    return float((distance <= 40).mean())


def _perimeter_score(
    mask: np.ndarray, bbox: tuple[int, int, int, int], cell: float
) -> float:
    """品质 mask 在 bbox 外沿一圈的覆盖率。"""
    r0, c0, r1, c1 = bbox
    y0, y1 = int(r0 * cell), int((r1 + 1) * cell)
    x0, x1 = int(c0 * cell), int((c1 + 1) * cell)
    height, width = mask.shape[:2]
    y0, y1 = max(0, y0), min(height, y1)
    x0, x1 = max(0, x0), min(width, x1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0
    pieces = []
    for yy in range(y0 + 1, y1 - 1):
        pieces.append(mask[yy, x0 + 1 : x0 + 4])
        pieces.append(mask[yy, x1 - 4 : x1 - 1])
    for xx in range(x0 + 1, x1 - 1):
        pieces.append(mask[y0 + 1 : y0 + 4, xx])
        pieces.append(mask[y1 - 4 : y1 - 1, xx])
    ring = np.concatenate([piece.reshape(-1) for piece in pieces if piece.size])
    if not ring.size:
        return 0.0
    return float((ring > 0).mean())


def _hole_fill_score(
    canvas: np.ndarray, quality: str, bbox: tuple[int, int, int, int], cell: float
) -> float:
    """描边洞的内圈与卡片填充色的接近程度。"""
    r0, c0, r1, c1 = bbox
    y0 = max(0, int(r0 * cell) + 3)
    y1 = min(canvas.shape[0], int((r1 + 1) * cell) - 3)
    x0 = max(0, int(c0 * cell) + 3)
    x1 = min(canvas.shape[1], int((c1 + 1) * cell) - 3)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0
    pieces = []
    for yy in range(y0, y1):
        pieces.append(canvas[yy, x0 : x0 + 2])
        pieces.append(canvas[yy, x1 - 2 : x1])
    for xx in range(x0, x1):
        pieces.append(canvas[y0 : y0 + 2, xx])
        pieces.append(canvas[y1 - 2 : y1, xx])
    pixels = np.concatenate([piece.reshape(-1, 3) for piece in pieces if piece.size])
    if not len(pixels):
        return 0.0
    if quality == WHITE:
        return float(_is_white_pixel(pixels).mean())
    fill = CARD_FILL_BGR[quality]
    return float((_color_distance(pixels, fill) <= 38).mean())


def _make_card(
    quality: str,
    bbox: tuple[int, int, int, int],
    raw_bbox: tuple[int, int, int, int],
    area: float,
    score: float,
    source: str,
    flags: Optional[list[str]] = None,
) -> SettlementCard:
    return SettlementCard(
        card_id="",
        quality=quality,
        bbox=bbox,
        raw_bbox=raw_bbox,
        area=area,
        score=float(score),
        edge_fill=0.0,
        source=source,
        flags=list(flags or []),
    )


# ---------------------------------------------------------------------------
# 候选卡片
# ---------------------------------------------------------------------------


def _external_candidates(
    canvas: np.ndarray, masks: dict[str, np.ndarray], cell: float
) -> tuple[list[SettlementCard], list[dict], int]:
    """按品质 mask 的外部轮廓找整卡。
    external的mask，边框+填充都是白色，中间是黑窟窿（图标）
    """
    height, width = canvas.shape[:2]
    cards: list[SettlementCard] = []
    rejected: list[dict] = []
    nested_icon_candidates = 0
    # 2.遍历每种品质
    for quality, mask in masks.items():
        # 返回轮廓列表
        # finContours返回连通的白色区域的外边界
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        # 3.遍历每个轮廓
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            # 去掉太小的轮廓
            if w < MIN_CARD_PX or h < MIN_CARD_PX:
                continue
            contour_area = float(cv2.contourArea(contour))
            if contour_area < MIN_CONTOUR_AREA:
                continue
            # 将像素矩形吸附到网格坐标(top,left,bottom,right)，并排除掉一些不可能的形状大小
            bbox = _snap_bbox(x, y, w, h, cell)
            rows, cols = bbox[2] - bbox[0] + 1, bbox[3] - bbox[1] + 1
            if not (1 <= rows <= MAX_CARD_CELLS and 1 <= cols <= MAX_CARD_CELLS):
                continue
            card_area = rows * cols * cell * cell
            if contour_area < MIN_AREA_RATIO_EXTERNAL * card_area:
                continue
            # 4.对齐误差检查，边界与网格偏差
            edge = x + w >= width - 2 or y + h >= height - 2
            error = max(
                abs(x - bbox[1] * cell),
                abs(x + w - (bbox[3] + 1) * cell),
                abs(y - bbox[0] * cell),
                abs(y + h - (bbox[2] + 1) * cell),
            )
            if error > (SNAP_TOL_EDGE if edge else SNAP_TOL):
                continue
            # 5.周长得分+边缘填充
            # 检查矩形四周边缘是否被该品质像素覆盖（卡片边框应该完整）
            score = _perimeter_score(mask, bbox, cell)
            if score < MIN_PERIMETER_SCORE:
                continue
            # 检查边缘内部颜色是否为该品质
            edge_fill = _edge_fill_coverage(canvas, quality, bbox, cell)
            if edge_fill < MIN_EDGE_FILL_SCORE:
                # 如果不是，则可能将图标识别为整卡，记在reject
                nested_icon_candidates += 1
                rejected.append(
                    {
                        "quality": quality,
                        "bbox": list(bbox),
                        "source": "external",
                        "reason": "low_edge_fill",
                        "score": round(score, 3),
                        "edge_fill": round(edge_fill, 3),
                    }
                )
                continue
            # 通过，生成卡牌
            flags = ["edge_clipped"] if edge else []
            card = _make_card(
                quality, bbox, (x, y, w, h), contour_area, score, "external", flags
            )
            card.edge_fill = edge_fill
            cards.append(card)
    return cards, rejected, nested_icon_candidates


def _hole_candidates(
    canvas: np.ndarray, cell: float
) -> tuple[list[SettlementCard], list[dict]]:
    """按品质描边 mask 的“洞”找卡内区域。

    每张卡的描边是一个闭合环，环内就是卡内区域；相邻同品质卡即使外部
    轮廓粘在一起，也各自有一个洞。洞的 bbox 比整卡略小，但通常吸附到
    同一组格子，可作为 external 的补充/纠错。

    external找闭合环的外轮廓，得整卡区域bbox
    hole找闭合环的内轮廓，得卡内区域bbox
    """
    height, width = canvas.shape[:2]
    cards: list[SettlementCard] = []
    rejected: list[dict] = []
    for quality in QUALITY_NAMES:
        # 做mask，查询边框颜色，计算画布上每个像素与边框颜色的差距，差距小的记为true，大的false
        # 因此最终的mask，只有边框是白色，填充和图标都是黑色
        border = np.array(CARD_BORDER_BGR[quality], dtype=np.int16)
        distance = np.abs(canvas.astype(np.int16) - border).max(axis=2)
        mask = ((distance <= BORDER_HOLE_TOL).astype(np.uint8) * 255)
        # 补小缺口，可能边框并不闭合（识别原因）
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, np.ones((BORDER_HOLE_CLOSE, BORDER_HOLE_CLOSE), np.uint8)
        )
        # 拿到该边框的外轮廓和内轮廓，洞即是内轮廓描出来的区域
        # contours是轮廓点集列表，hierarchy是轮廓关系（并列包含关系），contours[i]与hierarchy[0][i]的轮廓的点集。
        contours, hierarchy = cv2.findContours(
            mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        if hierarchy is None:
            continue
        for index, contour in enumerate(contours):
            # 只取洞（有父轮廓）；外轮廓交给 external 路径。
            # 该参数为-1表示无父轮廓（外轮廓），跳过。为n，表示是n轮廓的子轮廓
            if hierarchy[0][index][3] == -1:
                continue
            #过滤掉太小的洞
            x, y, w, h = cv2.boundingRect(contour)
            contour_area = float(cv2.contourArea(contour))
            if w < MIN_CARD_PX or h < MIN_CARD_PX or contour_area < MIN_CONTOUR_AREA:
                continue
            bbox = _snap_bbox(x, y, w, h, cell)
            rows, cols = bbox[2] - bbox[0] + 1, bbox[3] - bbox[1] + 1
            if not (1 <= rows <= MAX_CARD_CELLS and 1 <= cols <= MAX_CARD_CELLS):
                continue
            card_area = rows * cols * cell * cell
            if contour_area < MIN_AREA_RATIO_HOLE * card_area:
                continue
            # 填充评分
            fill_score = _hole_fill_score(canvas, quality, bbox, cell)
            if fill_score < MIN_HOLE_FILL_SCORE:
                continue
            # 边缘填充率
            edge_fill = _edge_fill_coverage(canvas, quality, bbox, cell)
            if edge_fill < MIN_EDGE_FILL_SCORE:
                rejected.append(
                    {
                        "quality": quality,
                        "bbox": list(bbox),
                        "source": "holes",
                        "reason": "low_edge_fill",
                        "score": round(fill_score, 3),
                        "edge_fill": round(edge_fill, 3),
                    }
                )
                continue
            # 通过，制作卡牌
            edge = x + w >= width - 2 or y + h >= height - 2
            flags = ["hole_only"]
            if fill_score < HOLE_FILL_LOW_SCORE:
                flags.append("hole_fill_low")
            if edge:
                flags.append("edge_clipped")
            card = _make_card(
                quality, bbox, (x, y, w, h), contour_area, fill_score, "holes", flags
            )
            card.edge_fill = edge_fill
            cards.append(card)
    return cards, rejected


# ---------------------------------------------------------------------------
# 格子边界拆分
# ---------------------------------------------------------------------------


def _occupancy(mask: np.ndarray, bbox: tuple[int, int, int, int], cell: float):
    """候选 bbox 内每个格子是否有卡片像素（bool 矩阵）。"""
    r0, c0, r1, c1 = bbox
    rows, cols = r1 - r0 + 1, c1 - c0 + 1
    occ = [[False] * cols for _ in range(rows)]
    height, width = mask.shape[:2]
    for rr in range(rows):
        for cc in range(cols):
            x0 = int(round((c0 + cc) * cell)) + OCCUPANCY_PAD
            y0 = int(round((r0 + rr) * cell)) + OCCUPANCY_PAD
            x1 = int(round((c0 + cc + 1) * cell)) - OCCUPANCY_PAD
            y1 = int(round((r0 + rr + 1) * cell)) - OCCUPANCY_PAD
            x0, x1 = max(0, x0), min(width, x1)
            y0, y1 = max(0, y0), min(height, y1)
            if x1 <= x0 or y1 <= y0:
                continue
            patch = mask[y0:y1, x0:x1]
            if patch.size and float((patch > 0).mean()) >= OCCUPANCY_MIN:
                occ[rr][cc] = True
    return _fill_occupancy_holes(occ)


def _fill_occupancy_holes(occ: list[list[bool]]) -> list[list[bool]]:
    """补上被深色图标盖住的内部空洞。

    从 bbox 边界的空格泛洪；凡是不与外部连通的空格都视为卡片内部
    （图标盖住了填充），补成占用。L 形误合并的缺角与外沿连通，不会被补。
    """
    rows, cols = len(occ), len(occ[0]) if occ else 0
    if not rows or not cols:
        return occ
    outside = [[False] * cols for _ in range(rows)]
    stack: list[tuple[int, int]] = []
    for rr in range(rows):
        for cc in range(cols):
            if (rr in (0, rows - 1) or cc in (0, cols - 1)) and not occ[rr][cc]:
                stack.append((rr, cc))
                outside[rr][cc] = True
    while stack:
        rr, cc = stack.pop()
        for nr, nc in (
            (rr - 1, cc),
            (rr + 1, cc),
            (rr, cc - 1),
            (rr, cc + 1),
        ):
            if (
                0 <= nr < rows
                and 0 <= nc < cols
                and not occ[nr][nc]
                and not outside[nr][nc]
            ):
                outside[nr][nc] = True
                stack.append((nr, nc))
    filled = [
        [occ[rr][cc] or not outside[rr][cc] for cc in range(cols)]
        for rr in range(rows)
    ]
    # 窄条卡（1×N/N×1）没有“内部”：中间格被图标盖住时与外沿连通，
    # 但它上下（或左右）都是卡。沿任一轴两侧都被占的空格也算内部。
    changed = True
    while changed:
        changed = False
        for rr in range(rows):
            for cc in range(cols):
                if filled[rr][cc]:
                    continue
                horizontal = (
                    cc > 0
                    and cc + 1 < cols
                    and filled[rr][cc - 1]
                    and filled[rr][cc + 1]
                )
                vertical = (
                    rr > 0
                    and rr + 1 < rows
                    and filled[rr - 1][cc]
                    and filled[rr + 1][cc]
                )
                if horizontal or vertical:
                    filled[rr][cc] = True
                    changed = True
    return filled


def _join_pixels(*bands: np.ndarray) -> np.ndarray:
    parts = [band.reshape(-1, 3) for band in bands if band is not None and band.size]
    if not parts:
        return np.empty((0, 3), dtype=np.uint8)
    return np.concatenate(parts)


# 白卡填充有两种亮度（亮白 205 / 暗灰 93）；描边 174 不算填充。
WHITE_FILL_BGR = ((205, 212, 208), (93, 93, 93))


def _side_fill_fraction(pixels: np.ndarray, quality: str) -> float:
    """边缝两侧 3–6px 是否仍是该卡的填充色。

    只看填充不看描边：真实卡边界两侧各是卡内填充；若把描边也算作
    侧填充，白卡上的金属/灰色图标（颜色接近描边 174）会被误当成卡边界。
    """
    if not len(pixels):
        return 0.0
    if quality == WHITE:
        distance = np.minimum(
            _color_distance(pixels, WHITE_FILL_BGR[0]),
            _color_distance(pixels, WHITE_FILL_BGR[1]),
        )
        return float((distance <= SEAM_SIDE_FILL_TOL).mean())
    fill = CARD_FILL_BGR[quality]
    return float((_color_distance(pixels, fill) <= SEAM_SIDE_FILL_TOL).mean())


def _scan_seam(
    canvas: np.ndarray,
    val: np.ndarray,
    quality: str,
    orientation: str,
    cross: int,
    along0: int,
    along1: int,
    page_boundary: bool = False,
) -> SeamScore:
    """扫描一条格子边界（横/竖），返回描边/暗缝+两侧填充的证据。"""
    height, width = canvas.shape[:2]
    along0 = max(0, int(round(along0)))
    along1 = min(height if orientation == "v" else width, int(round(along1)))
    if along1 - along0 < 6:
        return SeamScore(0.0, 0.0, 0.0, 0.0, 0.0, page_boundary)

    border = CARD_BORDER_BGR[quality]
    border_flags: list[bool] = []
    border_any: list[bool] = []
    dark_flags: list[bool] = []
    combined: list[bool] = []
    band = SEAM_SIDE_BAND

    for along in range(along0, along1):
        if orientation == "v":
            border_strip = canvas[
                along, max(0, cross - SEAM_BORDER_HALF) : cross + SEAM_BORDER_HALF + 1
            ]
            dark_strip = val[
                along, max(0, cross - SEAM_HALF) : cross + SEAM_HALF + 1
            ]
            left = canvas[along, max(0, cross - band[1]) : max(0, cross - band[0])]
            right = canvas[along, cross + band[0] : cross + band[1]]
        else:
            border_strip = canvas[
                max(0, cross - SEAM_BORDER_HALF) : cross + SEAM_BORDER_HALF + 1, along
            ]
            dark_strip = val[
                max(0, cross - SEAM_HALF) : cross + SEAM_HALF + 1, along
            ]
            top = canvas[max(0, cross - band[1]) : max(0, cross - band[0]), along]
            bottom = canvas[cross + band[0] : cross + band[1], along]
        if not len(border_strip):
            continue
        border_hit = bool(
            (_color_distance(border_strip.reshape(-1, 3), border) <= SEAM_BORDER_TOL).any()
        )
        dark = bool((dark_strip <= SEAM_DARK_VAL).any())
        sides = _join_pixels(left, right) if orientation == "v" else _join_pixels(top, bottom)
        side_ok = _side_fill_fraction(sides, quality) >= SEAM_SIDE_FILL_MIN
        border_any.append(border_hit)
        border_flags.append(border_hit and side_ok)
        dark_flags.append(dark and side_ok)
        combined.append((border_hit and side_ok) or (dark and side_ok))

    total = len(combined)
    if total == 0:
        return SeamScore(0.0, 0.0, 0.0, 0.0, 0.0, page_boundary)
    best = current = 0
    for flag in combined:
        current = current + 1 if flag else 0
        best = max(best, current)
    return SeamScore(
        border_fraction=sum(border_flags) / total,
        dark_fraction=sum(dark_flags) / total,
        fraction=sum(combined) / total,
        run=best / total,
        border_any=sum(border_any) / total,
        page_boundary=page_boundary,
    )


def _wall_status(score: SeamScore) -> tuple[bool, bool]:
    """(是否确定拆, 是否灰区)。

    只有品质描边能确定拆卡：相邻同色卡各有一条描边，两张卡的描边之间
    才是暗缝。纯暗缝（图标阴影、手柄、页缝）一律不拆；暗缝且两侧都是
    卡片填充时只记灰区，不悄悄合并也不硬拆。
    """
    strong = (
        score.border_fraction >= WALL_FRACTION and score.run >= WALL_RUN
    ) or (
        score.border_any >= WALL_STRONG_BORDER
        and score.run >= WALL_STRONG_BORDER_RUN
    )
    ambiguous = not strong and (
        (
            score.run >= WALL_AMBIGUOUS_RUN
            and (
                score.border_fraction >= WALL_AMBIGUOUS_FRACTION
                or score.border_any >= WALL_AMBIGUOUS_BORDER
            )
        )
        or (
            score.border_any >= WALL_DARK_MIN_BORDER
            and score.dark_fraction >= WALL_DARK_AMBIGUOUS_FRACTION
            and score.run >= WALL_DARK_AMBIGUOUS_RUN
        )
    )
    return strong, ambiguous


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, node: int) -> int:
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[node] != root:
            self.parent[node], node = root, self.parent[node]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def _decompose_candidate(
    canvas: np.ndarray,
    card: SettlementCard,
    mask: np.ndarray,
    val: np.ndarray,
    cell: float,
) -> tuple[list[SettlementCard], list[dict]]:
    """把一个候选拆成若干矩形卡；部分线/连通分量法。
    候选卡可能因为相邻，是一整个轮廓，这一部分要把独立的卡拆分出来。
    输入：画布canvas,候选卡card,该品质二值矩阵mask,画布亮度矩阵val,方格大小cell
    输出：卡牌list[SettlementCard],unsolved卡牌list[dict]
    """
    # 占用太少，没什么可拆，返回
    r0, c0, r1, c1 = card.bbox
    rows, cols = r1 - r0 + 1, c1 - c0 + 1
    if rows * cols <= 1:
        return [card], []

    # 计算该card的格子是否被mask覆盖(有内容)
    occ = _occupancy(mask, card.bbox, cell)
    occupied = sum(1 for row in occ for flag in row if flag)
    if occupied == 0:
        return [card], []

    uf = _UnionFind(rows * cols)
    ambiguous_pairs: list[dict] = []

    def index(rr: int, cc: int) -> int:
        return rr * cols + cc

    # 对候选块的每个格子判断右相邻和下相邻是否有暗缝
    for rr in range(rows):
        for cc in range(cols):
            if not occ[rr][cc]:
                continue
            if cc + 1 < cols and occ[rr][cc + 1]:
                cross = int(round((c0 + cc + 1) * cell))
                along0 = int(round((r0 + rr) * cell)) + SEAM_PAD
                along1 = int(round((r0 + rr + 1) * cell)) - SEAM_PAD
                score = _scan_seam(canvas, val, card.quality, "v", cross, along0, along1)
                strong, ambiguous = _wall_status(score)
                if not strong:
                    uf.union(index(rr, cc), index(rr, cc + 1))
                    if ambiguous:
                        ambiguous_pairs.append(
                            {
                                "orientation": "v",
                                "row": r0 + rr,
                                "col": c0 + cc,
                                "fraction": round(score.fraction, 3),
                                "run": round(score.run, 3),
                                "border_any": round(score.border_any, 3),
                            }
                        )
            if rr + 1 < rows and occ[rr + 1][cc]:
                cross = int(round((r0 + rr + 1) * cell))
                along0 = int(round((c0 + cc) * cell)) + SEAM_PAD
                along1 = int(round((c0 + cc + 1) * cell)) - SEAM_PAD
                page = (r0 + rr + 1) in PAGE_BOUNDARY_ROWS
                score = _scan_seam(
                    canvas, val, card.quality, "h", cross, along0, along1, page
                )
                strong, ambiguous = _wall_status(score)
                if not strong:
                    uf.union(index(rr, cc), index(rr + 1, cc))
                    if ambiguous:
                        ambiguous_pairs.append(
                            {
                                "orientation": "h",
                                "row": r0 + rr,
                                "col": c0 + cc,
                                "page_boundary": page,
                                "fraction": round(score.fraction, 3),
                                "run": round(score.run, 3),
                                "border_any": round(score.border_any, 3),
                            }
                        )

    # 收集连通块
    groups: dict[int, list[tuple[int, int]]] = {}
    for rr in range(rows):
        for cc in range(cols):
            if occ[rr][cc]:
                groups.setdefault(uf.find(index(rr, cc)), []).append((r0 + rr, c0 + cc))

    # 如果只有一个连通块，并且占满格子，可以认为该候选块就是一张卡，可以直接返回，如果有模糊边带上flag返回
    if len(groups) == 1:
        cells = next(iter(groups.values()))
        if len(cells) == rows * cols and not ambiguous_pairs:
            return [card], []
        if len(cells) == rows * cols:
            card.add_flag("ambiguous_line")
            card.add_flag("unresolved")
            return [card], [
                {
                    "kind": "card",
                    "card_id": "",
                    "bbox": list(card.bbox),
                    "quality": card.quality,
                    "reason": "ambiguous_line",
                    "pairs": ambiguous_pairs[:6],
                }
            ]

    # 记录模糊格子
    ambiguous_cells = {
        (pair["row"], pair["col"]) for pair in ambiguous_pairs
    } | {
        (pair["row"] + 1, pair["col"]) for pair in ambiguous_pairs if pair["orientation"] == "h"
    } | {
        (pair["row"], pair["col"] + 1) for pair in ambiguous_pairs if pair["orientation"] == "v"
    }

    # 按连通块生成卡牌
    pieces: list[SettlementCard] = []
    unresolved: list[dict] = []
    multi = len(groups) > 1
    for cells in groups.values():
        pr0 = min(cell[0] for cell in cells)
        pc0 = min(cell[1] for cell in cells)
        pr1 = max(cell[0] for cell in cells)
        pc1 = max(cell[1] for cell in cells)
        piece_area = len(cells) * cell * cell
        flags = list(card.flags)
        if multi:
            flags.append("wall_split")
        rect = len(cells) == (pr1 - pr0 + 1) * (pc1 - pc0 + 1)
        x0, y0, x1, y1 = _pixel_bbox((pr0, pc0, pr1, pc1), cell)
        piece = _make_card(
            card.quality,
            (pr0, pc0, pr1, pc1),
            (x0, y0, x1 - x0, y1 - y0),
            piece_area,
            card.score,
            card.source,
            flags,
        )
        piece.edge_fill = card.edge_fill
        piece.occupied_cells = len(cells)
        if not rect:
            piece.add_flag("ambiguous_shape")
            piece.add_flag("unresolved")
            unresolved.append(
                {
                    "kind": "card",
                    "card_id": "",
                    "bbox": list(piece.bbox),
                    "quality": piece.quality,
                    "reason": "ambiguous_shape",
                    "occupied_cells": len(cells),
                }
            )
        elif any(cell in ambiguous_cells for cell in cells):
            piece.add_flag("ambiguous_line")
            piece.add_flag("unresolved")
            unresolved.append(
                {
                    "kind": "card",
                    "card_id": "",
                    "bbox": list(piece.bbox),
                    "quality": piece.quality,
                    "reason": "ambiguous_line",
                    "pairs": [
                        pair
                        for pair in ambiguous_pairs
                        if (pair["row"], pair["col"]) in cells
                        or (
                            pair["orientation"] == "h"
                            and (pair["row"] + 1, pair["col"]) in cells
                        )
                        or (
                            pair["orientation"] == "v"
                            and (pair["row"], pair["col"] + 1) in cells
                        )
                    ][:6],
                }
            )
        pieces.append(piece)
    return pieces, unresolved


# ---------------------------------------------------------------------------
# 去重、校验与图标
# ---------------------------------------------------------------------------


def _overlap_ratio(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> float:
    ar0, ac0, ar1, ac1 = a
    br0, bc0, br1, bc1 = b
    rows = max(0, min(ar1, br1) - max(ar0, br0) + 1)
    cols = max(0, min(ac1, bc1) - max(ac0, bc0) + 1)
    inter = rows * cols
    if inter == 0:
        return 0.0
    a_cells = (ar1 - ar0 + 1) * (ac1 - ac0 + 1)
    b_cells = (br1 - br0 + 1) * (bc1 - bc0 + 1)
    return inter / min(a_cells, b_cells)


def _contains(
    outer: tuple[int, int, int, int], inner: tuple[int, int, int, int]
) -> bool:
    or0, oc0, or1, oc1 = outer
    ir0, ic0, ir1, ic1 = inner
    return or0 <= ir0 and or1 >= ir1 and oc0 <= ic0 and oc1 >= ic1


def _dedupe_and_resolve(
    cards: list[SettlementCard],
) -> tuple[list[SettlementCard], list[dict], dict]:
    """同 bbox 去重、重叠冲突显式记录、嵌套候选静默去掉。

    顺序很重要！！！：先解决部分重叠，再做嵌套判断。否则一个错误的“大卡”
    可能先把真实小卡吞掉，随后自己又因与别的卡重叠被丢弃，真实小卡
    就凭空消失了（203529 的白色 1×1 曾因此丢失）。
    """
    # 相同bbox按edge_fill,score,cells,source来比较，决定更优
    by_bbox: dict[tuple[int, int, int, int], SettlementCard] = {}
    for card in cards:
        existing = by_bbox.get(card.bbox)
        if existing is None or (
            card.edge_fill,
            card.score,
            card.cells,
            card.source == "external",
        ) > (
            existing.edge_fill,
            existing.score,
            existing.cells,
            existing.source == "external",
        ):
            by_bbox[card.bbox] = card
    # 最终unique中无重复的卡牌
    unique = list(by_bbox.values())

    # 网格布局不相交：任何格子重叠都说明至少一个候选错；比例>=0.5 时
    # 丢掉较小/较低分的一方，并把它记进 unresolved 供复核。
    # 排序用“真实占用格”而不是 bbox 面积：非矩形误合并的 bbox 可能很大，
    # 不能让它凭 bbox 面积优先保留、反过来吞掉真实卡。
    def rank(card: SettlementCard) -> tuple:
        occupied = card.occupied_cells if card.occupied_cells is not None else card.cells
        return (-occupied, -card.edge_fill, -card.score)

    # 按优先级排好
    unique.sort(key=rank)

    # 逐个卡牌检查重叠conflict,嵌套nest的情况
    # 高优先级会先进kept
    kept: list[SettlementCard] = []
    unresolved: list[dict] = []
    nested_dropped = 0
    overlap_dropped = 0
    for card in unique:
        # 分别记录冲突和嵌套包含关系
        conflict = None
        nested = None
        # 当前卡牌和前面已保存卡关系判断
        for other in kept:
            # 判断包含关系
            if not _contains(other.bbox, card.bbox):
                # 如果不包含，算一下重叠比例
                ratio = _overlap_ratio(card.bbox, other.bbox)
                if ratio > 0.0:
                    conflict = (other, ratio)
                    break
            elif card.quality == other.quality and not other.unresolved:
                # 同品质、被可信的更大候选完整包含：通常是图标/格内重复候选。此时小卡是多余的，丢掉。
                nested = other
                break
            else:
                # 跨品质包含、或包含者本身 unresolved：真实布局里不可能，
                # 不能静默吞掉，交给重叠/复核逻辑。
                conflict = (other, 1.0)
                break
        if nested is not None:
            # 有嵌套的情况，card被丢掉，记录一下nested_dropped
            nested_dropped += 1
            if nested.unresolved:
                unresolved.append(
                    {
                        "kind": "candidate",
                        "bbox": list(card.bbox),
                        "quality": card.quality,
                        "reason": "nested_in_unresolved",
                        "against": list(nested.bbox),
                    }
                )
            continue
        if conflict is None:
            kept.append(card)
            continue
        # 有冲突的情况，按比例决定
        other, ratio = conflict
        card.add_flag("overlap")
        other.add_flag("overlap")
        # 重叠比例大，认为card是错的（card优先级比kept中的更低），但要记录
        if ratio >= 0.5:
            overlap_dropped += 1
            unresolved.append(
                {
                    "kind": "candidate",
                    "bbox": list(card.bbox),
                    "quality": card.quality,
                    "reason": "overlap_dropped",
                    "overlap": round(ratio, 3),
                    "against": list(other.bbox),
                }
            )
            continue
        # 小比例重叠（通常是一格吸附误差）两边都保留，但记 unresolved。
        card.add_flag("unresolved")
        other.add_flag("unresolved")
        unresolved.append(
            {
                "kind": "card",
                "bbox": list(card.bbox),
                "quality": card.quality,
                "reason": "partial_overlap",
                "overlap": round(ratio, 3),
                "against": list(other.bbox),
            }
        )
        kept.append(card)
    return kept, unresolved, {
        "nested_dropped": nested_dropped,
        "overlap_dropped": overlap_dropped,
    }


def _mode_color(pixels: np.ndarray) -> tuple[np.ndarray, float]:
    """量化众数颜色与占比（避开图标细碎颜色，适合卡片平涂填充）。"""
    quantized = (pixels // 16).astype(np.int32)
    keys = quantized[:, 0] * 4096 + quantized[:, 1] * 64 + quantized[:, 2]
    values, counts = np.unique(keys, return_counts=True)
    dominant = values[int(np.argmax(counts))]
    selected = pixels[keys == dominant]
    return np.median(selected, axis=0), float(counts.max() / max(1, len(pixels)))


def _border_band_pixels(card_img: np.ndarray, pad0: int = 4, pad1: int = 12):
    height, width = card_img.shape[:2]
    if height <= 2 * pad1 or width <= 2 * pad1:
        return None
    return np.concatenate(
        [
            card_img[pad0:pad1, :].reshape(-1, 3),
            card_img[-pad1:-pad0, :].reshape(-1, 3),
            card_img[pad0:-pad0, pad0:pad1].reshape(-1, 3),
            card_img[pad0:-pad0, -pad1:-pad0].reshape(-1, 3),
        ]
    ).astype(np.int16)


def _estimate_icon_colors(card_img: np.ndarray, quality: str):
    """从卡片像素里估计实际填充/描边色；样本不足时回退全局原型。

    填充色优先取整张卡的量化众数：小卡片（如 2×1）外圈 band 会被图标
    占满或混入描边，估出偏亮的填充色，导致中央较暗的卡底被当成前景
    留在 alpha 里。整张卡的背景仍占多数，众数更接近真实卡底。描边仍按
    全局描边色的近邻像素取中位数。
    """
    fill_ref = np.array(CARD_FILL_BGR[quality], dtype=np.int16)
    border_ref = np.array(CARD_BORDER_BGR[quality], dtype=np.int16)
    pixels = card_img.reshape(-1, 3).astype(np.int16)

    fill = fill_ref
    candidates = []
    if pixels.size >= 30:
        candidates.append((pixels, 0.12))
    band = _border_band_pixels(card_img)
    if band is not None and len(band) >= 30:
        candidates.append((band, 0.15))
    for source, min_fraction in candidates:
        mode, fraction = _mode_color(source)
        # 众数离全局原型太远/占比太低时不可信，继续回退。
        if fraction >= min_fraction and int(_color_distance(mode[None, :], fill_ref).max()) <= 80:
            fill = mode.astype(np.int16)
            break

    border_pixels = pixels[_color_distance(pixels, border_ref) <= ICON_COLOR_SAMPLE_TOL]
    border = (
        np.median(border_pixels, axis=0).astype(np.int16)
        if len(border_pixels) >= 20
        else border_ref
    )
    return fill, border


def _background_mask(card_img: np.ndarray, quality: str) -> np.ndarray:
    """按卡片填充/描边色生成背景 mask（255 背景在布尔 mask 中为 True）。

    彩色卡底色是「中心填充 → 外沿描边」的渐变，按到填充—描边线段的距离
    判断背景，避免只认两个端点导致渐变中段漏成前景。白卡底色是低饱和
    灰色（填充≈93、斜面≈130、描边≈174），亮白图标/彩色图标与深色描边
    会被留在前景；不能再用“低饱和即背景”，否则白云/纸牌等白图标会被
    整个吃掉。
    """
    if quality == WHITE:
        hsv = cv2.cvtColor(card_img, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        return (sat < 38) & (val >= 75) & (val <= 195)
    fill, border = _estimate_icon_colors(card_img, quality)
    pixels = card_img.astype(np.float32)
    f = fill.astype(np.float32)
    b = border.astype(np.float32)
    vec = b - f
    denom = float(np.dot(vec, vec))
    if denom <= 1e-6:
        projected = np.broadcast_to(f, pixels.shape)
    else:
        t = ((pixels - f) * vec).sum(axis=2, keepdims=True) / denom
        t = np.clip(t, 0.0, 1.0)
        projected = f + t * vec
    distance = np.abs(pixels - projected).max(axis=2)
    return distance <= ICON_FILL_TOL


def _extract_icon(card_img: np.ndarray, quality: str) -> IconCrop:
    """按卡片填充/描边色抠图标；白卡白图标/低对比时退回整卡 crop。"""
    height, width = card_img.shape[:2]
    if card_img.size == 0:
        return IconCrop(mode="none", flags=["empty"])

    background = _background_mask(card_img, quality)
    foreground = (~background).astype(np.uint8) * 255
    inset = ICON_INSET
    if height > 2 * inset and width > 2 * inset:
        foreground[:inset, :] = 0
        foreground[-inset:, :] = 0
        foreground[:, :inset] = 0
        foreground[:, -inset:] = 0
    foreground = cv2.morphologyEx(
        foreground, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)
    )
    foreground = cv2.morphologyEx(
        foreground, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        foreground, connectivity=8
    )
    min_area = max(
        ICON_MIN_PIXELS, int(ICON_MIN_AREA_RATIO * height * width)
    )
    keep = np.zeros_like(foreground)
    blobs = 0
    for label in range(1, count):
        area = stats[label, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        x, y, w, h = (
            stats[label, cv2.CC_STAT_LEFT],
            stats[label, cv2.CC_STAT_TOP],
            stats[label, cv2.CC_STAT_WIDTH],
            stats[label, cv2.CC_STAT_HEIGHT],
        )
        touches_edge = (
            x <= 2 or y <= 2 or x + w >= width - 2 or y + h >= height - 2
        )
        thin = area / max(1, w * h) < 0.25
        background_share = float(background[labels == label].mean())
        # 卡沿描边在闭运算后可能连成细环；它与卡边相连、面积薄、含大量
        # 背景色，不是图标。真正的贴边大图标（鱼尾/翅膀）填充率更高。
        if touches_edge and thin and background_share >= 0.25:
            continue
        keep[labels == label] = 255
        blobs += 1
    foreground = keep
    foreground = cv2.morphologyEx(
        foreground, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    points = cv2.findNonZero(foreground)
    if points is None or blobs == 0:
        flags = list(ICON_CARD_FALLBACK_FLAGS)
        if quality == WHITE:
            flags.append("white_icon")
        return IconCrop(
            bbox=(0, 0, width, height),
            area=int(foreground.sum() // 255),
            blobs=blobs,
            mode="card",
            flags=flags,
            image=card_img.copy(),
            alpha=np.full((height, width), 255, dtype=np.uint8),
        )

    x, y, w, h = cv2.boundingRect(points)
    alpha = foreground[y : y + h, x : x + w].copy()
    image = card_img[y : y + h, x : x + w].copy()
    flags: list[str] = []
    if blobs > 1:
        flags.append("multi_icon_blobs")
    if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
        flags.append("icon_touch_edge")
    return IconCrop(
        bbox=(x, y, w, h),
        area=int(alpha.sum() // 255),
        blobs=blobs,
        mode="cutout",
        flags=flags,
        image=image,
        alpha=alpha,
    )


def _attach_icons(canvas: np.ndarray, cards: list[SettlementCard], cell: float) -> None:
    for card in cards:
        card_img = _crop_card(canvas, card, cell)
        card.icon = _extract_icon(card_img, card.quality)
        if card.icon is not None and "low_contrast" in card.icon.flags:
            card.add_flag("low_contrast")


# ---------------------------------------------------------------------------
# 总入口
# ---------------------------------------------------------------------------


def detect_settlement_cards(
    canvas: np.ndarray, attach_icons: bool = True
) -> SettlementDetection:
    """结算合并画布 -> 整卡列表 + 图标裁剪 + unresolved。"""
    if canvas.ndim != 3 or canvas.shape[1] < COLS:
        raise ValueError("canvas 需要是 BGR 结算画布（宽至少 10 格）")
    cell = _cell_size(canvas)
    # ----1.品质mask ----
    # 生成每种品质颜色的mask，例如蓝mask下，会给出蓝相近颜色的像素位置，一个二值二维矩阵，一共六个颜色，六个mask，供后续轮廓筛选使用
    masks = quality_masks(canvas)
    # 获取该画布的亮度矩阵
    val = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV)[:, :, 2]

    # ----2.候选卡 ----
    # 外部轮廓+描边洞，筛选出各自方法的候选卡片
    # 接收1的mask，得到external，holes两部分候选卡牌
    external, rejected_external, icon_fragments = _external_candidates(canvas, masks, cell)
    holes, rejected_holes = _hole_candidates(canvas, cell)

    # ----3.拆分 ----
    # 每个候选内逐格判占用，逐对邻格判接缝，并查集合成矩形卡
    cards: list[SettlementCard] = []
    unresolved: list[dict] = []
    for candidate in external + holes:
        pieces, issues = _decompose_candidate(
            canvas, candidate, masks[candidate.quality], val, cell
        )
        cards.extend(pieces)
        unresolved.extend(issues)

    # ----4.去重与消解
    # 这时的cards中包含holes，external两条路径的卡牌，有重复需要去掉，并且需要解决冲突的情况
    cards, unresolved, drop_stats = _dedupe_and_resolve(cards)
    # 按行、列顺序排好
    cards.sort(key=lambda card: (card.bbox[0], card.bbox[1]))
    for index, card in enumerate(cards, start=1):
        # 每张卡编号“c01、c02...”
        card.card_id = f"c{index:02d}"

    # 清理拆分阶段产生的 unresolved：只保留仍在最终卡列表里的卡级条目，
    # 并按 (bbox, reason) 去重；重叠/嵌套丢掉的候选条目保留。
    by_bbox = {card.bbox: card.card_id for card in cards}
    cleaned: list[dict] = []
    seen: set[tuple] = set()
    for entry in unresolved:
        if entry.get("kind") == "card":
            bbox = tuple(entry.get("bbox") or ())
            if bbox not in by_bbox:
                continue
            entry["card_id"] = by_bbox[bbox]
            key = (bbox, entry.get("reason"))
            if key in seen:
                continue
            seen.add(key)
        cleaned.append(entry)
    unresolved = cleaned

    # ----5.图标抠图
    if attach_icons:
        _attach_icons(canvas, cards, cell)

    all_unresolved = unresolved + [
        {
            "kind": "card",
            "card_id": card.card_id,
            "bbox": list(card.bbox),
            "quality": card.quality,
            "reason": "flag",
            "flags": list(card.flags),
        }
        for card in cards
        if card.unresolved
        and not any(
            entry.get("kind") == "card" and entry.get("bbox") == list(card.bbox)
            for entry in unresolved
        )
    ]

    # ----6.unresolved清理与统计
    quality_counts: dict[str, int] = {}
    flag_counts: dict[str, int] = {}
    source_counts: dict[str, int] = {}
    icon_modes: dict[str, int] = {}
    icon_flags: dict[str, int] = {}
    cells = 0
    for card in cards:
        cells += card.cells
        quality_counts[card.quality] = quality_counts.get(card.quality, 0) + 1
        source_counts[card.source] = source_counts.get(card.source, 0) + 1
        for flag in card.flags:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1
        if card.icon is not None:
            icon_modes[card.icon.mode] = icon_modes.get(card.icon.mode, 0) + 1
            for flag in card.icon.flags:
                icon_flags[flag] = icon_flags.get(flag, 0) + 1

    stats = {
        "card_count": len(cards),
        "cells": cells,
        "quality_counts": quality_counts,
        "source_counts": source_counts,
        "flag_counts": flag_counts,
        "icon_modes": icon_modes,
        "icon_flags": icon_flags,
        "unresolved": len(all_unresolved),
        "unresolved_cards": sum(1 for card in cards if card.unresolved),
        "edge_fill_rejected": len(rejected_external) + len(rejected_holes),
        "icon_fragment_rejected": icon_fragments,
        "nested_dropped": drop_stats["nested_dropped"],
        "overlap_dropped": drop_stats["overlap_dropped"],
    }
    rejected = rejected_external + rejected_holes
    return SettlementDetection(
        cards=cards,
        unresolved=all_unresolved,
        stats={**stats, "rejected_candidates": rejected[:40]},
    )


def perceive_settlement(
    pages: Sequence[Optional[np.ndarray]],
    view=SETTLEMENT_VIEW,
    track_roi=SETTLEMENT_SCROLLBAR_TRACK,
    thumb_h: int = SETTLEMENT_THUMB_TOP[3],
) -> SettlementPerception:
    """结算三页帧 -> 实际页偏移 -> 合并画布 -> 卡片分割。"""
    normalized = list(pages or [])
    while len(normalized) < 3:
        normalized.append(None)
    offsets = detect_page_offsets(normalized, view, track_roi, thumb_h)
    canvas = build_canvas(normalized, view=view, page_offsets=offsets)
    detection = detect_settlement_cards(canvas)
    return SettlementPerception(
        pages=normalized,
        offsets=offsets,
        canvas=canvas,
        detection=detection,
    )


__all__ = [
    "SETTLEMENT_PERCEPTION_VERSION",
    "CARD_FILL_BGR",
    "CARD_BORDER_BGR",
    "SeamScore",
    "IconCrop",
    "SettlementCard",
    "SettlementDetection",
    "SettlementPerception",
    "quality_masks",
    "card_crop",
    "detect_settlement_cards",
    "perceive_settlement",
]
