# -*- coding: utf-8 -*-
"""仓库预览渲染（0b1b1/0b1b2）：网格、页边界、块状态与接缝。（调试使用）"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

try:  # 实机：custom.action.BidKing.sources.live.perceive.warehouse
    from .....core.contracts import WarehouseState
    from .....core.geometry import (
        COLS,
        PAGE_OFFSETS,
        ROWS,
        VISIBLE_ROWS,
        WAREHOUSE_VIEW,
        merge_row_ranges,
    )
except ImportError:  # 离线：BidKing/ 在 sys.path 上，顶层包导入
    from core.contracts import WarehouseState
    from core.geometry import (
        COLS,
        PAGE_OFFSETS,
        ROWS,
        VISIBLE_ROWS,
        WAREHOUSE_VIEW,
        merge_row_ranges,
    )

from .blocks import PAGE_BOUNDARY_ROWS, BlockDetection
from .settlement import SettlementDetection


def render_preview(
    canvas: np.ndarray,
    view=WAREHOUSE_VIEW,
    page_offsets: Sequence[float] | None = None,
) -> np.ndarray:
    """在合并画布上画格子网格与 page 边界。

    `page_offsets` 为每页实际滚动行（可为小数）；缺省用名义 0/10/15。
    `used p*` 线是合并选择范围（策略线），保持名义值。
    """
    out = canvas.copy()
    height, width = out.shape[:2]
    cell_w = view[2] / COLS
    cell_h = view[3] / VISIBLE_ROWS

    '''
    grid_color = (40, 70, 40)
    for col in range(COLS + 1):
        x = min(width - 1, round(col * cell_w))
        cv2.line(out, (x, 0), (x, height - 1), grid_color, 1)
    for row in range(ROWS + 1):
        y = min(height - 1, round(row * cell_h))
        cv2.line(out, (0, y), (width - 1, y), grid_color, 1)

    offsets = list(page_offsets) if page_offsets is not None else list(PAGE_OFFSETS)
    while len(offsets) < len(PAGE_OFFSETS):
        offsets.append(float(PAGE_OFFSETS[len(offsets)]))
    '''

    # 页实际起始行：细线 + 标签
    '''
    for page, start in enumerate(offsets):
        y = min(height - 1, round(start * cell_h))
        cv2.line(out, (0, y), (width - 1, y), (200, 200, 0), 1)
        cv2.putText(
            out,
            f"page {page} start {start:.2f}",
            (4, min(height - 4, y + 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (200, 200, 0),
            1,
            cv2.LINE_AA,
        )
    '''
    # 合并实际使用的行段：粗线 + 标签
    '''
    for page, start, end in merge_row_ranges():
        y = min(height - 1, round(start * cell_h))
        cv2.line(out, (0, y), (width - 1, y), (0, 220, 0), 2)
        cv2.putText(
            out,
            f"used p{page} {start}-{end - 1}",
            (4, min(height - 4, y + 28)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
        '''

    return out


_STATE_COLORS = {
    "silhouette": (225, 225, 225),
    "quality_silhouette": (0, 200, 255),
    "item": (0, 255, 0),
    "quality_hint": (0, 160, 255),
    "unknown": (0, 0, 180),
}

_STATE_ABBR = {
    "silhouette": "sil",
    "quality_silhouette": "qs",
    "item": "item",
    "quality_hint": "hint",
    "unknown": "unk",
}

# OpenCV 的 Hershey 字体不支持中文；调试图用 ASCII 品质缩写。
_QUALITY_ABBR = {"白": "W", "绿": "G", "蓝": "B", "紫": "P", "金": "Y", "红": "R"}


def _label_text(block) -> str:
    quality = _QUALITY_ABBR.get(block.quality, block.quality or "-")
    text = f"{block.block_id}:{_STATE_ABBR.get(block.state, block.state)} {quality}"
    if block.flags:
        text += " " + ",".join(block.flags)
    return text


def render_blocks_preview(
    canvas: np.ndarray,
    detection: BlockDetection,
    debug_edges: bool = False,
    page_offsets: Sequence[float] | None = None,
) -> np.ndarray:
    """在画布上画块 bbox、状态、歧义标记和可选的接缝线。

    这是 0b1b2 的 QA 图，不参与状态输出。
    """
    out = canvas.copy()
    height, width = out.shape[:2]
    cell_w = width / COLS
    cell_h = height / ROWS

    # 淡格子底图，便于对照坐标
    for col in range(COLS + 1):
        x = min(width - 1, round(col * cell_w))
        cv2.line(out, (x, 0), (x, height - 1), (32, 48, 32), 1)
    for row in range(ROWS + 1):
        y = min(height - 1, round(row * cell_h))
        cv2.line(out, (0, y), (width - 1, y), (32, 48, 32), 1)

    if debug_edges:
        for edge in detection.edges:
            if not edge.boundary:
                continue
            if edge.orientation == "v":
                x = round((edge.col + 1) * cell_w)
                y0 = round(edge.row * cell_h) + 5
                y1 = round((edge.row + 1) * cell_h) - 5
                cv2.line(out, (x, y0), (x, y1), (0, 0, 255), 1)
            else:
                y = round((edge.row + 1) * cell_h)
                x0 = round(edge.col * cell_w) + 5
                x1 = round((edge.col + 1) * cell_w) - 5
                cv2.line(out, (x0, y), (x1, y), (0, 0, 255), 1)

    for block in detection.blocks:
        r0, c0, r1, c1 = block.bbox
        x0 = round(c0 * cell_w)
        y0 = round(r0 * cell_h)
        x1 = round((c1 + 1) * cell_w) - 1
        y1 = round((r1 + 1) * cell_h) - 1
        color = _STATE_COLORS.get(block.state, (255, 255, 255))
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)

        label = _label_text(block)
        text_y = min(height - 4, max(11, y0 + 11))
        cv2.putText(
            out,
            label,
            (x0 + 2, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            label,
            (x0 + 2, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            color,
            1,
            cv2.LINE_AA,
        )

        if "ambiguous_1x1" in block.flags:
            cx = round((c0 + 0.5) * cell_w)
            cy = round((r0 + 0.5) * cell_h)
            cv2.circle(out, (cx, cy), 7, (255, 0, 255), 2)
            cv2.putText(
                out,
                "?",
                (cx - 4, cy + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 0, 255),
                1,
                cv2.LINE_AA,
            )

    if debug_edges:
        for row in PAGE_BOUNDARY_ROWS:
            y = min(height - 1, round(row * cell_h))
            cv2.line(out, (0, y), (width - 1, y), (200, 200, 0), 1)

    return out


_TENTATIVE_COLOR = (120, 200, 255)
_HINT_COLOR = (255, 0, 255)
_UNRESOLVED_COLOR = (255, 0, 180)


def render_state_preview(
    canvas: np.ndarray,
    state: WarehouseState,
    page_offsets: Sequence[float] | None = None,
) -> np.ndarray:
    """把跨轮融合后的 WarehouseState 画到合并画布上（0b1b3 QA 用）。

    confirmed item 用实线 2px；tentative 用 1px 虚线感（细线 + ? 标记）；
    pending hint 画圆圈；unresolved 区域画洋红细框。
    """
    out = canvas.copy()
    height, width = out.shape[:2]
    cell_w = width / COLS
    cell_h = height / ROWS

    for col in range(COLS + 1):
        x = min(width - 1, round(col * cell_w))
        cv2.line(out, (x, 0), (x, height - 1), (32, 48, 32), 1)
    for row in range(ROWS + 1):
        y = min(height - 1, round(row * cell_h))
        cv2.line(out, (0, y), (width - 1, y), (32, 48, 32), 1)

    # 页合并缝（青色）只作定位参考，不是格子边界。
    for row in PAGE_BOUNDARY_ROWS:
        y = min(height - 1, round(row * cell_h))
        cv2.line(out, (0, y), (width - 1, y), (200, 200, 0), 1)

    for item in state.items:
        r0, c0, r1, c1 = item.bbox
        x0 = round(c0 * cell_w)
        y0 = round(r0 * cell_h)
        x1 = round((c1 + 1) * cell_w) - 1
        y1 = round((r1 + 1) * cell_h) - 1
        color = _STATE_COLORS.get(item.state, (255, 255, 255))
        if not item.confirmed:
            color = _TENTATIVE_COLOR
        thickness = 2 if item.confirmed else 1
        cv2.rectangle(out, (x0, y0), (x1, y1), color, thickness)

        quality = _QUALITY_ABBR.get(item.quality, item.quality or "-")
        mark = "" if item.confirmed else "?"
        label = (
            f"{item.item_id}{mark}:{_STATE_ABBR.get(item.state, item.state)} "
            f"{quality}"
        )
        if item.flags:
            label += " " + ",".join(item.flags)
        text_y = min(height - 4, max(11, y0 + 11))
        cv2.putText(
            out,
            label,
            (x0 + 2, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            label,
            (x0 + 2, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            color,
            1,
            cv2.LINE_AA,
        )

    for hint in state.quality_hints:
        col, row = hint.pos
        cx = round((col + 0.5) * cell_w)
        cy = round((row + 0.5) * cell_h)
        cv2.circle(out, (cx, cy), 7, _HINT_COLOR, 2)
        label = f"h{_QUALITY_ABBR.get(hint.quality, hint.quality)}"
        cv2.putText(
            out,
            label,
            (cx - 8, cy - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            label,
            (cx - 8, cy - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            _HINT_COLOR,
            1,
            cv2.LINE_AA,
        )

    for entry in state.unresolved:
        bbox = entry.get("bbox")
        if not bbox:
            continue
        r0, c0, r1, c1 = [int(value) for value in bbox]
        x0 = round(c0 * cell_w)
        y0 = round(r0 * cell_h)
        x1 = round((c1 + 1) * cell_w) - 1
        y1 = round((r1 + 1) * cell_h) - 1
        cv2.rectangle(out, (x0, y0), (x1, y1), _UNRESOLVED_COLOR, 1)
        label = f"unres:{entry.get('reason', '-')}"
        cv2.putText(
            out,
            label,
            (x0 + 2, min(height - 4, max(11, y1 - 3))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.30,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            label,
            (x0 + 2, min(height - 4, max(11, y1 - 3))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.30,
            _UNRESOLVED_COLOR,
            1,
            cv2.LINE_AA,
        )

    return out


def render_settlement_preview(
    canvas: np.ndarray,
    detection: SettlementDetection,
    zoom: int = 2,
) -> np.ndarray:
    """在结算合并画布上画整卡 bbox、图标 bbox 和 unresolved 候选。

    与局内块预览不同：结算卡片本身带品质描边，这里只画 QA 框架；
    2× 放大是为了标签可读，不参与识别。
    """
    out = canvas.copy()
    height, width = out.shape[:2]
    cell_w = width / COLS
    cell_h = height / ROWS

    for col in range(COLS + 1):
        x = min(width - 1, round(col * cell_w))
        cv2.line(out, (x, 0), (x, height - 1), (32, 48, 32), 1)
    for row in range(ROWS + 1):
        y = min(height - 1, round(row * cell_h))
        cv2.line(out, (0, y), (width - 1, y), (32, 48, 32), 1)
    for row in PAGE_BOUNDARY_ROWS:
        y = min(height - 1, round(row * cell_h))
        cv2.line(out, (0, y), (width - 1, y), (200, 200, 0), 1)

    def draw_label(text: str, x: int, y: int, color) -> None:
        cv2.putText(
            out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 2, cv2.LINE_AA
        )
        cv2.putText(
            out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv2.LINE_AA
        )

    for card in detection.cards:
        r0, c0, r1, c1 = card.bbox
        x0 = round(c0 * cell_w)
        y0 = round(r0 * cell_h)
        x1 = round((c1 + 1) * cell_w) - 1
        y1 = round((r1 + 1) * cell_h) - 1
        if card.unresolved:
            color = (255, 0, 255)
        elif "edge_clipped" in card.flags:
            color = (0, 200, 255)
        else:
            color = (0, 255, 0)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)

        icon = card.icon
        if icon is not None and icon.mode == "cutout" and icon.bbox:
            ix, iy, iw, ih = icon.bbox
            cv2.rectangle(
                out,
                (x0 + ix, y0 + iy),
                (x0 + ix + iw - 1, y0 + iy + ih - 1),
                (255, 180, 0),
                1,
            )
        quality = _QUALITY_ABBR.get(card.quality, card.quality or "-")
        flags = ",".join(card.flags)
        label = f"{card.card_id} {quality} {card.shape[0]}x{card.shape[1]} {card.score:.2f}"
        if flags:
            label += f" {flags}"
        draw_label(label, x0 + 2, min(height - 4, max(11, y0 + 11)), color)

    for entry in detection.unresolved:
        if entry.get("kind") != "candidate":
            continue
        bbox = entry.get("bbox")
        if not bbox:
            continue
        r0, c0, r1, c1 = [int(value) for value in bbox]
        x0 = round(c0 * cell_w)
        y0 = round(r0 * cell_h)
        x1 = round((c1 + 1) * cell_w) - 1
        y1 = round((r1 + 1) * cell_h) - 1
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 0, 180), 1)
        label = f"drop:{entry.get('reason', '-')}"
        draw_label(label, x0 + 2, min(height - 4, max(11, y1 - 3)), (255, 0, 180))

    if zoom > 1:
        out = cv2.resize(
            out,
            (out.shape[1] * zoom, out.shape[0] * zoom),
            interpolation=cv2.INTER_NEAREST,
        )
    return out


def render_tile_sheet(
    title: str,
    tiles: Sequence[tuple[np.ndarray | None, str]],
    columns: int = 7,
    box: int = 140,
    background: tuple[int, int, int] = (45, 45, 45),
) -> np.ndarray:
    """把若干图块排成 contact sheet；BGRA 图块按 alpha 合成到中性背景。"""
    label_height = 20
    tile_height = box + label_height
    rows = max(1, (len(tiles) + columns - 1) // columns)
    sheet = np.full(
        (rows * tile_height + 28, max(1, columns) * box + 8, 3),
        (18, 18, 18),
        dtype=np.uint8,
    )
    cv2.putText(
        sheet,
        title,
        (6, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    for index, (image, label) in enumerate(tiles):
        row, col = divmod(index, columns)
        y = 28 + row * tile_height
        x = col * box + 4
        tile = np.full((box, box, 3), background, dtype=np.uint8)
        if image is not None and image.size:
            if image.ndim == 3 and image.shape[2] == 4:
                bgr = image[:, :, :3].astype(np.float32)
                alpha = image[:, :, 3].astype(np.float32) / 255.0
                height, width = bgr.shape[:2]
                scale = min(box / max(1, width), box / max(1, height))
                nw = max(1, round(width * scale))
                nh = max(1, round(height * scale))
                bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
                alpha = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_AREA)[
                    :, :, None
                ]
                ox, oy = (box - nw) // 2, (box - nh) // 2
                blended = bgr * alpha + tile[oy : oy + nh, ox : ox + nw] * (1 - alpha)
                tile[oy : oy + nh, ox : ox + nw] = blended.astype(np.uint8)
            else:
                height, width = image.shape[:2]
                scale = min(box / max(1, width), box / max(1, height))
                resized = cv2.resize(
                    image,
                    (max(1, round(width * scale)), max(1, round(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
                oy = (box - resized.shape[0]) // 2
                ox = (box - resized.shape[1]) // 2
                tile[oy : oy + resized.shape[0], ox : ox + resized.shape[1]] = resized
        sheet[y : y + box, x : x + box] = tile
        cv2.putText(
            sheet,
            label,
            (x + 2, y + box + 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )
    return sheet


def save_preview(path: Path | str, image: np.ndarray) -> bool:
    """保存预览 PNG；失败返回 False。"""
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return bool(cv2.imwrite(str(path), image))
    except Exception:
        return False


__all__ = [
    "render_preview",
    "render_blocks_preview",
    "render_state_preview",
    "render_settlement_preview",
    "render_tile_sheet",
    "save_preview",
]
