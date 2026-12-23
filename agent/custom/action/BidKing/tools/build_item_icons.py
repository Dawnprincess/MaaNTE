#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从图鉴截图重建物品图标库（0b1c2）。

图标库 ``data/items_icons.npz`` 是 ``data/items.csv`` 的配套模板库：
每个物品对应一张 64×64 RGBA 图标（透明底、按紧凑 alpha 包围盒居中）。
本工具是**更新维护脚本**，不参与运行时；游戏更新新增物品时：

1. 在 ``data/items.csv`` 追加新物品行（名称/品质/尺寸/价格/类型；尺寸沿用
   图鉴的「行×列」写法）；
2. 用图鉴「大小」筛选截图（每张形状一张长图，文件名 `<行><列>.png`，例如
   ``13.png`` 对应 CSV 尺寸 ``1×3``），或对少量新增物品单独截一张图鉴卡片；
3. 运行本脚本重建 npz。

用法示例：

    .venv/Scripts/python.exe agent/custom/action/BidKing/tools/build_item_icons.py \\
        --shapes-dir BidKingRule/大小 \\
        --screens-manifest data/bidking/codex/new_items.json

``new_items.json`` 是可选的补充清单（新增物品不在「大小」长图里时使用）：

    [
      {"name": "家用电影机", "screenshot": "data/bidking/codex/图鉴截图3.png",
       "card": [423, 123, 245, 155]}
    ]

``card`` 是卡片在截图中的像素矩形 ``[x, y, w, h]``（含价格条）；工具会自动
去掉卡片底色、名字、星标、形状角标并抠出图标。形状/品质/价格等元数据仍以
``items.csv`` 为准。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

BIDKING_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ITEMS_CSV = BIDKING_DIR / "data" / "items.csv"
DEFAULT_OUTPUT = BIDKING_DIR / "data" / "items_icons.npz"
ICON_SIZE = 64
ICON_LIBRARY_VERSION = "0b1c2.1"

_LONG_CARD_W = 488
_LONG_CARD_H = 316
_LONG_WHITE_THRESHOLD = 6
_LONG_COLOR_THRESHOLD = 40


def _unpack(value):
    """返回 (shape=(列数, 行数), item_dict)。"""
    hgt, wid = (int(part) for part in value["尺寸"].split("×"))
    return (wid, hgt), value


def load_items_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    return rows


def _imdecode(path: Path, flags=cv2.IMREAD_COLOR) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw, flags)
    if image is None:
        raise FileNotFoundError(f"无法读取图片: {path}")
    return image


def _imencode_write(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"无法编码图片: {path}")
    encoded.tofile(str(path))


# ---------------------------------------------------------------------------
# 长截图（「大小」文件夹，单卡 488×316）
# ---------------------------------------------------------------------------


def _long_card_boxes(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, sat, val = (hsv[:, :, i] for i in range(3))
    mask = ((((sat >= 55) & (val >= 35)) | ((sat < 40) & (val >= 32)))).astype(
        np.uint8
    ) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [
        cv2.boundingRect(contour)
        for contour in contours
        if cv2.boundingRect(contour)[2] > 300 and cv2.boundingRect(contour)[3] > 250
    ]
    boxes.sort(key=lambda box: (box[1], box[0]))
    groups: list[list[tuple[int, int, int, int]]] = []
    for box in boxes:
        if groups and abs(box[1] - groups[-1][0][1]) <= 20:
            groups[-1].append(box)
        else:
            groups.append([box])
    ordered: list[tuple[int, int, int, int]] = []
    for group in groups:
        ordered.extend(sorted(group, key=lambda box: box[0]))
    return ordered


def _normalize_long_card(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, width, height = box
    if height < 300 and y <= 5:  # 第一行被拼图裁掉顶部：补顶对齐
        pad = _LONG_CARD_H - height
        out = np.zeros((_LONG_CARD_H, _LONG_CARD_W, 3), np.uint8)
        crop = image[y : y + height, x : x + min(width, _LONG_CARD_W)]
        out[pad : pad + height, : crop.shape[1]] = crop
        out[:pad] = out[pad]
        return out
    crop = image[y : y + height, x : x + width]
    if crop.shape[:2] != (_LONG_CARD_H, _LONG_CARD_W):
        crop = cv2.resize(crop, (_LONG_CARD_W, _LONG_CARD_H), interpolation=cv2.INTER_AREA)
    return crop


def _long_bg_threshold(card: np.ndarray) -> int:
    y = 100 if card.shape[0] > 120 else card.shape[0] // 2
    band = np.concatenate(
        [card[y, 12:34], card[y, card.shape[1] - 30 : card.shape[1] - 10]], axis=0
    )
    hsv = cv2.cvtColor(np.uint8([[np.median(band, axis=0)]]), cv2.COLOR_BGR2HSV)[0, 0]
    return _LONG_WHITE_THRESHOLD if int(hsv[1]) < 45 else _LONG_COLOR_THRESHOLD


def extract_long_card_icon(card: np.ndarray) -> np.ndarray | None:
    """从 488×316 图鉴卡片抠出图标（透明底）。

    白卡是灰渐变，底色与灰色图标很接近，用更低阈值；过滤标题/星标/形状角标
    区域与顶部文字碎片，并用外轮廓填洞。
    """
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


# ---------------------------------------------------------------------------
# 单屏图鉴截图（1280×720，卡片约 245×155）
# ---------------------------------------------------------------------------


def extract_screen_card_icon(card: np.ndarray) -> np.ndarray | None:
    """从单屏图鉴卡片（含价格条）抠出图标；去掉卡片红色底与角标。"""
    height, width = card.shape[:2]
    bg = np.zeros((height, 3), np.float32)
    for y in range(height):
        yc = min(max(y, 25), height - 40)
        band = np.concatenate(
            [card[yc, 5:16], card[yc, width - 16 : width - 5]], axis=0
        )
        bg[y] = np.median(band, axis=0)
    diff = np.abs(card.astype(np.int16) - bg[:, None, :].astype(np.int16)).max(axis=2)
    fg = (diff > 35).astype(np.uint8) * 255
    zone = np.zeros_like(fg)
    zone[30 : height - 34, 10 : width - 8] = 255
    fg = cv2.bitwise_and(fg, zone)
    fg[:42, :] = 0  # 名称
    fg[:42, int(width * 0.78) :] = 0  # 星标
    fg[int(height * 0.48) :, int(width - 62) :] = 0  # 形状角标
    fg[height - 36 :, :] = 0  # 价格条
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    keep = np.zeros_like(fg)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= 60:
            keep[labels == i] = 255
    contours, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(keep)
    for contour in contours:
        if cv2.contourArea(contour) >= 40:
            cv2.drawContours(filled, [contour], -1, 255, -1)
    filled = cv2.bitwise_or(filled, keep)
    # 去掉图标边缘混入的红底描边像素
    filled = cv2.erode(filled, np.ones((2, 2), np.uint8))
    points = cv2.findNonZero(filled)
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    return np.dstack([card[y : y + h, x : x + w], filled[y : y + h, x : x + w]])


# ---------------------------------------------------------------------------
# 归一化打包
# ---------------------------------------------------------------------------


def _tight(rgba: np.ndarray, threshold: int = 20) -> np.ndarray | None:
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha > threshold)
    if len(xs) == 0:
        return None
    return rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()


def _resize_premult(rgba: np.ndarray, width: int, height: int):
    f = rgba.astype(np.float32)
    alpha = f[:, :, 3] / 255.0
    premult = f[:, :, :3] * alpha[:, :, None]
    pmr = cv2.resize(premult, (width, height), interpolation=cv2.INTER_AREA)
    ar = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_AREA)
    rgb = np.where(ar[:, :, None] > 1e-3, pmr / np.maximum(ar[:, :, None], 1e-3), 0.0)
    return (
        np.clip(rgb, 0, 255).astype(np.uint8),
        np.clip(ar * 255, 0, 255).astype(np.uint8),
    )


def pack_icon(rgba: np.ndarray, size: int = ICON_SIZE) -> np.ndarray | None:
    tight = _tight(rgba)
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


def build_library(
    items: list[dict],
    shapes_dir: Path | None,
    screen_entries: list[dict],
) -> tuple[dict[tuple[tuple[int, int], str, str], np.ndarray], list[str]]:
    icons: dict[tuple[tuple[int, int], str, str], np.ndarray] = {}
    missing: list[str] = []

    if shapes_dir is not None and shapes_dir.is_dir():
        by_size_code: dict[str, list[tuple[tuple[int, int], dict]]] = {}
        for row in items:
            shape, _ = _unpack(row)
            by_size_code.setdefault(row["尺寸"], []).append((shape, row))
        for size_text, entries in by_size_code.items():
            file_path = shapes_dir / f"{size_text.replace('×', '')}.png"
            if not file_path.is_file():
                continue
            image = _imdecode(file_path)
            boxes = _long_card_boxes(image)
            if not boxes:
                continue
            for box, (shape, row) in zip(boxes, entries):
                card = _normalize_long_card(image, box)
                icon = pack_icon(extract_long_card_icon(card))
                if icon is not None:
                    icons[(shape, row["品质"], row["物品名称"])] = icon
            if len(boxes) < len(entries):
                extra = [row["物品名称"] for _, row in entries[len(boxes) :]]
                missing.extend(extra)

    by_name = {row["物品名称"]: row for row in items}
    for entry in screen_entries:
        name = str(entry["name"])
        row = by_name.get(name)
        if row is None:
            raise ValueError(f"manifest 中的物品不在 items.csv: {name}")
        screenshot = _imdecode(Path(entry["screenshot"]), cv2.IMREAD_COLOR)
        x, y, w, h = (int(v) for v in entry["card"])
        card = screenshot[y : y + h, x : x + w]
        icon = pack_icon(extract_screen_card_icon(card))
        if icon is None:
            raise ValueError(f"无法从截图抠出图标: {name}")
        shape, _ = _unpack(row)
        key = (shape, row["品质"], name)
        icons[key] = icon
        if name in missing:
            missing.remove(name)
    missing = [name for name in missing if name not in {e["name"] for e in screen_entries}]
    return icons, missing


def write_library(
    output: Path, items: list[dict], icons: dict[tuple[tuple[int, int], str, str], np.ndarray]
) -> None:
    names: list[str] = []
    shapes: list[tuple[int, int]] = []
    qualities: list[str] = []
    arrays: list[np.ndarray] = []
    absent: list[str] = []
    for row in items:
        shape, _ = _unpack(row)
        key = (shape, row["品质"], row["物品名称"])
        icon = icons.get(key)
        if icon is None:
            absent.append(row["物品名称"])
            continue
        names.append(row["物品名称"])
        shapes.append(shape)
        qualities.append(row["品质"])
        arrays.append(icon)
    if absent:
        raise ValueError("以下物品缺少图标: " + "、".join(absent))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        version=np.array(ICON_LIBRARY_VERSION),
        names=np.array(names),
        shapes=np.array(shapes, np.int16),
        qualities=np.array(qualities, dtype="U4"),
        icons=np.stack(arrays),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="重建 BidKing 物品图标库（图鉴截图 -> npz）")
    parser.add_argument("--items-csv", type=Path, default=DEFAULT_ITEMS_CSV)
    parser.add_argument(
        "--shapes-dir",
        type=Path,
        default=None,
        help="图鉴「大小」长截图目录（文件名 <行><列>.png，如 13.png）",
    )
    parser.add_argument(
        "--screens-manifest",
        type=Path,
        default=None,
        help="补充清单 JSON：[{name, screenshot, card:[x,y,w,h]}]",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    items = load_items_csv(args.items_csv)
    entries: list[dict] = []
    if args.screens_manifest is not None:
        entries = json.loads(args.screens_manifest.read_text(encoding="utf-8"))
    icons, missing = build_library(items, args.shapes_dir, entries)
    if missing:
        print(
            "缺少图标的物品（长截图未覆盖，且未在 manifest 中提供）：\n  "
            + "\n  ".join(missing),
            file=sys.stderr,
        )
    try:
        write_library(args.output, items, icons)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    size_mb = args.output.stat().st_size / 1e6
    print(f"图标库已写入 {args.output}: {len(items)} 件物品, {size_mb:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
