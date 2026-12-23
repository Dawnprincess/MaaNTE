# -*- coding: utf-8 -*-
"""结算卡片图标匹配（0b1c2）。

输入是 0b1c1 的结算卡（形状 + 品质 + 抠出的图标），按 ``(形状, 品质)``
从物品表取候选（最多 14 个），与图鉴图标库 ``data/items_icons.npz`` 比较，
输出物品名/价格/类型与置信度。低置信与并列候选显式 ``unresolved``，不猜。

匹配思路：

- 图鉴卡片图标与结算卡图标是同一套美术资源，但结算卡会按卡片长宽拉伸，
  非方形卡还会旋转图标，因此模板在**像素空间**旋转（每 15°）后与结算
  图标一样按 alpha 包围盒拉伸到统一画布；
- 几何相似度用 masked RGB 零均值相关（3×3 模糊抗锯齿/像素化），粗搜每
  个候选的最优角度，再细搜平移与缩放；
- 颜色相似度用前景 4×4×4 RGB 直方图交并，用于压掉“形状碰巧相似但配色
  完全不同”的候选（如白卡上的蓝水瓶 vs 金碗）；
- 综合分 = 0.55 * 几何相关 + 0.45 * 颜色相似度；按 top1 分数、top1/top2
  差距与唯一候选规则决定是否接受。

本模块只依赖 cv2/numpy 与 ``core.catalog``；不读 Maa/OCR/会话文件。
图标库由 ``tools/build_item_icons.py`` 从图鉴截图生成并随仓库提交。
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

try:  # 实机：custom.action.BidKing.sources.live.perceive.warehouse
    from .....core.catalog import Catalog, CatalogItem
    from .....core.library_paths import resolve_library_paths
except ImportError:  # 离线：BidKing/ 在 sys.path 上，顶层包导入
    from core.catalog import Catalog, CatalogItem
    from core.library_paths import resolve_library_paths

try:
    from .settlement import SettlementCard
except ImportError:  # pragma: no cover - 仅类型/测试直接导入时
    SettlementCard = object  # type: ignore

ITEM_MATCH_VERSION = "0b1c2.1"

_DATA_DIR = Path(__file__).resolve().parents[4] / "data"
ICON_LIBRARY_FILE = "items_icons.npz"

# 画布尺寸与搜索网格（基于 22 场/722 张结算卡的离线参数扫描）。
CANON_SIZE = 36
CANON_PIXELS = CANON_SIZE * CANON_SIZE
ROTATION_ANGLES = tuple(range(-180, 180, 15))
SHIFTS = tuple((dy, dx) for dy in (-2, 0, 2) for dx in (-2, 0, 2))
SCALES = (0.9, 1.0, 1.1)
TOP_ANGLES = 6
CORR_WEIGHT = 0.55
COLOR_WEIGHT = 0.45

# 判定阈值（22 场非印章卡 722 张实测校准）：高分且领先才接受；唯一候选放宽绝对分数要求。
MIN_SCORE = 0.52
MIN_MARGIN = 0.08
MIN_UNIQUE_SCORE = 0.45

# 颜色直方图：每通道 4 档，共 64 档。
HIST_BINS = 64
HIST_FOREGROUND_ALPHA = 76

# 模板处理
TEMPLATE_MAX_SIDE = 64
TIGHT_ALPHA = 20
CANON_ALPHA = 0.35
MIN_OVERLAP_PIXELS = 12
MAX_CANDIDATES_OUT = 3


@dataclass(frozen=True)
class _TemplateEntry:
    item: CatalogItem
    hist: np.ndarray  # (64,) float32
    mean_bgr: np.ndarray  # (3,) float32
    variants: tuple[tuple[np.ndarray, np.ndarray, int], ...]  # (rgb Px3, mask P, angle)


@dataclass
class _Group:
    shape: tuple[int, int]
    quality: str
    entries: tuple[_TemplateEntry, ...]
    b: np.ndarray  # (n_entries * n_variants, P, 3) float32
    mask: np.ndarray  # (n_entries * n_variants, P) bool
    square: bool
    incomplete: bool = False


@dataclass
class MatchCandidate:
    item_name: str
    price: int
    item_type: str
    score: float
    correlation: float
    color_score: float
    angle: int
    scale: float
    shift: tuple[int, int]

    def to_dict(self) -> dict:
        return {
            "item_name": self.item_name,
            "price": self.price,
            "type": self.item_type,
            "score": round(float(self.score), 3),
            "correlation": round(float(self.correlation), 3),
            "color_score": round(float(self.color_score), 3),
            "angle": int(self.angle),
            "scale": float(self.scale),
            "shift": list(self.shift),
        }


@dataclass
class ItemMatch:
    """一张结算卡的物品匹配结果。"""

    shape: tuple[int, int]
    quality: str
    matched: bool
    reason: str
    item_name: Optional[str] = None
    price: Optional[int] = None
    item_type: Optional[str] = None
    score: float = 0.0
    correlation: float = 0.0
    color_score: float = 0.0
    margin: float = 0.0
    candidates: list[MatchCandidate] = dc_field(default_factory=list)

    @property
    def unresolved(self) -> bool:
        return not self.matched

    def to_dict(self) -> dict:
        return {
            "version": ITEM_MATCH_VERSION,
            "status": "matched" if self.matched else "unresolved",
            "reason": self.reason,
            "item_name": self.item_name,
            "price": self.price,
            "type": self.item_type,
            "score": round(float(self.score), 3),
            "correlation": round(float(self.correlation), 3),
            "color_score": round(float(self.color_score), 3),
            "margin": round(float(self.margin), 3),
            "candidates": [cand.to_dict() for cand in self.candidates],
        }


# ---------------------------------------------------------------------------
# 图像基础
# ---------------------------------------------------------------------------


def _tight(rgba: np.ndarray, threshold: int = TIGHT_ALPHA) -> Optional[np.ndarray]:
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha > threshold)
    if len(xs) == 0:
        return None
    return rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()


def _resize_premult(
    rgba: np.ndarray, width: int, height: int, blur: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """预乘 alpha 缩放，避免透明区域黑色渗入图标颜色。"""
    f = rgba.astype(np.float32)
    alpha = f[:, :, 3] / 255.0
    premult = f[:, :, :3] * alpha[:, :, None]
    p = cv2.resize(premult, (width, height), interpolation=cv2.INTER_AREA)
    a = cv2.resize(alpha, (width, height), interpolation=cv2.INTER_AREA)
    if blur:
        p = cv2.GaussianBlur(p, (3, 3), 0)
        a = cv2.GaussianBlur(a, (3, 3), 0)
    rgb = np.where(a[:, :, None] > 1e-3, p / np.maximum(a[:, :, None], 1e-3), 0.0)
    return np.clip(rgb, 0, 255).astype(np.float32), a.astype(np.float32)


def _canonical(rgba: np.ndarray, size: int = CANON_SIZE) -> Optional[tuple[np.ndarray, np.ndarray]]:
    tight = _tight(rgba)
    if tight is None:
        return None
    return _resize_premult(tight, size, size, blur=True)


def _rotate_raw(rgba: np.ndarray, angle: int) -> np.ndarray:
    """像素空间绕中心旋转，再裁回 alpha 紧凑包围盒（保持预乘避免色边）。"""
    if angle == 0:
        return rgba
    h, w = rgba.shape[:2]
    f = rgba.astype(np.float32)
    alpha = f[:, :, 3] / 255.0
    premult = np.dstack([f[:, :, :3] * alpha[:, :, None], f[:, :, 3]])
    diag = int(np.ceil(np.hypot(h, w))) + 2
    canvas = np.zeros((diag, diag, 4), np.float32)
    y0 = (diag - h) // 2
    x0 = (diag - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = premult
    matrix = cv2.getRotationMatrix2D((diag / 2.0, diag / 2.0), float(angle), 1.0)
    out = cv2.warpAffine(
        canvas, matrix, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=0
    )
    a = np.clip(out[:, :, 3], 0.0, 255.0)
    rgb = np.where(a[:, :, None] > 1e-3, out[:, :, :3] * 255.0 / np.maximum(a[:, :, None], 1e-3), 0.0)
    rgba = np.dstack([np.clip(rgb, 0, 255), a]).astype(np.uint8)
    ys, xs = np.where(rgba[:, :, 3] > TIGHT_ALPHA)
    if len(xs) == 0:
        return rgba
    return rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].copy()


def _color_features(rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """前景 RGB 4×4×4 直方图 + 平均颜色（BGR 顺序，前后一致即可）。"""
    mask = rgba[:, :, 3] > HIST_FOREGROUND_ALPHA
    pixels = rgba[:, :, :3][mask]
    if len(pixels) < 12:
        return np.zeros(HIST_BINS, np.float32), np.zeros(3, np.float32)
    quant = np.clip(pixels.astype(np.int32) // 64, 0, 3)
    idx = quant[:, 0] * 16 + quant[:, 1] * 4 + quant[:, 2]
    hist = np.bincount(idx, minlength=HIST_BINS).astype(np.float32)
    hist /= float(hist.sum()) + 1e-6
    return hist, pixels.astype(np.float32).mean(axis=0)


def _hist_intersection(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.minimum(a, b).sum())


# ---------------------------------------------------------------------------
# 匹配计算
# ---------------------------------------------------------------------------


def _corr_multi(
    b_stack: np.ndarray,
    b_mask: np.ndarray,
    a_rgb: np.ndarray,
    a_mask: np.ndarray,
    shift: tuple[int, int],
) -> np.ndarray:
    """一组模板与单张结算图标在给定平移下的 masked RGB 相关。"""
    size = CANON_SIZE
    dy, dx = shift
    if dy == 0 and dx == 0:
        shifted_rgb = a_rgb
        shifted_mask = a_mask
    else:
        mask0 = a_mask.reshape(size, size)
        rgb0 = a_rgb.reshape(size, size, 3)
        mask = np.zeros_like(mask0)
        rgb = np.zeros_like(rgb0)
        sy0 = max(0, -dy)
        sy1 = size - max(0, dy)
        sx0 = max(0, -dx)
        sx1 = size - max(0, dx)
        ty0, tx0 = sy0 + dy, sx0 + dx
        mask[ty0 : ty0 + (sy1 - sy0), tx0 : tx0 + (sx1 - sx0)] = mask0[sy0:sy1, sx0:sx1]
        rgb[ty0 : ty0 + (sy1 - sy0), tx0 : tx0 + (sx1 - sx0)] = rgb0[sy0:sy1, sx0:sx1]
        shifted_rgb = rgb.reshape(CANON_PIXELS, 3)
        shifted_mask = mask.reshape(CANON_PIXELS)

    overlap = shifted_mask[None, :] & b_mask
    n = overlap.sum(axis=1).astype(np.float32)
    valid = n >= MIN_OVERLAP_PIXELS
    if not valid.any():
        return np.full(b_stack.shape[0], -1.0, np.float32)
    overlap_f = overlap.astype(np.float32)
    sum_a = overlap_f @ shifted_rgb
    sum_b = np.einsum("kp,kpc->kc", overlap_f, b_stack, optimize=True)
    sum_ab = np.einsum("kp,pc,kpc->k", overlap_f, shifted_rgb, b_stack, optimize=True)
    sum_a2 = np.einsum("kp,pc->k", overlap_f, shifted_rgb * shifted_rgb)
    sum_b2 = np.einsum("kp,kpc->k", overlap_f, b_stack * b_stack, optimize=True)
    safe_n = np.maximum(n, 1.0)
    cov = sum_ab - (sum_a * sum_b).sum(axis=1) / safe_n
    var_a = sum_a2 - (sum_a * sum_a).sum(axis=1) / safe_n
    var_b = sum_b2 - (sum_b * sum_b).sum(axis=1) / safe_n
    corr = cov / np.sqrt(np.maximum(var_a * var_b, 1e-8))
    return np.where(valid, corr, -1.0).astype(np.float32)


def _scale_batch(
    b_stack: np.ndarray, b_mask: np.ndarray, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    if scale == 1.0:
        return b_stack, b_mask
    size = CANON_SIZE
    out_rgb = np.zeros_like(b_stack)
    out_mask = np.zeros_like(b_mask)
    matrix = np.float32(
        [
            [scale, 0.0, (1.0 - scale) * size / 2.0],
            [0.0, scale, (1.0 - scale) * size / 2.0],
        ]
    )
    for i in range(b_stack.shape[0]):
        rgb = b_stack[i].reshape(size, size, 3)
        mask = b_mask[i].reshape(size, size).astype(np.float32)
        warped_mask = cv2.warpAffine(
            mask, matrix, (size, size), flags=cv2.INTER_LINEAR
        )
        warped_pm = cv2.warpAffine(
            rgb * mask[:, :, None], matrix, (size, size), flags=cv2.INTER_LINEAR
        )
        out_rgb[i] = (warped_pm / np.maximum(warped_mask[:, :, None], 1e-3)).reshape(
            CANON_PIXELS, 3
        )
        out_mask[i] = (warped_mask > CANON_ALPHA).reshape(CANON_PIXELS)
    return out_rgb, out_mask


def _load_icon_library(path: Optional[Path] = None) -> dict[tuple[tuple[int, int], str, str], np.ndarray]:
    path = Path(path) if path is not None else _DATA_DIR / ICON_LIBRARY_FILE
    if not path.is_file():
        raise FileNotFoundError(f"缺少图标库: {path}")
    with np.load(path, allow_pickle=False) as data:
        names = data["names"]
        shapes = data["shapes"]
        qualities = data["qualities"]
        icons = data["icons"]
        if not (
            len(names) == len(shapes) == len(qualities) == len(icons)
        ):
            raise ValueError("items_icons.npz 字段长度不一致")
        library: dict[tuple[tuple[int, int], str, str], np.ndarray] = {}
        for name, shape, quality, icon in zip(names, shapes, qualities, icons):
            key = ((int(shape[0]), int(shape[1])), str(quality), str(name))
            library[key] = np.asarray(icon, dtype=np.uint8)
    return library


class ItemMatcher:
    """按 (形状, 品质) 候选组匹配结算卡片图标。"""

    def __init__(
        self,
        catalog: Optional[Catalog] = None,
        icons: Optional[dict[tuple[tuple[int, int], str, str], np.ndarray]] = None,
        icon_path: Optional[Path] = None,
    ) -> None:
        if catalog is None and icons is None and icon_path is None:
            # 默认优先使用用户通过图鉴更新生成的 data/bidking 物品库；
            # 用户库不完整（只有其中一个文件）时回退到系统自带库。
            csv_path, resolved_icon_path, _source = resolve_library_paths()
            self.catalog = Catalog.load(csv_path)
            self.icons = _load_icon_library(resolved_icon_path)
        else:
            self.catalog = catalog if catalog is not None else Catalog.load()
            self.icons = (
                icons if icons is not None else _load_icon_library(icon_path)
            )
        self._groups: dict[tuple[tuple[int, int], str], Optional[_Group]] = {}
        self.missing_icons: list[str] = []
        for item in self.catalog.items:
            key = (item.shape, item.quality, item.name)
            if key not in self.icons:
                self.missing_icons.append(item.name)

    # ---- 候选组构建 ----

    def _build_group(self, shape: tuple[int, int], quality: str) -> Optional[_Group]:
        items = self.catalog.candidates(shape=shape, quality=quality)
        entries: list[_TemplateEntry] = []
        square = shape[0] == shape[1]
        angles = (0,) if square else ROTATION_ANGLES
        incomplete = False
        for item in items:
            icon = self.icons.get((shape, quality, item.name))
            if icon is None:
                # 候选集不完整时不能按“唯一候选”放行，也不能假装匹配可信。
                incomplete = True
                continue
            tight = _tight(icon)
            if tight is None:
                continue
            hist, mean = _color_features(tight)
            variants: list[tuple[np.ndarray, np.ndarray, int]] = []
            for angle in angles:
                rotated = _rotate_raw(tight, angle) if angle else tight
                canonical = _canonical(rotated)
                if canonical is None:
                    continue
                rgb, alpha = canonical
                variants.append(
                    (rgb.reshape(CANON_PIXELS, 3), (alpha > CANON_ALPHA).reshape(CANON_PIXELS), angle)
                )
            if variants:
                entries.append(
                    _TemplateEntry(
                        item=item, hist=hist, mean_bgr=mean, variants=tuple(variants)
                    )
                )
        if not entries:
            return None
        b_stack = np.stack(
            [v[0] for entry in entries for v in entry.variants]
        ).astype(np.float32)
        masks = np.stack([v[1] for entry in entries for v in entry.variants]).astype(bool)
        return _Group(
            shape=shape,
            quality=quality,
            entries=tuple(entries),
            b=b_stack,
            mask=masks,
            square=square,
            incomplete=incomplete,
        )

    def _group(self, shape: tuple[int, int], quality: str) -> Optional[_Group]:
        key = (tuple(shape), quality)
        if key not in self._groups:
            self._groups[key] = self._build_group(key[0], key[1])
        return self._groups[key]

    # ---- 匹配 ----

    def match_icon(
        self,
        shape: tuple[int, int],
        quality: str,
        image: np.ndarray,
        alpha: Optional[np.ndarray] = None,
    ) -> ItemMatch:
        shape = (int(shape[0]), int(shape[1]))
        result = ItemMatch(shape=shape, quality=quality, matched=False, reason="")
        group = self._group(shape, quality)
        if group is None:
            result.reason = "no_candidate"
            return result

        if image is None or getattr(image, "size", 0) == 0:
            result.reason = "no_icon"
            return result
        if image.ndim != 3:
            result.reason = "invalid_icon"
            return result
        if image.shape[2] == 4:
            rgba = image.astype(np.uint8).copy()
        else:
            if alpha is None:
                result.reason = "no_alpha"
                return result
            if alpha.shape[:2] != image.shape[:2]:
                alpha = cv2.resize(
                    alpha,
                    (image.shape[1], image.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            rgba = np.dstack([image[:, :, :3], alpha]).astype(np.uint8)
        if _tight(rgba) is None:
            result.reason = "empty_icon"
            return result

        canonical = _canonical(rgba)
        if canonical is None:
            result.reason = "empty_icon"
            return result
        a_rgb, a_alpha = canonical
        a_flat = a_rgb.reshape(CANON_PIXELS, 3)
        a_mask = (a_alpha > CANON_ALPHA).reshape(CANON_PIXELS)
        hist_a, mean_a = _color_features(rgba)

        coarse = _corr_multi(group.b, group.mask, a_flat, a_mask, (0, 0))
        selected: list[tuple[int, int]] = []
        variant_counts = [len(entry.variants) for entry in group.entries]
        offsets = np.cumsum([0] + variant_counts)
        for index, entry in enumerate(group.entries):
            count = variant_counts[index]
            start = int(offsets[index])
            segment = coarse[start : start + count]
            order = np.argsort(-segment)[: min(TOP_ANGLES, count)]
            for variant_index in order:
                selected.append((index, int(variant_index)))

        selected_rows = [
            int(offsets[ei]) + vi for ei, vi in selected
        ]
        b_sub = group.b[selected_rows]
        mask_sub = group.mask[selected_rows]
        best_corr = np.full(len(selected_rows), -1.0, np.float64)
        best_shift: list[tuple[int, int]] = [(0, 0)] * len(selected_rows)
        best_scale = [1.0] * len(selected_rows)
        for scale in SCALES:
            scaled_b, scaled_mask = _scale_batch(b_sub, mask_sub, scale)
            for shift in SHIFTS:
                values = _corr_multi(scaled_b, scaled_mask, a_flat, a_mask, shift)
                updated = values > best_corr
                for j in np.where(updated)[0]:
                    best_corr[j] = float(values[j])
                    best_shift[j] = shift
                    best_scale[j] = float(scale)

        per_entry: dict[int, MatchCandidate] = {}
        for row, (entry_index, variant_index) in enumerate(selected):
            entry = group.entries[entry_index]
            corr = float(best_corr[row])
            color_score = _hist_intersection(hist_a, entry.hist)
            score = CORR_WEIGHT * max(corr, 0.0) + COLOR_WEIGHT * color_score
            angle = entry.variants[variant_index][2]
            cand = MatchCandidate(
                item_name=entry.item.name,
                price=entry.item.price,
                item_type=entry.item.type,
                score=score,
                correlation=corr,
                color_score=color_score,
                angle=angle,
                scale=best_scale[row],
                shift=best_shift[row],
            )
            previous = per_entry.get(entry_index)
            if previous is None or cand.score > previous.score:
                per_entry[entry_index] = cand

        ranked = sorted(per_entry.values(), key=lambda c: -c.score)
        result.candidates = ranked[:MAX_CANDIDATES_OUT]
        top = ranked[0]
        second = ranked[1] if len(ranked) > 1 else None
        margin = top.score - (second.score if second is not None else 0.0)
        result.score = top.score
        result.correlation = top.correlation
        result.color_score = top.color_score
        result.margin = margin

        accepted = True
        reason = "matched"
        if group.incomplete:
            accepted = False
            reason = "incomplete_library"
        elif top.score < MIN_SCORE:
            if len(ranked) == 1 and top.score >= MIN_UNIQUE_SCORE:
                reason = "unique_candidate"
            else:
                accepted = False
                reason = "low_score"
        elif second is not None and margin < MIN_MARGIN:
            accepted = False
            reason = "ambiguous"
        elif len(ranked) == 1:
            reason = "unique_candidate"
        if accepted:
            result.matched = True
            result.reason = reason
            result.item_name = top.item_name
            result.price = top.price
            result.item_type = top.item_type
        else:
            result.reason = reason
        return result

    def match_card(self, card: "SettlementCard") -> ItemMatch:
        icon = getattr(card, "icon", None)
        if icon is None or getattr(icon, "image", None) is None:
            return ItemMatch(
                shape=tuple(card.shape),
                quality=card.quality,
                matched=False,
                reason="no_icon",
            )
        return self.match_icon(
            tuple(card.shape), card.quality, icon.image, getattr(icon, "alpha", None)
        )

    def match_cards(self, cards: Sequence["SettlementCard"]) -> list[ItemMatch]:
        return [self.match_card(card) for card in cards]


def summarize_matches(matches: Sequence[ItemMatch]) -> dict:
    """统计匹配结果，供会话 JSON/日志使用。"""
    matched = sum(1 for m in matches if m.matched)
    reasons: dict[str, int] = {}
    for m in matches:
        key = m.reason or ("matched" if m.matched else "unresolved")
        reasons[key] = reasons.get(key, 0) + 1
    return {
        "version": ITEM_MATCH_VERSION,
        "total": len(matches),
        "matched": matched,
        "unresolved": len(matches) - matched,
        "reasons": reasons,
    }


_DEFAULT_MATCHER: Optional[ItemMatcher] = None


def get_default_matcher() -> ItemMatcher:
    """进程内复用的默认匹配器（模型/变体缓存只构建一次）。"""
    global _DEFAULT_MATCHER
    if _DEFAULT_MATCHER is None:
        _DEFAULT_MATCHER = ItemMatcher()
    return _DEFAULT_MATCHER


def reset_default_matcher() -> None:
    """图鉴更新写入新库后丢弃缓存，让下一次匹配重新加载用户库。"""
    global _DEFAULT_MATCHER
    _DEFAULT_MATCHER = None


def match_settlement_cards(
    cards: Sequence["SettlementCard"], matcher: Optional[ItemMatcher] = None
) -> list[ItemMatch]:
    """便捷入口：匹配一组 SettlementCard（默认加载包内物品表与图标库）。"""
    active = matcher if matcher is not None else get_default_matcher()
    return active.match_cards(cards)


__all__ = [
    "ITEM_MATCH_VERSION",
    "ICON_LIBRARY_FILE",
    "ItemMatch",
    "ItemMatcher",
    "MatchCandidate",
    "get_default_matcher",
    "reset_default_matcher",
    "match_settlement_cards",
    "summarize_matches",
]
