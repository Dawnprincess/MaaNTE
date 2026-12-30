# -*- coding: utf-8 -*-
"""拍卖之王 —— 结算真值组装与校验（0b1c3，核心层，零框架依赖）

输入是两类感知结果：

  - 结算界面字段（OCR，``SettlementSummary``）：成交人/流拍、最终成交价、
    实际价值、右上角当前估价、收益、奖励金获取；
  - 结算卡片（0b1c1）与图标匹配结果（0b1c2）：与
    ``preview/settlement_cards.json`` 中 ``cards`` 同形的逐卡 dict。

输出 ``core.contracts.Settlement``，由 ``core.session.write_settlement`` 落盘。
本模块只做纯数据转换、文本解析与一致性校验：

  - **不猜**：OCR 读不到就是 ``None``，不拿 0 或物品价总和替代；
  - 流拍只由显式「流拍」文本 + 成交价/收益为空判定；
  - 疑点（字段缺失、收益不等于价值减成交价、物品未全匹配、物品总和与
    实际价值不一致等）全部记进 ``flags`` / ``checks``，不覆盖 OCR 原值；
  - 结算真值不读 warehouse state。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field as dc_field
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from .contracts import Item, Settlement
from .util import extract_price, parse_signed_price

SETTLEMENT_ASSEMBLY_VERSION = "0b1c3.1"

OUTCOME_DEAL = "deal"
OUTCOME_UNSOLD = "unsold"
OUTCOME_UNKNOWN = "unknown"

UNSOLD_TEXT = "流拍"

# 结算展示的包裹网格尺寸
GRID_COLS = 10
GRID_ROWS = 25

# 收益文字颜色判正负：红=负、绿=正
PROFIT_SAT_MIN = 80
PROFIT_VAL_MIN = 100
PROFIT_SIGN_MARGIN = 30
PROFIT_MIN_PIXELS = 40

_REWARD_LABEL_RE = re.compile(r"奖励金获取\s*[:：]?\s*(.+)$")


@dataclass
class SettlementSummary:
    """结算界面字段的感知结果（live 层填充，核心层消费）。

    ``value`` 是界面「实际价值」，``valuation`` 是右上角「当前估价」
    （跳过动画后两者应相等，用作交叉校验）；``outcome`` 仅在识别到
    「流拍」时为 ``unsold``，其余留 None 由 ``build_settlement`` 推断。
    ``raw`` 保存各字段 OCR 原始文本，供复核。
    """

    winner: Optional[str] = None
    price: Optional[int] = None
    value: Optional[int] = None
    valuation: Optional[int] = None
    profit: Optional[int] = None
    reward: Optional[int] = None
    outcome: Optional[str] = None
    raw: dict[str, Optional[str]] = dc_field(default_factory=dict)
    flags: list[str] = dc_field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "winner": self.winner,
            "price": self.price,
            "value": self.value,
            "valuation": self.valuation,
            "profit": self.profit,
            "reward": self.reward,
            "outcome": self.outcome,
            "raw": dict(self.raw),
            "flags": list(self.flags),
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "SettlementSummary":
        return cls(
            winner=raw.get("winner"),
            price=_opt_int(raw.get("price")),
            value=_opt_int(raw.get("value")),
            valuation=_opt_int(raw.get("valuation")),
            profit=_opt_int(raw.get("profit")),
            reward=_opt_int(raw.get("reward")),
            outcome=raw.get("outcome"),
            raw={
                str(k): (None if v is None else str(v))
                for k, v in (raw.get("raw") or {}).items()
            },
            flags=[str(flag) for flag in raw.get("flags") or []],
        )


# ---------------------------------------------------------------------------
# OCR 文本解析（纯函数）
# ---------------------------------------------------------------------------


def parse_unsigned_field(text: Optional[str]) -> Optional[int]:
    """解析无符号金额字段；先去掉空白（OCR 可能在千分位间插空格）。"""
    if not text:
        return None
    return extract_price("".join(str(text).split()))


def parse_profit_field(text: Optional[str]) -> tuple[Optional[int], Optional[int]]:
    """解析收益字段，返回 ``(数值绝对值, 显式符号)``。

    OCR 可能丢掉负号（1× 识别时实测 4 例），所以符号只作参考，最终由
    ``profit_sign_from_image`` 的颜色判定。解析失败返回 ``(None, None)``。
    """
    if not text:
        return None, None
    value = parse_signed_price(text)
    if value is None:
        return None, None
    return abs(value), (-1 if value < 0 else 1)


def parse_reward_line(text: Optional[str]) -> Optional[int]:
    """从「奖励金获取：1,705」整行文本里取标签后的金额。"""
    if not text:
        return None
    matched = _REWARD_LABEL_RE.search(str(text))
    if not matched:
        return None
    return parse_unsigned_field(matched.group(1))


def parse_reward_tokens(texts: Sequence[Optional[str]]) -> Optional[int]:
    """奖励金兜底解析：从 OCR 片段里找最后一个可解析的金额。

    整行 OCR 有时把标签和数值拆成两个结果（如 ``['取：', '0']``），
    或标签被误读；优先取靠后的独立数值片段，再尝试拼接后解析。
    """
    items = [str(text) for text in texts or [] if text]
    for text in reversed(items):
        value = parse_unsigned_field(text)
        if value is not None:
            return value
    if items:
        return parse_unsigned_field("".join(items))
    return None


def is_unsold_text(text: Optional[str]) -> bool:
    """结算头部是否显示「流拍」。"""
    return bool(text) and UNSOLD_TEXT in str(text)


def profit_sign_from_image(frame, roi) -> Optional[int]:
    """按收益 ROI 内文字颜色判定正负：红色 -> -1，绿色 -> +1。

    红/绿文字饱和度远高于暗色卡片背景；像素不足或颜色不明确时返回 None。
    """
    if frame is None:
        return None
    x, y, w, h = [int(value) for value in roi]
    height, width = frame.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    if crop.ndim != 3 or crop.shape[2] < 3:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 1] >= PROFIT_SAT_MIN) & (hsv[:, :, 2] >= PROFIT_VAL_MIN)
    if int(mask.sum()) < PROFIT_MIN_PIXELS:
        return None
    pixels = crop[mask].astype(np.float32)
    blue, green, red = (
        float(pixels[:, 0].mean()),
        float(pixels[:, 1].mean()),
        float(pixels[:, 2].mean()),
    )
    if red >= green + PROFIT_SIGN_MARGIN:
        return -1
    if green >= red + PROFIT_SIGN_MARGIN:
        return 1
    return None


# ---------------------------------------------------------------------------
# 组装与校验
# ---------------------------------------------------------------------------


def _opt_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _pair(value: Any) -> Optional[tuple[int, int]]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        return int(value[0]), int(value[1])
    except (TypeError, ValueError):
        return None


def _card_rect(card: dict) -> Optional[tuple[int, int, int, int]]:
    """卡片 -> 闭区间格子 bbox ``(r0, c0, r1, c1)``。"""
    pos = _pair(card.get("pos"))
    shape = _pair(card.get("shape"))
    if pos is None or shape is None:
        return None
    c0, r0 = pos
    cols, rows = shape
    if cols <= 0 or rows <= 0:
        return None
    return r0, c0, r0 + rows - 1, c0 + cols - 1


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ar0, ac0, ar1, ac1 = a
    br0, bc0, br1, bc1 = b
    return not (ar1 < br0 or br1 < ar0 or ac1 < bc0 or bc1 < ac0)


def _resolve_outcome(summary: SettlementSummary, add_flag) -> str:
    if summary.outcome in (OUTCOME_DEAL, OUTCOME_UNSOLD):
        return str(summary.outcome)
    if summary.winner:
        return OUTCOME_DEAL
    add_flag("outcome_unknown")
    return OUTCOME_UNKNOWN


def build_settlement(
    summary: Optional[SettlementSummary],
    cards: Sequence[dict],
    match_summary: Optional[dict] = None,
    perception_stats: Optional[dict] = None,
    perception_version: str = "",
    card_error: Optional[str] = None,
) -> Settlement:
    """结算界面字段 + 结算卡 -> ``Settlement``（真值 + 校验信息）。

    未决卡片不猜：不进入 ``items``，只进 ``unresolved_cards`` 并标
    ``items_incomplete``。所有 OCR 原值与校验结果写入 ``extra``（平铺到
    settlement.json 顶层）。
    """
    summary = summary or SettlementSummary()
    card_list = [card for card in (cards or []) if isinstance(card, dict)]
    match_summary = dict(match_summary or {})

    flags: list[str] = []

    def add_flag(name: str) -> None:
        if name and name not in flags:
            flags.append(name)

    for flag in summary.flags:
        add_flag(str(flag))

    outcome = _resolve_outcome(summary, add_flag)

    # ---- 字段与交叉校验 ----
    value = summary.value
    valuation = summary.valuation
    value_matches_valuation: Optional[bool] = None
    if summary.value is not None and valuation is not None:
        value_matches_valuation = summary.value == valuation
        if value != valuation:
            add_flag("value_conflict")
    elif value is None and valuation is not None:
        # 实际价值读失败时用右上角当前估价兜底（两者跳过动画后应相等）
        value = valuation
        add_flag("value_from_valuation")

    if outcome == OUTCOME_UNSOLD:
        # 流拍：无获拍人、无成交价/收益；只保留实际价值与奖励金（应为 0）
        winner = None
        price = None
        profit = None
        if value is None:
            add_flag("missing_value")
        if summary.reward is None:
            add_flag("missing_reward")
    else:
        winner = summary.winner
        price = summary.price
        profit = summary.profit
        if winner is None:
            add_flag("missing_winner")
        if price is None:
            add_flag("missing_price")
        if value is None:
            add_flag("missing_value")
        if profit is None:
            add_flag("missing_profit")
        if summary.reward is None:
            add_flag("missing_reward")
        if price is None and profit is None:
            # 成交画面不会两个都空；多半是流拍未识别或 OCR 失败，不硬标 deal
            add_flag("outcome_ambiguous")

    # ---- 卡片 -> items / unresolved_cards ----
    items: list[Item] = []
    unresolved_cards: list[dict] = []
    for card in card_list:
        match = card.get("match") if isinstance(card.get("match"), dict) else {}
        pos = _pair(card.get("pos"))
        shape = _pair(card.get("shape"))
        matched = (
            match.get("status") == "matched"
            and match.get("item_name") is not None
            and match.get("price") is not None
        )
        if matched:
            items.append(
                Item(
                    name=str(match.get("item_name") or ""),
                    quality=str(card.get("quality") or ""),
                    shape=shape or (0, 0),
                    price=int(match.get("price")),
                    type=match.get("type"),
                    pos=pos,
                )
            )
            continue
        if not match:
            reason = "missing_match"
        else:
            reason = str(match.get("reason") or "unresolved")
        unresolved_cards.append(
            {
                "id": str(card.get("id") or ""),
                "quality": card.get("quality"),
                "pos": list(pos) if pos is not None else None,
                "shape": list(shape) if shape is not None else None,
                "reason": reason,
                "score": match.get("score"),
                "candidates": [
                    {
                        "item_name": candidate.get("item_name"),
                        "price": candidate.get("price"),
                        "score": candidate.get("score"),
                    }
                    for candidate in (match.get("candidates") or [])[:3]
                    if isinstance(candidate, dict)
                ],
            }
        )

    if unresolved_cards:
        add_flag("items_incomplete")
    if match_summary.get("error"):
        add_flag("item_match_error")
    if card_error:
        add_flag("cards_failed")
    if not card_list:
        add_flag("no_cards")

    # ---- 数值一致性 ----
    item_price_sum = sum(item.price for item in items)
    all_items_resolved = bool(card_list) and not unresolved_cards
    profit_matches: Optional[bool] = None
    if profit is not None and value is not None and price is not None:
        profit_matches = profit == value - price
        if not profit_matches:
            add_flag("profit_mismatch")
    value_minus_sum: Optional[int] = None
    if value is not None:
        value_minus_sum = value - item_price_sum
    if all_items_resolved and value is not None and item_price_sum != value:
        # 规则：实际价值含场地加成，物品按基础价格求和时预期不一致
        add_flag("value_sum_mismatch")

    # ---- 网格几何 ----
    rects: list[tuple[int, int, int, int]] = []
    cells = 0
    geometry_missing = False
    for card in card_list:
        rect = _card_rect(card)
        if rect is None:
            geometry_missing = True
            continue
        rects.append(rect)
        shape = _pair(card.get("shape"))
        if shape is not None:
            cells += shape[0] * shape[1]
    out_of_bounds = any(
        r0 < 0
        or c0 < 0
        or r1 >= GRID_ROWS
        or c1 >= GRID_COLS
        for r0, c0, r1, c1 in rects
    )
    overlap = False
    for index, rect in enumerate(rects):
        for other in rects[index + 1 :]:
            if _overlap(rect, other):
                overlap = True
                break
        if overlap:
            break
    if geometry_missing:
        add_flag("card_geometry_missing")
    if out_of_bounds:
        add_flag("card_out_of_bounds")
    if overlap:
        add_flag("card_overlap")

    checks = {
        "profit_matches": profit_matches,
        "item_price_sum": item_price_sum,
        "value_minus_sum": value_minus_sum,
        "all_items_resolved": all_items_resolved,
        "card_count": len(card_list),
        "resolved_count": len(items),
        "unresolved_count": len(unresolved_cards),
        "cells": cells,
        "overlap": overlap,
        "out_of_bounds": out_of_bounds,
        "valuation": summary.valuation,
        "value_matches_valuation": value_matches_valuation,
    }
    if perception_stats:
        checks["perception_unresolved"] = perception_stats.get("unresolved")
    if card_error:
        checks["cards_error"] = card_error

    extra = {
        "assembly_version": SETTLEMENT_ASSEMBLY_VERSION,
        "summary_raw": dict(summary.raw),
        "flags": flags,
        "checks": checks,
        "unresolved_cards": unresolved_cards,
        "item_match": match_summary,
        "perception_version": perception_version,
    }
    return Settlement(
        value=value,
        items=items,
        outcome=outcome,
        price=price,
        winner=winner,
        profit=profit,
        reward=summary.reward,
        extra=extra,
    )


__all__ = [
    "SETTLEMENT_ASSEMBLY_VERSION",
    "OUTCOME_DEAL",
    "OUTCOME_UNSOLD",
    "OUTCOME_UNKNOWN",
    "UNSOLD_TEXT",
    "SettlementSummary",
    "parse_unsigned_field",
    "parse_profit_field",
    "parse_reward_line",
    "parse_reward_tokens",
    "is_unsold_text",
    "profit_sign_from_image",
    "build_settlement",
]
