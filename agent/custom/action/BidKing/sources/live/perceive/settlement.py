# -*- coding: utf-8 -*-
"""拍卖之王 —— 结算信息区字段 OCR（0b1c3）

只负责「结算帧 -> SettlementSummary」：读取头部（成交人昵称 / 流拍）、
最终成交价、实际价值、右上角当前估价、收益、奖励金获取。真值组装与
一致性校验在 ``core.settlement``；本模块不猜、不落盘。

约定与 ``fields.py`` 一致：每字段失败返回 None 并记 raw/flag，异常隔离。
实测 22 场结算帧的取数要点：

  - OCR 统一先 2× 放大（结算字号小，1× 时收益负号会被吞掉），解析失败回退 1×；
  - 收益文字颜色红=负、绿=正，符号以颜色为准、OCR 文本只作参考；
  - 奖励金整行 OCR 会拆成标签+数值两个结果，取所有结果按 x 排序拼接后再解析；
  - 千分位逗号可能被读成点、或插空格，数值解析统一去空白后走 core.util 规则；
  - 头部 ROI 同时覆盖昵称与流拍大字；仅当「流拍」且成交价/收益均为空才判流拍。

本模块与 ``fields.py`` / ``observation.py`` 同层，可以接触 Maa / utils；
``perceive/warehouse/`` 保持纯 cv2/numpy 不受影响。
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import Optional

import cv2
from maa.context import Context
from maa.pipeline import JRecognitionType, JOCR

from utils.logger import logger

try:  # 实机：custom.action.BidKing.sources.live.perceive
    from ....core.settlement import (
        OUTCOME_UNSOLD,
        SettlementSummary,
        is_unsold_text,
        parse_profit_field,
        parse_reward_line,
        parse_reward_tokens,
        parse_unsigned_field,
        profit_sign_from_image,
    )
    from ..layout import (
        PRICE_ROI,
        SETTLEMENT_HEADER_ROI,
        SETTLEMENT_PRICE_ROI,
        SETTLEMENT_PROFIT_ROI,
        SETTLEMENT_REWARD_ROI,
        SETTLEMENT_REWARD_VALUE_ROI,
        SETTLEMENT_VALUE_ROI,
    )
except ImportError:  # 离线：BidKing/ 在 sys.path 上，顶层包导入
    from core.settlement import (
        OUTCOME_UNSOLD,
        SettlementSummary,
        is_unsold_text,
        parse_profit_field,
        parse_reward_line,
        parse_reward_tokens,
        parse_unsigned_field,
        profit_sign_from_image,
    )
    from sources.live.layout import (
        PRICE_ROI,
        SETTLEMENT_HEADER_ROI,
        SETTLEMENT_PRICE_ROI,
        SETTLEMENT_PROFIT_ROI,
        SETTLEMENT_REWARD_ROI,
        SETTLEMENT_REWARD_VALUE_ROI,
        SETTLEMENT_VALUE_ROI,
    )

# 先 2× 放大再回退 1×（与图鉴名称/价格 OCR 的经验一致）
OCR_SCALES = (2.0, 1.0)


@dataclass
class _OcrRead:
    best: Optional[str] = None
    texts: list[str] = dc_field(default_factory=list)

    @property
    def merged(self) -> Optional[str]:
        if self.texts:
            return " ".join(self.texts)
        return self.best


def _crop_roi(frame, roi):
    if frame is None:
        return None
    x, y, w, h = [int(value) for value in roi]
    height, width = frame.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return frame[y1:y2, x1:x2]


def _ocr_once(context: Context, frame, roi, scale: float) -> _OcrRead:
    """裁剪 ROI（可放大）后做一次 OCR，返回 best 与按 x 排序的全部片段。"""
    crop = _crop_roi(frame, roi)
    if crop is None or crop.size == 0:
        return _OcrRead()
    if scale != 1.0:
        crop = cv2.resize(
            crop,
            (
                max(1, int(round(crop.shape[1] * scale))),
                max(1, int(round(crop.shape[0] * scale))),
            ),
            interpolation=cv2.INTER_CUBIC,
        )
    detail = context.run_recognition_direct(
        JRecognitionType.OCR,
        JOCR(roi=(0, 0, crop.shape[1], crop.shape[0])),
        crop,
    )
    if detail is None:
        return _OcrRead()
    results = list(getattr(detail, "all_results", None) or [])

    def _box_key(item):
        box = getattr(item, "box", None)
        if box is not None and len(box) >= 2:
            return (int(box[0]), int(box[1]))
        return (0, 0)

    results.sort(key=_box_key)
    texts: list[str] = []
    for item in results:
        text = str(getattr(item, "text", "") or "").strip()
        if text:
            texts.append(text)
    best = getattr(getattr(detail, "best_result", None), "text", None)
    best = str(best).strip() if best else None
    if not best and texts:
        best = " ".join(texts)
    return _OcrRead(best=best or None, texts=texts)


def _number_candidates(read: _OcrRead) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for text in (read.best, read.merged, "".join(read.texts)):
        if not text:
            continue
        cleaned = text.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _read_header(context: Context, frame) -> Optional[str]:
    """读取头部文本：成交人昵称，或流拍时的「流拍」。"""
    for scale in OCR_SCALES:
        read = _ocr_once(context, frame, SETTLEMENT_HEADER_ROI, scale)
        text = read.best or read.merged
        if text:
            cleaned = " ".join(str(text).split())
            if cleaned:
                return cleaned
    return None


def _read_unsigned(
    context: Context, frame, roi
) -> tuple[Optional[int], Optional[str]]:
    last_raw = None
    for scale in OCR_SCALES:
        read = _ocr_once(context, frame, roi, scale)
        raw = read.best or read.merged
        if raw:
            last_raw = raw
        for text in _number_candidates(read):
            value = parse_unsigned_field(text)
            if value is not None:
                return value, text
    return None, last_raw


def _read_profit(
    context: Context, frame
) -> tuple[Optional[int], Optional[str], list[str]]:
    """收益：OCR 取数值 + 文字颜色定正负。"""
    flags: list[str] = []
    last_raw = None
    magnitude = None
    used_text = None
    explicit: Optional[int] = None
    for scale in OCR_SCALES:
        read = _ocr_once(context, frame, SETTLEMENT_PROFIT_ROI, scale)
        raw = read.best or read.merged
        if raw:
            last_raw = raw
        for text in _number_candidates(read):
            parsed, sign = parse_profit_field(text)
            if parsed is not None:
                magnitude = parsed
                explicit = sign
                used_text = text
                break
        if magnitude is not None:
            break
    if magnitude is None:
        return None, last_raw, flags + ["profit_unreadable"]
    if magnitude == 0:
        return 0, used_text or last_raw, flags

    color_sign = profit_sign_from_image(frame, SETTLEMENT_PROFIT_ROI)
    if color_sign is not None:
        if explicit == -1 and color_sign == 1:
            flags.append("profit_sign_conflict")
        sign = color_sign
    elif explicit is not None:
        sign = explicit
        if sign > 0:
            # OCR 没有负号且颜色无法判定：可能是漏读负号，标记未验证
            flags.append("profit_sign_unverified")
    else:
        sign = 1
        flags.append("profit_sign_unverified")
    return sign * magnitude, used_text or last_raw, flags


def _read_reward(
    context: Context, frame
) -> tuple[Optional[int], Optional[str]]:
    """奖励金获取：整行标签解析，失败退回数值单列 ROI。"""
    last_raw = None
    for scale in OCR_SCALES:
        read = _ocr_once(context, frame, SETTLEMENT_REWARD_ROI, scale)
        merged = read.merged
        if merged:
            last_raw = merged
        value = parse_reward_line(merged)
        if value is not None:
            return value, merged
    # 标签 OCR 失败：数值单列兜底（片段可能带残留标签如「取：」）
    for scale in OCR_SCALES:
        read = _ocr_once(context, frame, SETTLEMENT_REWARD_VALUE_ROI, scale)
        merged = read.merged
        if merged:
            last_raw = last_raw or merged
        value = parse_unsigned_field(merged)
        if value is not None:
            return value, merged
        value = parse_reward_tokens(read.texts)
        if value is not None:
            return value, merged
    return None, last_raw


def perceive_settlement_summary(context: Context, frame) -> SettlementSummary:
    """从一帧结算画面提取全部结算字段；任一字段失败只置 None 并记 flag。"""
    summary = SettlementSummary()
    if frame is None:
        summary.flags.append("missing_frame")
        return summary
    flags = summary.flags

    def safe(name: str, fn, default):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - 字段异常不得影响其余字段
            logger.warning("⚠️ 结算字段 %s OCR 异常，按不可读处理: %s", name, exc)
            flags.append(f"{name}_error")
            return default

    header_raw = safe("header", lambda: _read_header(context, frame), None)
    header_unsold = is_unsold_text(header_raw)

    price, price_raw = safe(
        "price",
        lambda: _read_unsigned(context, frame, SETTLEMENT_PRICE_ROI),
        (None, None),
    )
    value, value_raw = safe(
        "value",
        lambda: _read_unsigned(context, frame, SETTLEMENT_VALUE_ROI),
        (None, None),
    )
    valuation, valuation_raw = safe(
        "valuation",
        lambda: _read_unsigned(context, frame, PRICE_ROI),
        (None, None),
    )
    profit, profit_raw = safe(
        "profit",
        lambda: _profit_with_flags(context, frame, flags),
        (None, None),
    )
    reward, reward_raw = safe(
        "reward", lambda: _read_reward(context, frame), (None, None)
    )

    summary.raw = {
        "header": header_raw,
        "price": price_raw,
        "value": value_raw,
        "valuation": valuation_raw,
        "profit": profit_raw,
        "reward": reward_raw,
    }
    summary.value = value
    summary.valuation = valuation
    summary.reward = reward

    if header_unsold and price is None and profit is None:
        # 流拍：头部显示「流拍」，成交价/收益为空；只保留实际价值与奖励金。
        # 收益为空是预期状态，不算 OCR 失败。
        summary.outcome = OUTCOME_UNSOLD
        summary.winner = None
        summary.price = None
        summary.profit = None
        if "profit_unreadable" in flags:
            flags.remove("profit_unreadable")
    else:
        summary.winner = header_raw
        summary.price = price
        summary.profit = profit
    return summary


def _profit_with_flags(
    context: Context, frame, flags: list[str]
) -> tuple[Optional[int], Optional[str]]:
    value, raw, extra_flags = _read_profit(context, frame)
    for flag in extra_flags:
        if flag not in flags:
            flags.append(flag)
    return value, raw


__all__ = [
    "perceive_settlement_summary",
]
