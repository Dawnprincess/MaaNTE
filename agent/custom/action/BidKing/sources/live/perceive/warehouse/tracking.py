# -*- coding: utf-8 -*-
"""跨轮仓库状态融合（0b1b3）。

输入是每轮 `RoundPerception` 的原始块检测；输出是只增不减的
`WarehouseState`。原始检测不改写：它是证据，state 是解释。

核心不变量（规则 6.2–6.5）：

- 布局整局固定，物品不移动、不增删；
- 轮廓精确到（列, 行），品质固定，信息只增不减；
- 同一物品重复展示品质仍是同一格；`quality_hint` 只是一个格子，
  不是 1×1 物品。

因此：

- confirmed item 的形状/位置/品质不可变；
- tentative item 只允许被可靠证据（干净的 silhouette / quality_silhouette）
  修正；tentative 之间的冲突只记录，不推进；
- 所有冲突显式写进 events / items.flags，不静默覆盖。
"""

from __future__ import annotations

from typing import Iterable, Optional

try:  # 实机：custom.action.BidKing.sources.live.perceive.warehouse
    from .....core.contracts import (
        CELL_ITEM,
        CELL_QUALITY_HINT,
        CELL_QUALITY_SILHOUETTE,
        CELL_SILHOUETTE,
        CELL_UNKNOWN,
        KnownItem,
        PageRef,
        QualityHint,
        WarehouseState,
        WAREHOUSE_TRACKING_VERSION,
    )
    from .....core.geometry import COLS, ROWS, page_row_range
except ImportError:  # 离线：BidKing/ 在 sys.path 上，顶层包导入
    from core.contracts import (
        CELL_ITEM,
        CELL_QUALITY_HINT,
        CELL_QUALITY_SILHOUETTE,
        CELL_SILHOUETTE,
        CELL_UNKNOWN,
        KnownItem,
        PageRef,
        QualityHint,
        WarehouseState,
        WAREHOUSE_TRACKING_VERSION,
    )
    from core.geometry import COLS, ROWS, page_row_range

from .blocks import (
    PERCEPTION_VERSION,
    Block,
    _fill_mode,
    _icon_features,
)
from .palette import classify_bgr
from .round import RoundPerception

# 证据级别：
#   A 可靠：可确认/修正形状
#   B 暂定：只能新建 tentative，不能改 prior 形状
#   H 品质提示：只产生 quality_hint
#   C 不可用：unknown / 弱边 / 拆分失败
TIER_RELIABLE = "A"
TIER_TENTATIVE = "B"
TIER_HINT = "H"
TIER_UNTRUSTED = "C"

_STATE_RANK = {
    CELL_UNKNOWN: 0,
    CELL_SILHOUETTE: 1,
    CELL_QUALITY_HINT: 1,
    CELL_QUALITY_SILHOUETTE: 2,
    CELL_ITEM: 3,
}

# 只把与“这条证据有多确定”相关的标记带到 prior 上；形状类标记
# （weak_border/ambiguous_page/...）属于当轮检测，不写进 item。
_EVIDENCE_FLAGS = {
    "ambiguous_glow",
    "ambiguous_internal_seam",
    "ambiguous_icon",
}

_ITEM_STATES = {CELL_SILHOUETTE, CELL_QUALITY_SILHOUETTE, CELL_ITEM}


def _event(kind: str, round_no: Optional[int], **kwargs) -> dict:
    payload = {"kind": kind, "round": round_no}
    payload.update(kwargs)
    return payload


def _cells_list(cells: Iterable[tuple[int, int]]) -> list[list[int]]:
    return [[row, col] for row, col in sorted(cells)]


def _bbox_of_cells(cells: Iterable[tuple[int, int]]) -> Optional[list[int]]:
    cells = list(cells)
    if not cells:
        return None
    rows = [cell[0] for cell in cells]
    cols = [cell[1] for cell in cells]
    return [min(rows), min(cols), max(rows), max(cols)]


def _rect_from_cells(cells: Iterable[tuple[int, int]]) -> Optional[tuple[int, int, int, int]]:
    """返回 (r0,c0,r1,c1)；非矩形返回 None。"""
    cells = set(cells)
    if not cells:
        return None
    r0 = min(row for row, _col in cells)
    r1 = max(row for row, _col in cells)
    c0 = min(col for _row, col in cells)
    c1 = max(col for _row, col in cells)
    if len(cells) != (r1 - r0 + 1) * (c1 - c0 + 1):
        return None
    return r0, c0, r1, c1


def _item_cells(item: KnownItem) -> set[tuple[int, int]]:
    c0, r0 = item.pos
    cols, rows = item.shape
    return {
        (row, col)
        for row in range(r0, r0 + rows)
        for col in range(c0, c0 + cols)
    }


def _contains_cell(item: KnownItem, pos: tuple[int, int]) -> bool:
    col, row = pos
    c0, r0 = item.pos
    cols, rows = item.shape
    return c0 <= col < c0 + cols and r0 <= row < r0 + rows


def _overlaps(item: KnownItem, cells: set[tuple[int, int]]) -> bool:
    r0, c0, r1, c1 = item.bbox
    for row, col in cells:
        if r0 <= row <= r1 and c0 <= col <= c1:
            return True
    return False


def _add_flag(item: KnownItem, flag: str) -> None:
    if flag not in item.flags:
        item.flags.append(flag)


def _tier(block: Block) -> str:
    """把单轮块映射到证据级别。
    A 可靠:干净的silhouette / quality_silhoutte
    B 暂定:item块(单轮会误判，只能暂定)、带ambiguous_page的形状
    H hint:quality_hint和流光灰区的1*1
    C 不可用: unknown/弱边/拆分失败
    """
    flags = set(block.flags)
    if block.state == CELL_QUALITY_HINT:
        return TIER_HINT
    if block.state == CELL_QUALITY_SILHOUETTE and "ambiguous_1x1" in flags:
        # 流光灰区的 1×1：形状不确定，但品质色仍然有效，只做 hint。
        return TIER_HINT
    if block.state == CELL_ITEM:
        return TIER_TENTATIVE
    if block.state in (CELL_SILHOUETTE, CELL_QUALITY_SILHOUETTE):
        # 跨页缝/弱边/拆分失败的形状不能确认；ambiguous_glow 与
        # ambiguous_internal_seam 只表示语义/内部接缝有歧义，形状仍可靠。
        if flags & {"weak_border", "ambiguous_split", "ambiguous_page"}:
            return TIER_TENTATIVE
        return TIER_RELIABLE
    return TIER_UNTRUSTED


def _crop_bbox(canvas, bbox: tuple[int, int, int, int]):
    """按格子 bbox 从合并画布裁出像素区域；越界收敛。"""
    if canvas is None or getattr(canvas, "size", 0) == 0:
        return None
    height, width = canvas.shape[:2]
    cell_w = width / COLS
    r0, c0, r1, c1 = bbox
    x0 = max(0, min(width, round(c0 * cell_w)))
    x1 = max(0, min(width, round((c1 + 1) * cell_w)))
    y0 = max(0, min(height, round(r0 * cell_w)))
    y1 = max(0, min(height, round((r1 + 1) * cell_w)))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return canvas[y0:y1, x0:x1]


class WarehouseTracker:
    """会话级仓库跟踪器；同一份输入序列必须产生同一份输出。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._items: list[KnownItem] = []
        self._hints: list[QualityHint] = []
        self._next_id = 1
        self._last_round: Optional[int] = None
        self._last_state: Optional[WarehouseState] = None

    # ---------- 只读视图 ----------

    @property
    def last_state(self) -> Optional[WarehouseState]:
        return self._last_state

    @property
    def last_round(self) -> Optional[int]:
        return self._last_round

    @property
    def items(self) -> list[KnownItem]:
        return list(self._items)

    @property
    def hints(self) -> list[QualityHint]:
        return list(self._hints)

    # ---------- 主入口 ----------

    def update(
        self, perception: RoundPerception, round_no: Optional[int] = None
    ) -> WarehouseState:
        """融合一轮感知，返回本轮结束时的累计状态。"""
        events: list[dict] = []
        unresolved: list[dict] = []
        detection = perception.detection

        # ---1.将本轮的percetion中的每个块映射为(tier, block)分级的证据列表
        evidence = [(_tier(block), block) for block in detection.blocks]

        # ---2.收集本轮的quality_hint块，算出hint_cells
        round_hints = [
            block
            for tier, block in evidence
            if tier == TIER_HINT and block.quality is not None
        ]

        # 取出记录过的hints中的位置（有重复的会自动去重），然后将本轮的round_hints也加进去（同样可去重）
        # 最终hint_cells为已积累+本轮新增的提示类格子集合
        hint_cells = {hint.pos for hint in self._hints}
        hint_cells.update(block.pos for block in round_hints)

        # ---3.排序 可靠证据先处理，其次 tentative；同一级别按位置/id 固定顺序。
        # 筛选出A和B级块
        shape_blocks = [
            (tier, block)
            for tier, block in evidence
            if tier in (TIER_RELIABLE, TIER_TENTATIVE)
        ]
        # 排序，按 AB，行，列，id的顺序排列块
        shape_blocks.sort(
            key=lambda entry: (
                0 if entry[0] == TIER_RELIABLE else 1,
                entry[1].bbox[0],
                entry[1].bbox[1],
                entry[1].block_id,
            )
        )

        # ---4.逐块融合，非矩形记录ignore跳过
        for tier, block in shape_blocks:
            if _rect_from_cells(block.cells) is None:
                events.append(
                    _event(
                        "ignored_non_rectangular",
                        round_no,
                        block_id=block.block_id,
                        bbox=list(block.bbox),
                        state=block.state,
                    )
                )
                continue
            self._apply_block(
                block,
                tier,
                round_no,
                hint_cells,
                perception.canvas,
                events,
                unresolved,
            )

        # 本轮hint落库（去重，记冲突）
        self._ingest_hints(round_hints, round_no, events)
        # 把hint吸收进confirmed物品，或保留在pending
        self._absorb_hints(round_no, events)

        # 构造WarehouseState(格子矩阵、items、hints...)
        state = self._build_state(
            perception, round_no, events, unresolved
        )
        self._last_state = state
        if round_no is not None:
            self._last_round = round_no
        return state

    # ---------- 单个块的融合 ----------

    def _apply_block(
        self,
        block: Block,
        tier: str,
        round_no: Optional[int],
        hint_cells: set[tuple[int, int]],
        canvas,
        events: list[dict],
        unresolved: list[dict],
    ) -> None:
        # 块格子转为frozenset(便于做集合运算等)
        cells = frozenset(block.cells)
        # 空块直接返回
        if not cells:
            return

        # ---1. 检查是否与已确认的块重叠，重叠的块记录在confirmed中
        confirmed = [
            item
            for item in self._items
            if item.confirmed and _overlaps(item, cells)
        ]
        # 如果存在有重叠的情况，就走可靠块重叠的情况处理
        if confirmed:
            self._apply_with_confirmed(
                block,
                cells,
                confirmed,
                round_no,
                canvas,
                events,
                unresolved,
            )
            return

        # ---2. 记录是否与暂定块重叠
        tentative = [
            item
            for item in self._items
            if not item.confirmed and _overlaps(item, cells)
        ]

        # 当前块有几个格子落在hint_cells中
        hint_count = sum(1 for cell in hint_cells if cell in cells)
        # 若>=2，走多hint情况，
        if hint_count >= 2:
            self._apply_multi_hint(
                block,
                cells,
                tentative,
                round_no,
                events,
                unresolved,
            )
            return
        # 按---3.tier走普通路径（到这里说明与已知块无冲突，正常记录即可）


        if tier == TIER_RELIABLE:
            self._apply_reliable(
                block, cells, tentative, round_no, events, unresolved
            )
        else:
            self._apply_tentative(
                block, cells, tentative, round_no, events, unresolved
            )

    def _apply_with_confirmed(
        self,
        block: Block,
        cells: frozenset[tuple[int, int]],
        confirmed: list[KnownItem],
        round_no: Optional[int],
        canvas,
        events: list[dict],
        unresolved: list[dict],
    ) -> None:
        """新块与 confirmed 相交：confirmed 形状绝对不变，只吸收/记录。"""
        if len(confirmed) == 1:
            item = confirmed[0]
            item_cells = _item_cells(item)
            if cells == item_cells:
                # 新旧块完全一致，理想情况，直接将新块的新信息吸收
                self._absorb_block_into_item(item, block, round_no, events)
                events.append(
                    _event(
                        "matched_confirmed",
                        round_no,
                        block_id=block.block_id,
                        item_id=item.item_id,
                        state=block.state,
                        quality=block.quality,
                    )
                )
                return
            if cells < item_cells:
                # B 是 confirmed L 的一个片段：形状丢掉，但新块的新语义可并入 L。(即识别形状错误，但品质等信息可以接受)
                self._absorb_block_into_item(item, block, round_no, events)
                events.append(
                    _event(
                        "split_by_prior",
                        round_no,
                        block_id=block.block_id,
                        item_id=item.item_id,
                        cells=_cells_list(cells),
                        state=block.state,
                        quality=block.quality,
                    )
                )
                return

        # 其余情况都是 merge / 部分重叠：B 不能作为单件可信形状。（与多个可靠块重叠、比可靠块更大等）
        prior_ids = [item.item_id for item in confirmed]
        events.append(
            _event(
                "merge_by_prior",
                round_no,
                block_id=block.block_id,
                item_ids=prior_ids,
                block_bbox=list(block.bbox),
                block_state=block.state,
                quality=block.quality,
            )
        )
        # 与多个confirmed块重叠，将完整包含在新块中的confirmed块试图从B获取新语义，不完整的不获取（可能有误导）
        confirmed_cells: set[tuple[int, int]] = set()
        for item in confirmed:
            item_cells = _item_cells(item)
            confirmed_cells |= item_cells
            # 只有整件都落在 B 内，才按该件自己的区域抽样分配语义。
            if item_cells <= cells:
                self._absorb_verified_region(
                    item, block, canvas, round_no, events
                )
        # 新块B与confirmed不重叠的部分，无法判断
        extra = set(cells) - confirmed_cells
        if extra:
            unresolved.append(
                {
                    "reason": "merge_extra",
                    "round": round_no,
                    "block_id": block.block_id,
                    "cells": _cells_list(extra),
                    "bbox": _bbox_of_cells(extra),
                }
            )

    def _absorb_block_into_item(
        self,
        item: KnownItem,
        block: Block,
        round_no: Optional[int],
        events: list[dict],
    ) -> None:
        """把片段/同形状块的明确语义并入 item；形状永远不变。"""
        old_state, old_quality = item.state, item.quality

        if block.quality is not None:
            if item.quality is None:
                item.quality = block.quality
                if item.state == CELL_SILHOUETTE:
                    item.state = CELL_QUALITY_SILHOUETTE
            elif item.quality != block.quality:
                _add_flag(item, "quality_conflict")
                events.append(
                    _event(
                        "quality_conflict",
                        round_no,
                        item_id=item.item_id,
                        block_id=block.block_id,
                        prior=item.quality,
                        observed=block.quality,
                        action="kept_prior",
                    )
                )

        if block.state == CELL_ITEM:
            # 物品艺术图已出现：整个 confirmed 形状升级为 item；
            # 即使本轮只看到片段，也说明这件物品的图已揭示。
            item.state = CELL_ITEM
        elif (
            block.state == CELL_QUALITY_SILHOUETTE
            and item.state == CELL_SILHOUETTE
            and item.quality is not None
        ):
            item.state = CELL_QUALITY_SILHOUETTE

        for flag in block.flags:
            if flag in _EVIDENCE_FLAGS and flag not in item.flags:
                item.flags.append(flag)

        if round_no is not None:
            item.last_round = round_no

        if item.state != old_state or item.quality != old_quality:
            events.append(
                _event(
                    "upgrade",
                    round_no,
                    item_id=item.item_id,
                    block_id=block.block_id,
                    from_state=old_state,
                    to_state=item.state,
                    from_quality=old_quality,
                    to_quality=item.quality,
                )
            )

    def _absorb_verified_region(
        self,
        item: KnownItem,
        block: Block,
        canvas,
        round_no: Optional[int],
        events: list[dict],
    ) -> None:
        """合并块覆盖多件时，按每件自己的像素区域验证品质/图标。
        提取新块与confirmed完整重叠部分的信息（即虽然形状不可信，但其他信息例如品质等可以接受）
        """
        crop = _crop_bbox(canvas, item.bbox)
        if crop is None:
            return
        fill = _fill_mode(crop)
        sampled_quality = classify_bgr(fill)
        changed = False

        if (
            block.quality is not None
            and sampled_quality == block.quality
        ):
            if item.quality is None:
                item.quality = block.quality
                if item.state == CELL_SILHOUETTE:
                    item.state = CELL_QUALITY_SILHOUETTE
                changed = True
            elif item.quality != block.quality:
                _add_flag(item, "quality_conflict")
                events.append(
                    _event(
                        "quality_conflict",
                        round_no,
                        item_id=item.item_id,
                        block_id=block.block_id,
                        prior=item.quality,
                        observed=block.quality,
                        action="kept_prior",
                        source="region_sample",
                    )
                )

        if block.state == CELL_ITEM and item.state != CELL_ITEM:
            _outlier, _edge, _local, icon_score = _icon_features(crop, fill)
            if icon_score >= 1.0:
                item.state = CELL_ITEM
                changed = True
            elif icon_score >= 0.6:
                _add_flag(item, "ambiguous_icon")

        if round_no is not None:
            item.last_round = round_no
        if changed:
            events.append(
                _event(
                    "upgrade_by_region",
                    round_no,
                    item_id=item.item_id,
                    block_id=block.block_id,
                    state=item.state,
                    quality=item.quality,
                )
            )

    def _apply_reliable(
        self,
        block: Block,
        cells: frozenset[tuple[int, int]],
        tentative: list[KnownItem],
        round_no: Optional[int],
        events: list[dict],
        unresolved: list[dict],
    ) -> None:
        """可靠块：可确认新物品，也可修正/retire tentative。
        1.没有重叠暂定块，直接确认
        2.有重叠的暂定块，进行修正
        """
        if not tentative:
            item = self._new_item(block, confirmed=True, round_no=round_no)
            self._items.append(item)
            events.append(
                _event(
                    "new_confirmed",
                    round_no,
                    item_id=item.item_id,
                    block_id=block.block_id,
                    bbox=list(block.bbox),
                    state=item.state,
                    quality=item.quality,
                )
            )
            return

        # 复用重叠最大的 tentative id，保证 id 稳定；tie 取先创建的。
        ordered = sorted(tentative, key=lambda item: item.item_id)
        chosen = max(ordered, key=lambda item: len(_item_cells(item) & cells))
        chosen_cells = _item_cells(chosen)

        # 遍历所有暂定项，逐个处理
        for item in tentative:
            item_cells = _item_cells(item)
            # 保留重叠最大块（如果最大重叠块是部分重叠，其余部分记为unresolved）
            if item is chosen:
                remainder = item_cells - cells
                if remainder:
                    unresolved.append(
                        {
                            "reason": "tentative_remainder",
                            "round": round_no,
                            "block_id": block.block_id,
                            "item_id": item.item_id,
                            "cells": _cells_list(remainder),
                            "bbox": _bbox_of_cells(remainder),
                        }
                    )
                continue
            # 其他暂定块从记录中删掉
            self._items.remove(item)
            # 如果该删掉的块被新块完全覆盖，则记为被可靠块淘汰
            if item_cells <= cells:
                events.append(
                    _event(
                        "retired_by_reliable",
                        round_no,
                        item_id=item.item_id,
                        superseded_by=chosen.item_id,
                        block_id=block.block_id,
                        bbox=list(item.bbox),
                    )
                )
            # 部分覆盖，剩余部分记为unresolved
            else:
                remainder = item_cells - cells
                if remainder:
                    unresolved.append(
                        {
                            "reason": "tentative_remainder",
                            "round": round_no,
                            "block_id": block.block_id,
                            "item_id": item.item_id,
                            "cells": _cells_list(remainder),
                            "bbox": _bbox_of_cells(remainder),
                        }
                    )
                events.append(
                    _event(
                        "retired_by_reliable",
                        round_no,
                        item_id=item.item_id,
                        superseded_by=chosen.item_id,
                        block_id=block.block_id,
                        bbox=list(item.bbox),
                        partial=True,
                    )
                )

        # 到这里，与新块重叠的其他暂定块都被剔除，只留一个最大的，下面需要将新块确定为可靠块
        # 先记录一下剩余的一个暂定块的情况
        old_state, old_quality = chosen.state, chosen.quality
        old_pos, old_shape = chosen.pos, chosen.shape
        # 是否是状态升级（只有一个暂定项，且格子完全一样），用于区分是修正还是状态升级
        exact_promotion = len(tentative) == 1 and chosen_cells == cells

        # 原暂定块替换为新块的信息
        chosen.pos = block.pos
        chosen.shape = block.shape
        chosen.confirmed = True
        chosen.last_round = round_no if round_no is not None else chosen.last_round

        if exact_promotion:
            # 形状没变：旧语义仍然属于同一件物品，按“只升级”合并，并单独处理品质问题。
            new_state = self._merge_state(chosen.state, block.state)
            new_quality = chosen.quality
            if block.quality is not None:
                if new_quality is None:
                    new_quality = block.quality
                elif new_quality != block.quality:
                    _add_flag(chosen, "quality_conflict")
                    events.append(
                        _event(
                            "quality_conflict",
                            round_no,
                            item_id=chosen.item_id,
                            block_id=block.block_id,
                            prior=new_quality,
                            observed=block.quality,
                            action="kept_prior",
                        )
                    )
        else:
            # 形状被可靠证据修正：旧 tentative 的语义是挂在错误形状上的，
            # 不继承；hint 仍在 pending 列表里，会在吸收阶段按新形状处理。
            new_state = (
                block.state
                if block.state in _ITEM_STATES
                else CELL_SILHOUETTE
            )
            new_quality = block.quality

        if new_state == CELL_QUALITY_SILHOUETTE and new_quality is None:
            new_state = CELL_SILHOUETTE
        chosen.state = new_state
        chosen.quality = new_quality

        for flag in block.flags:
            if flag in _EVIDENCE_FLAGS and flag not in chosen.flags:
                chosen.flags.append(flag)
        _add_flag(chosen, "tentative_corrected")

        # 记录修正事件
        events.append(
            _event(
                "tentative_corrected",
                round_no,
                item_id=chosen.item_id,
                block_id=block.block_id,
                exact_promotion=exact_promotion,
                from_pos=list(old_pos),
                from_shape=list(old_shape),
                to_pos=list(chosen.pos),
                to_shape=list(chosen.shape),
                from_state=old_state,
                to_state=chosen.state,
                from_quality=old_quality,
                to_quality=chosen.quality,
            )
        )

    def _apply_tentative(
        self,
        block: Block,
        cells: frozenset[tuple[int, int]],
        tentative: list[KnownItem],
        round_no: Optional[int],
        events: list[dict],
        unresolved: list[dict],
    ) -> None:
        """tentative 块：不能改 prior 形状，只能新建或保持。"""
        if tentative:
            exact = [
                item for item in tentative if _item_cells(item) == cells
            ]
            for item in exact:
                if round_no is not None:
                    item.last_round = round_no
            events.append(
                _event(
                    "kept_prior",
                    round_no,
                    block_id=block.block_id,
                    item_ids=[item.item_id for item in tentative],
                    block_state=block.state,
                    quality=block.quality,
                    exact=bool(exact),
                )
            )
            covered = set()
            for item in tentative:
                covered |= _item_cells(item)
            extra = set(cells) - covered
            if extra:
                unresolved.append(
                    {
                        "reason": "tentative_extra",
                        "round": round_no,
                        "block_id": block.block_id,
                        "cells": _cells_list(extra),
                        "bbox": _bbox_of_cells(extra),
                    }
                )
            return

        item = self._new_item(block, confirmed=False, round_no=round_no)
        self._items.append(item)
        events.append(
            _event(
                "new_tentative",
                round_no,
                item_id=item.item_id,
                block_id=block.block_id,
                bbox=list(block.bbox),
                state=item.state,
                quality=item.quality,
                flags=list(item.flags),
            )
        )

    def _apply_multi_hint(
        self,
        block: Block,
        cells: frozenset[tuple[int, int]],
        tentative: list[KnownItem],
        round_no: Optional[int],
        events: list[dict],
        unresolved: list[dict],
    ) -> None:
        """一块内含 ≥2 个不同 hint 格：按规则只能是 ≥2 件，不能确认成单件。"""
        events.append(
            _event(
                "multi_hint_conflict",
                round_no,
                block_id=block.block_id,
                bbox=list(block.bbox),
                block_state=block.state,
                item_ids=[item.item_id for item in tentative],
            )
        )
        if tentative:
            # 已有暂定块做标记，新块多出的部分待检查，整体不当真
            # 例如hint为(2,2),(2,5)，B为(2,2)-(2,5)覆盖两个hint，而已有的暂定块P为(2,2),(2,3)
            # 则coverd=(2,2)(2,3)，extra=(2,4),(2,5)
            for item in tentative:
                _add_flag(item, "multi_hint_conflict")
            covered = set()
            for item in tentative:
                covered |= _item_cells(item)
            extra = set(cells) - covered
            if extra:
                unresolved.append(
                    {
                        "reason": "multi_hint_extra",
                        "round": round_no,
                        "block_id": block.block_id,
                        "cells": _cells_list(extra),
                        "bbox": _bbox_of_cells(extra),
                    }
                )
            return

        # 若无暂定项，新建一个暂定项B，带multi_hint_conflict标记
        item = self._new_item(
            block,
            confirmed=False,
            round_no=round_no,
            extra_flags=("multi_hint_conflict",),
        )
        self._items.append(item)
        events.append(
            _event(
                "new_tentative",
                round_no,
                item_id=item.item_id,
                block_id=block.block_id,
                bbox=list(block.bbox),
                state=item.state,
                quality=item.quality,
                flags=list(item.flags),
            )
        )

    # ---------- 品质提示 ----------

    def _ingest_hints(
        self,
        round_hints: list[Block],
        round_no: Optional[int],
        events: list[dict],
    ) -> None:
        for block in sorted(round_hints, key=lambda b: (b.pos[1], b.pos[0])):
            existing = next(
                (hint for hint in self._hints if hint.pos == block.pos), None
            )
            if existing is None:
                self._hints.append(
                    QualityHint(
                        pos=block.pos,
                        quality=block.quality,
                        ambiguous_1x1="ambiguous_1x1" in block.flags,
                        first_round=round_no,
                        last_round=round_no,
                        flags=[
                            flag
                            for flag in block.flags
                            if flag in ("ambiguous_glow", "ambiguous_1x1")
                        ],
                    )
                )
                events.append(
                    _event(
                        "new_hint",
                        round_no,
                        pos=list(block.pos),
                        quality=block.quality,
                        ambiguous_1x1="ambiguous_1x1" in block.flags,
                    )
                )
                continue

            if round_no is not None:
                existing.last_round = round_no
            existing.ambiguous_1x1 = (
                existing.ambiguous_1x1 or "ambiguous_1x1" in block.flags
            )
            if existing.quality != block.quality:
                _add_hint_flag(existing, "quality_conflict")
                events.append(
                    _event(
                        "hint_quality_conflict",
                        round_no,
                        pos=list(block.pos),
                        prior=existing.quality,
                        observed=block.quality,
                        action="kept_prior",
                    )
                )

    def _absorb_hints(
        self, round_no: Optional[int], events: list[dict]
    ) -> None:
        # 同一件物品不应出现两个不同格子的 hint（规则 6.3：重复展示仍是
        # 最初那一格）。如果出现，优先保留形状，显式记冲突。
        for item in self._items:
            inside = [
                hint for hint in self._hints if _contains_cell(item, hint.pos)
            ]
            if len(inside) >= 2 and "multi_hint_conflict" not in item.flags:
                _add_flag(item, "multi_hint_conflict")
                events.append(
                    _event(
                        "multi_hint_in_item",
                        round_no,
                        item_id=item.item_id,
                        cells=[list(hint.pos) for hint in inside],
                        qualities=[hint.quality for hint in inside],
                    )
                )

        remaining: list[QualityHint] = []
        for hint in sorted(self._hints, key=lambda h: (h.pos[1], h.pos[0])):
            owners = [
                item
                for item in self._items
                if item.confirmed and _contains_cell(item, hint.pos)
            ]
            if owners:
                item = owners[0]
                absorbed = False
                if item.quality is None:
                    item.quality = hint.quality
                    if item.state == CELL_SILHOUETTE:
                        item.state = CELL_QUALITY_SILHOUETTE
                    absorbed = True
                elif item.quality == hint.quality:
                    absorbed = True
                else:
                    _add_flag(item, "quality_conflict")
                    events.append(
                        _event(
                            "quality_conflict",
                            round_no,
                            item_id=item.item_id,
                            pos=list(hint.pos),
                            prior=item.quality,
                            observed=hint.quality,
                            action="kept_prior",
                            source="hint",
                        )
                    )
                if absorbed:
                    events.append(
                        _event(
                            "hint_absorbed",
                            round_no,
                            item_id=item.item_id,
                            pos=list(hint.pos),
                            quality=hint.quality,
                            state=item.state,
                        )
                    )
                if round_no is not None:
                    item.last_round = round_no
                # hint 格落在 confirmed 内，无论是否吸收都从待定列表移除。
                continue

            tentative_owners = [
                item
                for item in self._items
                if not item.confirmed and _contains_cell(item, hint.pos)
            ]
            if tentative_owners:
                item = tentative_owners[0]
                if item.quality is not None and item.quality != hint.quality:
                    _add_flag(item, "quality_conflict")
                    events.append(
                        _event(
                            "hint_quality_conflict",
                            round_no,
                            item_id=item.item_id,
                            pos=list(hint.pos),
                            prior=item.quality,
                            observed=hint.quality,
                            action="kept_prior",
                        )
                    )
                # tentative 不吸收 hint；等形状确认后再吸收。
                remaining.append(hint)
                continue

            remaining.append(hint)

        self._hints = remaining

    # ---------- 构造状态 ----------

    def _merge_state(self, prior: str, observed: str) -> str:
        """状态只升级不降级。"""
        return (
            observed
            if _STATE_RANK.get(observed, 0) > _STATE_RANK.get(prior, 0)
            else prior
        )

    def _new_item(
        self,
        block: Block,
        confirmed: bool,
        round_no: Optional[int],
        extra_flags: tuple[str, ...] = (),
    ) -> KnownItem:
        state = block.state if block.state in _ITEM_STATES else CELL_SILHOUETTE
        quality = block.quality
        if state == CELL_QUALITY_SILHOUETTE and quality is None:
            state = CELL_SILHOUETTE
        item_id = f"i{self._next_id:03d}"
        self._next_id += 1
        flags = list(block.flags)
        for flag in extra_flags:
            if flag not in flags:
                flags.append(flag)
        return KnownItem(
            item_id=item_id,
            pos=block.pos,
            shape=block.shape,
            state=state,
            quality=quality,
            confirmed=confirmed,
            first_round=round_no,
            last_round=round_no,
            flags=flags,
        )

    def _build_state(
        self,
        perception: RoundPerception,
        round_no: Optional[int],
        events: list[dict],
        unresolved: list[dict],
    ) -> WarehouseState:
        cells = [[CELL_UNKNOWN] * COLS for _ in range(ROWS)]

        # tentative 先写、confirmed 后写；这样即使出现不应存在的重叠，
        # confirmed 的 claim 也优先。
        for item in sorted(
            self._items,
            key=lambda entry: (
                entry.confirmed,
                entry.pos[1],
                entry.pos[0],
                entry.item_id,
            ),
        ):
            c0, r0 = item.pos
            cols, rows = item.shape
            for row in range(r0, r0 + rows):
                if not 0 <= row < ROWS:
                    continue
                for col in range(c0, c0 + cols):
                    if 0 <= col < COLS:
                        cells[row][col] = item.state

        for hint in self._hints:
            col, row = hint.pos
            if 0 <= row < ROWS and 0 <= col < COLS and cells[row][col] == CELL_UNKNOWN:
                cells[row][col] = CELL_QUALITY_HINT

        items = [
            KnownItem.from_dict(item.to_dict())
            for item in sorted(
                self._items,
                key=lambda entry: (
                    entry.pos[1],
                    entry.pos[0],
                    entry.item_id,
                ),
            )
        ]
        hints = [
            QualityHint.from_dict(hint.to_dict())
            for hint in sorted(
                self._hints, key=lambda entry: (entry.pos[1], entry.pos[0])
            )
        ]
        return WarehouseState(
            round=round_no,
            cols=COLS,
            rows=ROWS,
            cells=cells,
            items=items,
            quality_hints=hints,
            pages=self._page_refs(perception),
            events=events,
            unresolved=unresolved,
            perception_version=PERCEPTION_VERSION,
            tracking_version=WAREHOUSE_TRACKING_VERSION,
        )

    @staticmethod
    def _page_refs(perception: RoundPerception) -> list[PageRef]:
        refs: list[PageRef] = []
        for page in range(3):
            rows = page_row_range(page)
            offset = (
                float(perception.offsets[page])
                if page < len(perception.offsets)
                else 0.0
            )
            available = (
                page < len(perception.pages)
                and perception.pages[page] is not None
            )
            refs.append(
                PageRef(
                    page=page,
                    offset=offset,
                    rows=(rows.start, rows.stop),
                    extra={"available": available},
                )
            )
        return refs


def _add_hint_flag(hint: QualityHint, flag: str) -> None:
    if flag not in hint.flags:
        hint.flags.append(flag)


__all__ = [
    "WarehouseTracker",
    "TIER_RELIABLE",
    "TIER_TENTATIVE",
    "TIER_HINT",
    "TIER_UNTRUSTED",
]
