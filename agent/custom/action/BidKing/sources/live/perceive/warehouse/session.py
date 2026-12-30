# -*- coding: utf-8 -*-
"""已保存会话的感知、跨轮状态与预览生成（实时定盘/离线 QA 共用）。

输入是 `events.jsonl` + `frames/`，输出是 `<session>/preview/` 下的合并图、
块状态调试图、状态预览和 blocks JSON；0b1b3 起还会按 r1..rn 顺序跑
`WarehouseTracker`，覆盖写 `<session>/warehouse.jsonl`。

纯 cv2/numpy，不依赖 MaaFramework，也不改会话原始帧。结算帧只用于
`generate_session_previews` 的 QA，不进入跨轮仓库状态。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

try:  # 实机：custom.action.BidKing.sources.live.perceive.warehouse
    from .....core.contracts import WarehouseState
    from .....core.geometry import (
        SETTLEMENT_SCROLLBAR_TRACK,
        SETTLEMENT_THUMB_TOP,
        SETTLEMENT_VIEW,
        WAREHOUSE_SCROLLBAR_TRACK,
        WAREHOUSE_THUMB_TOP,
        WAREHOUSE_VIEW,
    )
    from .....core.session import write_warehouse_states
except ImportError:  # 离线：BidKing/ 在 sys.path 上，顶层包导入
    from core.contracts import WarehouseState
    from core.geometry import (
        SETTLEMENT_SCROLLBAR_TRACK,
        SETTLEMENT_THUMB_TOP,
        SETTLEMENT_VIEW,
        WAREHOUSE_SCROLLBAR_TRACK,
        WAREHOUSE_THUMB_TOP,
        WAREHOUSE_VIEW,
    )
    from core.session import write_warehouse_states

from .blocks import detect_blocks
from .frames import (
    build_canvas,
    detect_page_offsets,
    load_events,
    load_page_frames,
    page_coverage,
)
from .preview import (
    render_blocks_preview,
    render_preview,
    render_settlement_preview,
    render_state_preview,
    render_tile_sheet,
    save_preview,
)
from .item_match import get_default_matcher, summarize_matches
from .round import RoundPerception, perceive_round
from .settlement import (
    SETTLEMENT_PERCEPTION_VERSION,
    card_crop,
    detect_settlement_cards,
)
from .tracking import WarehouseTracker

_ROUND_RE = re.compile(r"r(\d+)_warehouse")


@dataclass
class PreviewResult:
    label: str
    is_settlement: bool
    preview_path: Path
    frames: int
    coverage: list[tuple[int, int, int]]
    offsets: list[float]
    block_path: Optional[Path] = None
    json_path: Optional[Path] = None
    block_stats: Optional[dict] = None


@dataclass
class TrackedRound:
    """一轮仓库跟踪结果：原始感知 + 融合状态 + 状态预览。"""

    label: str
    round_no: Optional[int]
    state: WarehouseState
    perception: RoundPerception
    preview_path: Optional[Path] = None


@dataclass
class SettlementResult:
    """结算卡片识别的落盘结果（0b1c1）。"""

    session: str
    cards: int = 0
    unresolved: int = 0
    offsets: list[float] = dc_field(default_factory=list)
    preview_path: Optional[Path] = None
    json_path: Optional[Path] = None
    contact_path: Optional[Path] = None
    icons_contact_path: Optional[Path] = None
    cards_dir: Optional[Path] = None
    stats: dict = dc_field(default_factory=dict)
    error: str = ""
    item_matched: int = 0
    item_unresolved: int = 0
    match_summary: dict = dc_field(default_factory=dict)
    # 0b1c3：整卡 dict（含 match，与 preview/settlement_cards.json 同形），
    # 供实时 capture_settlement 在内存里组装 settlement.json，不读盘。
    cards_payload: list[dict] = dc_field(default_factory=list)
    perception_version: str = ""


def _round_of(event: dict) -> Optional[int]:
    round_no = event.get("round")
    if isinstance(round_no, int):
        return round_no
    matched = _ROUND_RE.fullmatch(str(event.get("tag", "")))
    return int(matched.group(1)) if matched else None


def _label_of(event: dict) -> Optional[str]:
    round_no = _round_of(event)
    if round_no is not None:
        return f"r{round_no}"
    if str(event.get("tag", "")) == "settlement":
        return "settlement"
    return None


def _is_selected(event: dict, include_settlement: bool) -> bool:
    tag = str(event.get("tag", ""))
    if tag.endswith("_warehouse"):
        return True
    return include_settlement and tag == "settlement"


def _resize(image, scale: float):
    if scale == 1.0:
        return image
    return cv2.resize(
        image,
        (
            max(1, round(image.shape[1] * scale)),
            max(1, round(image.shape[0] * scale)),
        ),
        interpolation=cv2.INTER_AREA,
    )


def _warehouse_events(session_dir: Path) -> list[tuple[Optional[int], dict]]:
    """按回合顺序取 r{n}_warehouse 事件；结算帧永远不进入仓库状态。"""
    events = [
        event
        for event in load_events(session_dir)
        if str(event.get("tag", "")).endswith("_warehouse")
    ]
    ordered: list[tuple[Optional[int], int, dict]] = []
    for index, event in enumerate(events):
        ordered.append((_round_of(event), index, event))
    ordered.sort(key=lambda item: (item[0] is None, item[0] or 0, item[1]))
    return [(round_no, event) for round_no, _index, event in ordered]


def _perceive_for(
    pages: Sequence[Optional[object]],
    page_offsets: Sequence[float] | None,
) -> RoundPerception:
    if page_offsets is None:
        return perceive_round(pages)
    offsets = [float(value) for value in page_offsets]
    canvas = build_canvas(pages, view=WAREHOUSE_VIEW, page_offsets=offsets)
    return RoundPerception(
        pages=list(pages),
        offsets=offsets,
        canvas=canvas,
        detection=detect_blocks(canvas),
    )


def iter_tracked_rounds(
    session_dir: Path | str,
    page_offsets: Sequence[float] | None = None,
) -> list[TrackedRound]:
    """按 r1..rn 顺序跑同一个 tracker，返回每轮状态。

    只处理 `r{n}_warehouse`；缺失帧仍会产生一轮状态（prior 保持），
    并在 events 里记 `missing_frames`。
    """
    session_dir = Path(session_dir)
    if not session_dir.is_dir():
        return []

    tracker = WarehouseTracker()
    rounds: list[TrackedRound] = []
    for round_no, event in _warehouse_events(session_dir):
        label = _label_of(event) or "r_unknown"
        pages = load_page_frames(session_dir, event)
        perception = _perceive_for(pages, page_offsets)
        state = tracker.update(perception, round_no)
        if not any(page is not None for page in pages):
            state.events.append({"kind": "missing_frames", "round": round_no})
        rounds.append(
            TrackedRound(
                label=label,
                round_no=round_no,
                state=state,
                perception=perception,
            )
        )
    return rounds


def track_session(
    session_dir: Path | str,
    page_offsets: Sequence[float] | None = None,
) -> list[TrackedRound]:
    """对已保存会话重跑跨轮仓库跟踪（不写文件）。"""
    return iter_tracked_rounds(session_dir, page_offsets=page_offsets)


def generate_warehouse_states(
    session_dir: Path | str,
    preview_dir: Path | str | None = None,
    scale: float = 1.0,
    page_offsets: Sequence[float] | None = None,
    write: bool = True,
) -> list[TrackedRound]:
    """离线生成跨轮状态、状态预览与 warehouse.jsonl（覆盖写）。

    失败不抛异常；返回已处理的回合。结算帧不参与。
    """
    session_dir = Path(session_dir)
    rounds = iter_tracked_rounds(session_dir, page_offsets=page_offsets)
    if not rounds:
        return []

    preview_dir = (
        Path(preview_dir) if preview_dir is not None else session_dir / "preview"
    )
    preview_dir.mkdir(parents=True, exist_ok=True)

    for tracked in rounds:
        image = _resize(
            render_state_preview(tracked.perception.canvas, tracked.state),
            scale,
        )
        path = preview_dir / f"{tracked.label}_state.png"
        if save_preview(path, image):
            tracked.preview_path = path

    if write:
        write_warehouse_states(
            session_dir, [tracked.state for tracked in rounds]
        )
    return rounds


def generate_session_previews(
    session_dir: Path | str,
    preview_dir: Path | str | None = None,
    scale: float = 1.0,
    include_settlement: bool = False,
    page_offsets: Sequence[float] | None = None,
    blocks: bool = False,
    debug_edges: bool = False,
) -> list[PreviewResult]:
    """读取一个会话，生成合并图/块状态图/JSON；返回每个事件的生成结果。

    失败的事件跳过，不抛异常；调用方（实机定盘/CLI）只应根据返回列表判断是否
    有产物。不写 `warehouse.jsonl`。
    """
    session_dir = Path(session_dir)
    if not session_dir.is_dir():
        return []
    events = [
        event
        for event in load_events(session_dir)
        if _is_selected(event, include_settlement)
    ]
    if not events:
        return []

    preview_dir = (
        Path(preview_dir) if preview_dir is not None else session_dir / "preview"
    )
    preview_dir.mkdir(parents=True, exist_ok=True)

    results: list[PreviewResult] = []
    for event in events:
        label = _label_of(event)
        frames = event.get("frames") or []
        if label is None or len(frames) != 3:
            continue

        settlement = str(event.get("tag", "")) == "settlement"
        view = SETTLEMENT_VIEW if settlement else WAREHOUSE_VIEW
        track = (
            SETTLEMENT_SCROLLBAR_TRACK if settlement else WAREHOUSE_SCROLLBAR_TRACK
        )
        thumb_h = SETTLEMENT_THUMB_TOP[3] if settlement else WAREHOUSE_THUMB_TOP[3]

        pages = load_page_frames(session_dir, event)
        offsets = (
            list(page_offsets)
            if page_offsets is not None
            else detect_page_offsets(pages, view, track, thumb_h)
        )
        canvas = build_canvas(pages, view=view, page_offsets=offsets)
        preview = _resize(render_preview(canvas, view=view, page_offsets=offsets), scale)
        preview_path = preview_dir / f"{label}_warehouse.png"
        if not save_preview(preview_path, preview):
            continue

        result = PreviewResult(
            label=label,
            is_settlement=settlement,
            preview_path=preview_path,
            frames=sum(page is not None for page in pages),
            coverage=page_coverage(pages),
            offsets=offsets,
        )

        if blocks and not settlement:
            detection = detect_blocks(canvas)
            block_preview = _resize(
                render_blocks_preview(
                    canvas,
                    detection,
                    debug_edges=debug_edges,
                    page_offsets=offsets,
                ),
                scale,
            )
            block_path = preview_dir / f"{label}_blocks.png"
            if save_preview(block_path, block_preview):
                result.block_path = block_path
            json_path = preview_dir / f"{label}_blocks.json"
            try:
                json_path.write_text(
                    json.dumps(detection.to_dict(), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                result.json_path = json_path
            except OSError:
                pass
            result.block_stats = detection.stats

        results.append(result)

    return results


def _settlement_event(session_dir: Path) -> Optional[dict]:
    events = [
        event
        for event in load_events(session_dir)
        if str(event.get("tag", "")) == "settlement"
    ]
    return events[-1] if events else None


def _icon_png(icon) -> Optional[np.ndarray]:
    if icon is None or icon.image is None or icon.image.size == 0:
        return None
    image = icon.image
    if image.ndim != 3:
        return None
    bgra = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    if icon.alpha is not None and icon.alpha.size:
        alpha = icon.alpha
        if alpha.shape[:2] != bgra.shape[:2]:
            alpha = cv2.resize(
                alpha,
                (bgra.shape[1], bgra.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        bgra[:, :, 3] = alpha
    else:
        bgra[:, :, 3] = 255
    return bgra


def generate_settlement_cards(
    session_dir: Path | str,
    preview_dir: Path | str | None = None,
    scale: float = 1.0,
    page_offsets: Sequence[float] | None = None,
) -> Optional[SettlementResult]:
    """结算三页 -> 整卡分割 -> preview/settlement_cards.* 与逐卡 crop。

    输出（`preview_dir` 默认 `<session>/preview`）：

        settlement_cards.png           QA 叠加图（2× 渲染后再按 scale 缩放）
        settlement_cards.json          卡片、图标、unresolved、统计；
                                       0b1c2 起每卡含 ``match``（名称/价格/
                                       置信度/候选），顶层含 ``item_match`` 汇总
        settlement_cards_contact.png   整卡 contact sheet
        settlement_icons_contact.png   图标 contact sheet（alpha 合成）
        settlement_cards/cXX_card.png  整卡 crop
        settlement_cards/cXX_icon.png  图标 crop（BGRA，alpha 在 A 通道）

    失败不抛异常，返回带 ``error`` 的结果；没有 settlement 事件时返回 None。
    图标匹配失败也不影响分割产物落盘。
    """
    session_dir = Path(session_dir)
    if not session_dir.is_dir():
        return None
    event = _settlement_event(session_dir)
    if event is None:
        return None

    result = SettlementResult(session=session_dir.name)
    try:
        pages = load_page_frames(session_dir, event)
        if page_offsets is not None:
            offsets = [float(value) for value in page_offsets]
        else:
            offsets = detect_page_offsets(
                pages,
                SETTLEMENT_VIEW,
                SETTLEMENT_SCROLLBAR_TRACK,
                SETTLEMENT_THUMB_TOP[3],
            )
        canvas = build_canvas(pages, view=SETTLEMENT_VIEW, page_offsets=offsets)
        detection = detect_settlement_cards(canvas)
    except Exception as exc:  # noqa: BLE001 - 定盘/CLI 不应因识别失败中断
        result.error = f"{type(exc).__name__}: {exc}"
        return result

    result.cards = len(detection.cards)
    result.unresolved = len(detection.unresolved)
    result.offsets = offsets
    result.stats = detection.stats
    result.perception_version = SETTLEMENT_PERCEPTION_VERSION

    preview_dir = (
        Path(preview_dir) if preview_dir is not None else session_dir / "preview"
    )
    try:
        preview_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        result.error = f"preview dir: {exc}"
        return result

    overlay = _resize(render_settlement_preview(canvas, detection), scale)
    preview_path = preview_dir / "settlement_cards.png"
    if save_preview(preview_path, overlay):
        result.preview_path = preview_path

    cards_dir = preview_dir / "settlement_cards"
    result.cards_dir = cards_dir
    card_tiles: list[tuple[Optional[np.ndarray], str]] = []
    icon_tiles: list[tuple[Optional[np.ndarray], str]] = []
    card_paths: dict[str, str] = {}
    icon_paths: dict[str, str] = {}
    for card in detection.cards:
        card_img = card_crop(canvas, card)
        card_path = cards_dir / f"{card.card_id}_card.png"
        if save_preview(card_path, card_img):
            card_paths[card.card_id] = card_path
        card_tiles.append(
            (
                card_img,
                f"{card.card_id} {card.quality} {card.shape[0]}x{card.shape[1]}",
            )
        )

        icon = card.icon
        icon_png = _icon_png(icon)
        icon_path = cards_dir / f"{card.card_id}_icon.png"
        if icon_png is not None and save_preview(icon_path, icon_png):
            icon_paths[card.card_id] = icon_path
            icon_tiles.append((icon_png, f"{card.card_id} icon {icon.mode}"))
        else:
            icon_tiles.append((card_img, f"{card.card_id} icon none"))

    payload = detection.to_dict()
    payload.update(
        {
            "session": session_dir.name,
            "frames": event.get("frames") or [],
            "offsets": [round(float(value), 3) for value in offsets],
        }
    )
    for card_dict in payload.get("cards", []):
        card_id = card_dict.get("id", "")
        card_path = card_paths.get(card_id)
        if card_path is not None:
            card_dict["card_path"] = card_path.relative_to(preview_dir).as_posix()
        icon_path = icon_paths.get(card_id)
        if icon_path is not None:
            card_dict.setdefault("icon", {})["icon_path"] = icon_path.relative_to(
                preview_dir
            ).as_posix()
    # 0b1c2：图标匹配（失败不影响分割产物落盘）。
    try:
        matches = get_default_matcher().match_cards(detection.cards)
        summary = summarize_matches(matches)
        for card_dict, match in zip(payload.get("cards", []), matches):
            card_dict["match"] = match.to_dict()
        payload["item_match"] = summary
        result.item_matched = summary["matched"]
        result.item_unresolved = summary["unresolved"]
        result.match_summary = summary
    except Exception as exc:  # noqa: BLE001 - 匹配失败保留分割结果供复核
        payload["item_match"] = {
            "version": "",
            "error": f"{type(exc).__name__}: {exc}",
        }

    result.cards_payload = list(payload.get("cards") or [])
    json_path = preview_dir / "settlement_cards.json"
    try:
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        result.json_path = json_path
    except OSError as exc:
        result.error = f"json: {exc}"

    cards_contact = preview_dir / "settlement_cards_contact.png"
    if save_preview(
        cards_contact,
        render_tile_sheet(f"{session_dir.name} cards ({len(card_tiles)})", card_tiles),
    ):
        result.contact_path = cards_contact
    icons_contact = preview_dir / "settlement_icons_contact.png"
    if save_preview(
        icons_contact,
        render_tile_sheet(f"{session_dir.name} icons ({len(icon_tiles)})", icon_tiles),
    ):
        result.icons_contact_path = icons_contact

    return result


__all__ = [
    "PreviewResult",
    "TrackedRound",
    "SettlementResult",
    "generate_session_previews",
    "generate_settlement_cards",
    "iter_tracked_rounds",
    "track_session",
    "generate_warehouse_states",
]
