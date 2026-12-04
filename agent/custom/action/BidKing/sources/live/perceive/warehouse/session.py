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
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2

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
    render_state_preview,
    save_preview,
)
from .round import RoundPerception, perceive_round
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


__all__ = [
    "PreviewResult",
    "TrackedRound",
    "generate_session_previews",
    "iter_tracked_rounds",
    "track_session",
    "generate_warehouse_states",
]
