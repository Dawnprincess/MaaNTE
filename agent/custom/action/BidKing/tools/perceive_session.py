#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""离线仓库感知 CLI（0b1b1 合并/预览；0b1b2 块级分类；0b1b3 跨轮状态）。

用法：

    .venv/Scripts/python.exe agent/custom/action/BidKing/tools/perceive_session.py \
        <会话目录> [--scale 0.5] [--include-settlement] [--blocks] [--state]

这是**调试入口**，不是独立的感知层：它把 BidKing/ 加到 sys.path 后调用
`sources.live.perceive.warehouse`（实时观察窗口/定盘预览用的同一份纯 CV 实现），
不会加载 MaaFramework。

加 `--blocks` 时对局内仓库做块级分割/分类，额外写入
`preview/r{n}_blocks.png` 和 `preview/r{n}_blocks.json`；结算画面不做 0b1b2
块分类。加 `--state` 时按 r1..rn 顺序跑跨轮融合，覆盖写 `warehouse.jsonl`
并输出 `preview/r{n}_state.png`；同时刷新 `preview/r{n}_blocks.png/.json`，
保证 raw blocks 与 state 来自同一次检测。结算帧不进入状态。

加 `--settlement` 时对结算三页做 0b1c1 整卡分割/图标抠图，输出
`preview/settlement_cards.png/json`、整卡/图标 contact sheet 和
`preview/settlement_cards/cXX_{card,icon}.png`（图标 PNG 带 alpha）。
0b1c2 起同一命令还会用 `data/items_icons.npz` 做图标匹配，在
`settlement_cards.json` 每张卡下写入 `match`（物品名/价格/置信度/候选），
顶层写入 `item_match` 汇总；低置信保持 `unresolved`，不猜测。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except Exception:
        pass

BIDKING_DIR = Path(__file__).resolve().parents[1]
if str(BIDKING_DIR) not in sys.path:
    sys.path.insert(0, str(BIDKING_DIR))

from sources.live.perceive.warehouse.session import (  # noqa: E402
    generate_session_previews,
    generate_settlement_cards,
    generate_warehouse_states,
)


def _parse_offsets(text: str | None) -> list[float] | None:
    if not text:
        return None
    values = [part.strip() for part in text.split(",") if part.strip()]
    if len(values) != 3:
        raise ValueError("--page-offsets 需要 3 个逗号分隔的数字")
    return [float(value) for value in values]


def perceive_session(
    session_dir: Path,
    preview_dir: Path,
    scale: float,
    include_settlement: bool = False,
    page_offsets: list[float] | None = None,
    blocks: bool = False,
    debug_edges: bool = False,
    state: bool = False,
    settlement: bool = False,
) -> int:
    if not session_dir.is_dir():
        print(f"会话目录不存在: {session_dir}")
        return 2

    # state 依赖同一轮检测；必须同时刷新 blocks，避免旧 blocks 与新 state
    # 混在一起做对照。
    if state:
        blocks = True
    if settlement:
        include_settlement = True

    results = generate_session_previews(
        session_dir,
        preview_dir=preview_dir,
        scale=scale,
        include_settlement=include_settlement,
        page_offsets=page_offsets,
        blocks=blocks,
        debug_edges=debug_edges,
    )
    tracked = []
    if state:
        tracked = generate_warehouse_states(
            session_dir,
            preview_dir=preview_dir,
            scale=scale,
            page_offsets=page_offsets,
            write=True,
        )
    settlement_result = None
    if settlement:
        settlement_result = generate_settlement_cards(
            session_dir,
            preview_dir=preview_dir,
            scale=scale,
            page_offsets=page_offsets,
        )
    if not results and not tracked and settlement_result is None:
        print("没有可处理的 warehouse/settlement 事件（0b1a 采集缺失？）")
        return 1

    for result in results:
        offsets_text = "/".join(f"{offset:.2f}" for offset in result.offsets)
        print(
            f"{result.label}: frames={result.frames}/3 "
            f"coverage={result.coverage} offsets={offsets_text} "
            f"-> {result.preview_path}"
        )
        if blocks:
            if result.is_settlement:
                print(f"{result.label}: settlement 不做 0b1b2 块分类（留 0b1c）")
            elif result.block_stats is not None:
                stats = result.block_stats
                print(
                    f"{result.label}: blocks={stats.get('block_count', 0)} "
                    f"states={stats.get('state_counts', {})} "
                    f"flags={stats.get('flag_counts', {})} "
                    f"unknown_cells={stats.get('unknown_cells')} "
                    f"filtered={stats.get('filtered_components', 0)} "
                    f"-> {result.block_path}"
                )

    for tracked_round in tracked:
        state = tracked_round.state
        confirmed = sum(1 for item in state.items if item.confirmed)
        tentative = len(state.items) - confirmed
        event_counts: dict[str, int] = {}
        for event in state.events:
            kind = str(event.get("kind", ""))
            event_counts[kind] = event_counts.get(kind, 0) + 1
        print(
            f"{tracked_round.label}: state items={len(state.items)} "
            f"(confirmed={confirmed}, tentative={tentative}) "
            f"hints={len(state.quality_hints)} "
            f"events={event_counts} unresolved={len(state.unresolved)} "
            f"-> {tracked_round.preview_path}"
        )

    if tracked:
        print(f"仓库状态已写入: {session_dir / 'warehouse.jsonl'}")

    if settlement_result is not None:
        if settlement_result.error:
            print(f"settlement: 失败 {settlement_result.error}")
        else:
            stats = settlement_result.stats
            match_summary = settlement_result.match_summary or {}
            match_error = match_summary.get("error")
            match_text = (
                f"match={settlement_result.item_matched}/{settlement_result.cards} "
                f"match_unresolved={settlement_result.item_unresolved}"
            )
            if match_error:
                match_text = f"match_error={match_error}"
            print(
                f"settlement: cards={settlement_result.cards} "
                f"cells={stats.get('cells')} "
                f"qualities={stats.get('quality_counts')} "
                f"unresolved={settlement_result.unresolved} "
                f"icons={stats.get('icon_modes')} "
                f"{match_text} "
                f"-> {settlement_result.preview_path}"
            )
            if settlement_result.contact_path:
                print(f"  card contact: {settlement_result.contact_path}")
            if settlement_result.icons_contact_path:
                print(f"  icon contact: {settlement_result.icons_contact_path}")

    print(
        f"\n完成: {len(results)} 个预览事件，{len(tracked)} 个跟踪回合，"
        f"预览目录: {preview_dir}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="离线合并 BidKing 仓库三页帧并生成预览/块分类"
    )
    parser.add_argument("session_dir", help="会话目录，例如 data/bidking/live/20261119_155726")
    parser.add_argument("--preview-dir", help="预览输出目录，默认 <会话>/preview")
    parser.add_argument("--scale", type=float, default=1.0, help="预览缩放比例，默认 1.0")
    parser.add_argument(
        "--include-settlement",
        action="store_true",
        help="同时合并结算画面三页，输出 preview/settlement_warehouse.png",
    )
    parser.add_argument(
        "--page-offsets",
        help="手动指定三页滚动行（逗号分隔，如 0,9.9,14.9）；默认从格子相位检测",
    )
    parser.add_argument(
        "--blocks",
        action="store_true",
        help="0b1b2：对局内仓库做块级分割/分类，输出 preview/r{n}_blocks.png/.json",
    )
    parser.add_argument(
        "--debug-edges",
        action="store_true",
        help="在块预览上画出判定为块边界的接缝线（隐含 --blocks）",
    )
    parser.add_argument(
        "--state",
        action="store_true",
        help="0b1b3：跨轮融合仓库状态，输出 warehouse.jsonl 与 preview/r{n}_state.png"
        "（隐含 --blocks，保证 raw blocks 与 state 同源同版本）",
    )
    parser.add_argument(
        "--settlement",
        action="store_true",
        help="0b1c1：结算整卡分割/图标抠图，输出 preview/settlement_cards.*"
        "（隐含 --include-settlement）",
    )
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="兼容旧参数；默认仍生成三页合并预览",
    )
    args = parser.parse_args(argv)

    session_dir = Path(args.session_dir)
    preview_dir = Path(args.preview_dir) if args.preview_dir else session_dir / "preview"
    try:
        page_offsets = _parse_offsets(args.page_offsets)
    except ValueError as exc:
        parser.error(str(exc))
    return perceive_session(
        session_dir,
        preview_dir,
        args.scale,
        args.include_settlement,
        page_offsets,
        blocks=args.blocks or args.debug_edges or args.state,
        debug_edges=args.debug_edges,
        state=args.state,
        settlement=args.settlement,
    )


if __name__ == "__main__":
    raise SystemExit(main())
