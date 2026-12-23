# -*- coding: utf-8 -*-
"""局内仓库的纯感知库（0b1b1–0b1b3）。

本子包不依赖 MaaFramework / utils，只依赖 cv2/numpy、`core.geometry` 与
`core.contracts`；实时感知（observe_round）、跨轮融合（tracking）、
定盘预览（capture_settlement）、离线 CLI 与 pytest 共用同一份实现。
包导入本身必须保持框架无关，分层守卫会检查。
"""

from .blocks import (
    PERCEPTION_VERSION,
    Block,
    BlockDetection,
    EdgeScore,
    detect_blocks,
)
from .frames import (
    build_canvas,
    crop_view,
    detect_page_offsets,
    find_thumb_center,
    load_events,
    load_page_frames,
)
from .palette import PALETTE_VERSION, classify_bgr
from .item_match import (
    ITEM_MATCH_VERSION,
    ItemMatch,
    ItemMatcher,
    MatchCandidate,
    match_settlement_cards,
    summarize_matches,
)
from .preview import (
    render_blocks_preview,
    render_preview,
    render_settlement_preview,
    render_state_preview,
    render_tile_sheet,
    save_preview,
)
from .round import RoundPerception, perceive_round
from .session import (
    PreviewResult,
    SettlementResult,
    TrackedRound,
    generate_session_previews,
    generate_settlement_cards,
    generate_warehouse_states,
    iter_tracked_rounds,
    track_session,
)
from .settlement import (
    SETTLEMENT_PERCEPTION_VERSION,
    IconCrop,
    SettlementCard,
    SettlementDetection,
    SettlementPerception,
    detect_settlement_cards,
    perceive_settlement,
)
from .tracking import WarehouseTracker

__all__ = [
    "PERCEPTION_VERSION",
    "PALETTE_VERSION",
    "SETTLEMENT_PERCEPTION_VERSION",
    "ITEM_MATCH_VERSION",
    "ItemMatch",
    "ItemMatcher",
    "MatchCandidate",
    "match_settlement_cards",
    "summarize_matches",
    "Block",
    "BlockDetection",
    "EdgeScore",
    "IconCrop",
    "RoundPerception",
    "PreviewResult",
    "SettlementCard",
    "SettlementDetection",
    "SettlementPerception",
    "SettlementResult",
    "TrackedRound",
    "WarehouseTracker",
    "build_canvas",
    "classify_bgr",
    "crop_view",
    "detect_blocks",
    "detect_page_offsets",
    "detect_settlement_cards",
    "find_thumb_center",
    "generate_session_previews",
    "generate_settlement_cards",
    "generate_warehouse_states",
    "iter_tracked_rounds",
    "load_events",
    "load_page_frames",
    "perceive_round",
    "perceive_settlement",
    "render_blocks_preview",
    "render_preview",
    "render_settlement_preview",
    "render_state_preview",
    "render_tile_sheet",
    "save_preview",
    "track_session",
]
