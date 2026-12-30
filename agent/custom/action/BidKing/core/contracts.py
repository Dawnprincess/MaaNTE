# -*- coding: utf-8 -*-
"""拍卖之王 —— 对局观测契约（核心层，零框架依赖）

本模块只描述「一局对局留下了什么」，不关心它来自实机、回放还是模拟器。
所有结构都能无损往返 JSON，便于落盘与回放。

可见性三分（见 openspec design D2）：

    公开 public   ：拍卖师情报、对手出价（天黑场为名次）
    私有 private  ：角色技能揭示的内容、仪器结果、点击轮廓查到的类型
    自身 self     ：自己的资产、上轮出价、本轮决策（是「已知」，不是「揭示」）

`Observation` 是 0a 之前快照的超集：前五个字段同名同义，
因此现有策略代码不需要改动。
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import Any, Optional

# 会话格式版本；新增字段时递增，读取方按已知字段解析并保留未知字段。
SCHEMA_VERSION = 1

# Event.source 的取值，仅作约定，不做强校验
SOURCE_INTEL = "intel"  # 拍卖师情报
SOURCE_SKILL = "skill"  # 角色技能
SOURCE_INSTRUMENT = "instrument"  # 仪器
SOURCE_DERIVED = "derived"  # 由操作派生（如点击轮廓查类型）


@dataclass
class Event:
    """一条证据：游戏在某一刻告诉了你什么。

    0a 只定义信封；具体 kind 与 data 字段在下一变更（感知提取）中确定。
    未知 kind 与未知字段原样保留，保证旧回放能读新数据。
    """

    kind: str
    data: dict[str, Any] = dc_field(default_factory=dict)
    source: str = SOURCE_INTEL

    def to_dict(self) -> dict:
        return {"kind": self.kind, "data": dict(self.data), "source": self.source}

    @classmethod
    def from_dict(cls, raw: dict) -> "Event":
        return cls(
            kind=str(raw.get("kind", "")),
            data=dict(raw.get("data") or {}),
            source=str(raw.get("source") or SOURCE_INTEL),
        )


@dataclass
class Observation:
    """一回合的观测。

    前五个字段沿用 0a 之前快照的含义；新增字段只增加信息，不改变旧语义。
    """

    # ---- 帧解析/界面读数（与 0a 前的快照一致）----
    round: Optional[int] = None
    valuation: Optional[int] = None
    balance: Optional[int] = None
    countdown: Optional[int] = None

    # ---- 自身记录 ----
    last_bid: Optional[int] = None

    # ---- 揭示（按可见性分开）----
    public_events: list[Event] = dc_field(default_factory=list)
    private_events: list[Event] = dc_field(default_factory=list)

    # ---- 对手出价；天黑场为 None，只留名次 ----
    public_bids: list[Optional[int]] = dc_field(default_factory=list)

    # ---- 本轮决策（实机写入；回放用于比对）----
    decision: Optional[int] = None

    # 未知字段原样保留（前向兼容）
    extra: dict[str, Any] = dc_field(default_factory=dict)

    def to_dict(self) -> dict:
        payload = {
            "round": self.round,
            "valuation": self.valuation,
            "balance": self.balance,
            "countdown": self.countdown,
            "last_bid": self.last_bid,
            "public_events": [e.to_dict() for e in self.public_events],
            "private_events": [e.to_dict() for e in self.private_events],
            "public_bids": list(self.public_bids),
            "decision": self.decision,
        }
        payload.update(self.extra)
        return payload

    @classmethod
    def from_dict(cls, raw: dict) -> "Observation":
        known = {
            "round",
            "valuation",
            "balance",
            "countdown",
            "last_bid",
            "public_events",
            "private_events",
            "public_bids",
            "decision",
        }
        extra = {k: v for k, v in raw.items() if k not in known}
        return cls(
            round=_opt_int(raw.get("round")),
            valuation=_opt_int(raw.get("valuation")),
            balance=_opt_int(raw.get("balance")),
            countdown=_opt_int(raw.get("countdown")),
            last_bid=_opt_int(raw.get("last_bid")),
            public_events=[Event.from_dict(e) for e in raw.get("public_events") or []],
            private_events=[Event.from_dict(e) for e in raw.get("private_events") or []],
            public_bids=[_opt_int(b) for b in raw.get("public_bids") or []],
            decision=_opt_int(raw.get("decision")),
            extra=extra,
        )


# ---- 仓库状态（0b1b3）----
# 与 Observation 的 SCHEMA_VERSION 分开：仓库状态是派生解释，不是原始观测。
WAREHOUSE_SCHEMA_VERSION = 1
WAREHOUSE_TRACKING_VERSION = "0b1b3.1"

# 仓库格子状态码（WarehouseState.cells 的取值）
CELL_UNKNOWN = "unknown"
CELL_SILHOUETTE = "silhouette"
CELL_QUALITY_HINT = "quality_hint"
CELL_QUALITY_SILHOUETTE = "quality_silhouette"
CELL_ITEM = "item"


@dataclass
class PageRef:
    """一页仓库帧在合并时的来源信息。"""

    page: int
    offset: float = 0.0  # 实际滚动到的绝对行（可为小数）
    rows: tuple[int, int] = (0, 0)  # 该页覆盖的绝对行 [start, end)
    frames: list[str] = dc_field(default_factory=list)
    extra: dict[str, Any] = dc_field(default_factory=dict)

    def to_dict(self) -> dict:
        payload = {
            "page": self.page,
            "offset": round(float(self.offset), 3),
            "rows": list(self.rows),
            "frames": list(self.frames),
        }
        payload.update(self.extra)
        return payload

    @classmethod
    def from_dict(cls, raw: dict) -> "PageRef":
        known = {"page", "offset", "rows", "frames"}
        rows = raw.get("rows") or (0, 0)
        return cls(
            page=int(raw.get("page", 0)),
            offset=float(raw.get("offset", 0.0) or 0.0),
            rows=(int(rows[0]), int(rows[1])),
            frames=[str(f) for f in raw.get("frames") or []],
            extra={k: v for k, v in raw.items() if k not in known},
        )


@dataclass
class QualityHint:
    """品质提示：品质已知、形状未知。

    `pos` 是 (列, 行)。一个 hint 只说明这一格属于某件物品；
    它不能当作 1×1 物品。`ambiguous_1x1` 表示连"这一格是否有形状"
    都处于流光灰区，等待后续证据。
    """

    pos: tuple[int, int]
    quality: str
    ambiguous_1x1: bool = False
    first_round: Optional[int] = None
    last_round: Optional[int] = None
    flags: list[str] = dc_field(default_factory=list)
    extra: dict[str, Any] = dc_field(default_factory=dict)

    def to_dict(self) -> dict:
        payload = {
            "pos": list(self.pos),
            "quality": self.quality,
            "ambiguous_1x1": self.ambiguous_1x1,
            "first_round": self.first_round,
            "last_round": self.last_round,
            "flags": list(self.flags),
        }
        payload.update(self.extra)
        return payload

    @classmethod
    def from_dict(cls, raw: dict) -> "QualityHint":
        known = {
            "pos",
            "quality",
            "ambiguous_1x1",
            "first_round",
            "last_round",
            "flags",
        }
        pos = raw.get("pos") or (0, 0)
        return cls(
            pos=(int(pos[0]), int(pos[1])),
            quality=str(raw.get("quality") or ""),
            ambiguous_1x1=bool(raw.get("ambiguous_1x1", False)),
            first_round=_opt_int(raw.get("first_round")),
            last_round=_opt_int(raw.get("last_round")),
            flags=[str(f) for f in raw.get("flags") or []],
            extra={k: v for k, v in raw.items() if k not in known},
        )


@dataclass
class KnownItem:
    """跨轮累计的已知物品（形状/位置/品质/是否揭示到具体物品）。

    `confirmed` 表示形状经过可靠证据确认；confirmed 的 pos/shape 整局不变。
    tentative 可以被后续可靠证据修正。`state` 只增不减：
    silhouette -> quality_silhouette -> item。
    """

    item_id: str
    pos: tuple[int, int]  # (列, 行)
    shape: tuple[int, int]  # (列数, 行数)
    state: str = CELL_SILHOUETTE
    quality: Optional[str] = None
    confirmed: bool = False
    first_round: Optional[int] = None
    last_round: Optional[int] = None
    flags: list[str] = dc_field(default_factory=list)
    extra: dict[str, Any] = dc_field(default_factory=dict)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """(r0, c0, r1, c1)，闭区间。"""
        c0, r0 = self.pos
        cols, rows = self.shape
        return r0, c0, r0 + rows - 1, c0 + cols - 1

    def to_dict(self) -> dict:
        payload = {
            "id": self.item_id,
            "pos": list(self.pos),
            "shape": list(self.shape),
            "state": self.state,
            "quality": self.quality,
            "confirmed": self.confirmed,
            "first_round": self.first_round,
            "last_round": self.last_round,
            "flags": list(self.flags),
        }
        payload.update(self.extra)
        return payload

    @classmethod
    def from_dict(cls, raw: dict) -> "KnownItem":
        known = {
            "id",
            "pos",
            "shape",
            "state",
            "quality",
            "confirmed",
            "first_round",
            "last_round",
            "flags",
        }
        pos = raw.get("pos") or (0, 0)
        shape = raw.get("shape") or (1, 1)
        return cls(
            item_id=str(raw.get("id") or ""),
            pos=(int(pos[0]), int(pos[1])),
            shape=(int(shape[0]), int(shape[1])),
            state=str(raw.get("state") or CELL_SILHOUETTE),
            quality=raw.get("quality"),
            confirmed=bool(raw.get("confirmed", False)),
            first_round=_opt_int(raw.get("first_round")),
            last_round=_opt_int(raw.get("last_round")),
            flags=[str(f) for f in raw.get("flags") or []],
            extra={k: v for k, v in raw.items() if k not in known},
        )


@dataclass
class WarehouseState:
    """一轮观察窗口结束时的仓库累计状态（不是原始单轮检测）。

    `cells` 是 10×25 的状态码矩阵；`items` 与 `quality_hints` 是同一份
    信息的结构化视图。`events`/`unresolved` 只描述本轮融合过程。
    """

    round: Optional[int] = None
    schema_version: int = WAREHOUSE_SCHEMA_VERSION
    cols: int = 10
    rows: int = 25
    cells: list[list[str]] = dc_field(
        default_factory=lambda: [[CELL_UNKNOWN] * 10 for _ in range(25)]
    )
    items: list[KnownItem] = dc_field(default_factory=list)
    quality_hints: list[QualityHint] = dc_field(default_factory=list)
    pages: list[PageRef] = dc_field(default_factory=list)
    events: list[dict[str, Any]] = dc_field(default_factory=list)
    unresolved: list[dict[str, Any]] = dc_field(default_factory=list)
    perception_version: str = ""
    tracking_version: str = WAREHOUSE_TRACKING_VERSION
    extra: dict[str, Any] = dc_field(default_factory=dict)

    def to_dict(self) -> dict:
        payload = {
            "round": self.round,
            "schema_version": self.schema_version,
            "cols": self.cols,
            "rows": self.rows,
            "cells": [list(row) for row in self.cells],
            "items": [item.to_dict() for item in self.items],
            "quality_hints": [hint.to_dict() for hint in self.quality_hints],
            "pages": [page.to_dict() for page in self.pages],
            "events": [dict(event) for event in self.events],
            "unresolved": [dict(entry) for entry in self.unresolved],
            "perception_version": self.perception_version,
            "tracking_version": self.tracking_version,
        }
        payload.update(self.extra)
        return payload

    @classmethod
    def from_dict(cls, raw: dict) -> "WarehouseState":
        known = {
            "round",
            "schema_version",
            "cols",
            "rows",
            "cells",
            "items",
            "quality_hints",
            "pages",
            "events",
            "unresolved",
            "perception_version",
            "tracking_version",
        }
        cols = int(raw.get("cols", 10))
        rows = int(raw.get("rows", 25))
        cells_raw = raw.get("cells")
        if cells_raw:
            cells = [[str(value) for value in row] for row in cells_raw]
        else:
            cells = [[CELL_UNKNOWN] * cols for _ in range(rows)]
        return cls(
            round=_opt_int(raw.get("round")),
            schema_version=int(raw.get("schema_version", WAREHOUSE_SCHEMA_VERSION)),
            cols=cols,
            rows=rows,
            cells=cells,
            items=[KnownItem.from_dict(item) for item in raw.get("items") or []],
            quality_hints=[
                QualityHint.from_dict(hint) for hint in raw.get("quality_hints") or []
            ],
            pages=[PageRef.from_dict(page) for page in raw.get("pages") or []],
            events=[dict(event) for event in raw.get("events") or []],
            unresolved=[dict(entry) for entry in raw.get("unresolved") or []],
            perception_version=str(raw.get("perception_version") or ""),
            tracking_version=str(
                raw.get("tracking_version") or WAREHOUSE_TRACKING_VERSION
            ),
            extra={k: v for k, v in raw.items() if k not in known},
        )


@dataclass
class DecisionContext:
    """一次决策的输入：界面观测 + 仓库累计状态。

    `observation` 保持稳定的界面/揭示契约；`warehouse` 承载跨轮融合后的
    `WarehouseState`（0b1b3 起）。原始单轮感知（RoundPerception）留在
    live 层，不作为核心契约；后续估值器消费 `warehouse`，策略再消费估值结果
    （value_belief 等以后新增的字段也放在这里）。
    """

    observation: Observation
    warehouse: Optional[WarehouseState] = None
    extra: dict[str, Any] = dc_field(default_factory=dict)


@dataclass(frozen=True)
class Item:
    """物品表 / 结算清单中的一件物品。"""

    name: str
    quality: str
    shape: tuple[int, int]
    price: int
    type: Optional[str] = None
    pos: Optional[tuple[int, int]] = None  # (列, 行)

    def to_dict(self) -> dict:
        data = {
            "name": self.name,
            "quality": self.quality,
            "shape": list(self.shape),
            "price": self.price,
        }
        if self.type is not None:
            data["type"] = self.type
        if self.pos is not None:
            data["pos"] = list(self.pos)
        return data

    @classmethod
    def from_dict(cls, raw: dict) -> "Item":
        shape = raw.get("shape") or (0, 0)
        pos = raw.get("pos")
        return cls(
            name=str(raw.get("name", "")),
            quality=str(raw.get("quality", "")),
            shape=(int(shape[0]), int(shape[1])),
            price=int(raw.get("price", 0)),
            type=raw.get("type"),
            pos=(int(pos[0]), int(pos[1])) if pos else None,
        )


@dataclass
class Settlement:
    """结算真值（上帝视角，不进入对局观测）。

    ``value`` 是界面「实际价值」（含场地加成），OCR 失败时允许为 None，
    不伪造 0；``price`` 是「最终成交价」；``profit`` 是「收益」；
    ``reward`` 是「奖励金获取」；``winner`` 是成交人昵称（流拍为 None）。
    ``outcome`` 取值 ``deal`` | ``unsold`` | ``unknown``。
    """

    value: Optional[int] = None
    items: list[Item] = dc_field(default_factory=list)
    outcome: str = "deal"  # deal | unsold | unknown
    price: Optional[int] = None
    winner: Optional[str] = None
    profit: Optional[int] = None
    reward: Optional[int] = None
    extra: dict[str, Any] = dc_field(default_factory=dict)

    def to_dict(self) -> dict:
        payload = {
            "value": self.value,
            "items": [i.to_dict() for i in self.items],
            "outcome": self.outcome,
            "price": self.price,
            "winner": self.winner,
            "profit": self.profit,
            "reward": self.reward,
        }
        payload.update(self.extra)
        return payload

    @classmethod
    def from_dict(cls, raw: dict) -> "Settlement":
        known = {
            "value",
            "items",
            "outcome",
            "price",
            "winner",
            "profit",
            "reward",
        }
        extra = {k: v for k, v in raw.items() if k not in known}
        winner = raw.get("winner")
        return cls(
            value=_opt_int(raw.get("value")),
            items=[Item.from_dict(i) for i in raw.get("items") or []],
            outcome=str(raw.get("outcome", "deal")),
            price=_opt_int(raw.get("price")),
            winner=str(winner) if winner not in (None, "") else None,
            profit=_opt_int(raw.get("profit")),
            reward=_opt_int(raw.get("reward")),
            extra=extra,
        )


@dataclass
class Meta:
    """一局对局的元数据。"""

    schema_version: int = SCHEMA_VERSION
    source: str = "live"  # live | sim
    venue: Optional[str] = None
    field: Optional[str] = None
    package_tendency: Optional[str] = None
    character: Optional[str] = None
    instruments: list[str] = dc_field(default_factory=list)
    strategy: Optional[str] = None
    strategy_param: dict[str, Any] = dc_field(default_factory=dict)
    started_at: Optional[str] = None
    resolution: Optional[list[int]] = None
    model_versions: dict[str, str] = dc_field(default_factory=dict)
    extra: dict[str, Any] = dc_field(default_factory=dict)

    def to_dict(self) -> dict:
        payload = {
            "schema_version": self.schema_version,
            "source": self.source,
            "venue": self.venue,
            "field": self.field,
            "package_tendency": self.package_tendency,
            "character": self.character,
            "instruments": list(self.instruments),
            "strategy": self.strategy,
            "strategy_param": dict(self.strategy_param),
            "started_at": self.started_at,
            "resolution": list(self.resolution) if self.resolution else None,
            "model_versions": dict(self.model_versions),
        }
        payload.update(self.extra)
        return payload

    @classmethod
    def from_dict(cls, raw: dict) -> "Meta":
        known = {
            "schema_version",
            "source",
            "venue",
            "field",
            "package_tendency",
            "character",
            "instruments",
            "strategy",
            "strategy_param",
            "started_at",
            "resolution",
            "model_versions",
        }
        extra = {k: v for k, v in raw.items() if k not in known}
        resolution = raw.get("resolution")
        return cls(
            schema_version=int(raw.get("schema_version", SCHEMA_VERSION)),
            source=str(raw.get("source", "live")),
            venue=raw.get("venue"),
            field=raw.get("field"),
            package_tendency=raw.get("package_tendency"),
            character=raw.get("character"),
            instruments=list(raw.get("instruments") or []),
            strategy=raw.get("strategy"),
            strategy_param=dict(raw.get("strategy_param") or {}),
            started_at=raw.get("started_at"),
            resolution=[int(x) for x in resolution] if resolution else None,
            model_versions=dict(raw.get("model_versions") or {}),
            extra=extra,
        )


@dataclass
class Session:
    """一局对局：元数据 + 逐轮观测 + 可选结算真值。"""

    meta: Meta
    rounds: list[Observation] = dc_field(default_factory=list)
    settlement: Optional[Settlement] = None
    extra: dict[str, Any] = dc_field(default_factory=dict)

    def to_dict(self) -> dict:
        payload = {
            "meta": self.meta.to_dict(),
            "rounds": [r.to_dict() for r in self.rounds],
            "settlement": self.settlement.to_dict() if self.settlement else None,
        }
        payload.update(self.extra)
        return payload

    @classmethod
    def from_dict(cls, raw: dict) -> "Session":
        known = {"meta", "rounds", "settlement"}
        extra = {k: v for k, v in raw.items() if k not in known}
        settlement = raw.get("settlement")
        return cls(
            meta=Meta.from_dict(raw.get("meta") or {}),
            rounds=[Observation.from_dict(r) for r in raw.get("rounds") or []],
            settlement=Settlement.from_dict(settlement) if settlement else None,
            extra=extra,
        )


def _opt_int(value: Any) -> Optional[int]:
    """把 JSON 中的数字安全转成 int；None/空串/非法值一律当 None。"""
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
