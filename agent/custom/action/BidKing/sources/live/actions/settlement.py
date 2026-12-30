# -*- coding: utf-8 -*-
"""拍卖之王 - 结算包裹三页采集、定盘预览与结算真值落盘。

结算画面在 `BidKingSkip` 点击跳过动画后出现；本动作负责：
  等结算区域稳定 → 滑条回顶 → 截三页 → 写入当前 session
  → 从整局已保存帧自动生成 preview/（合并图、块状态图、blocks JSON）
  → 结算整卡分割/图标匹配（0b1c1/0b1c2）
  → OCR 结算信息区（成交人/流拍、成交价、实际价值、收益、奖励金）
  → 组装并写 `settlement.json`（0b1c3）

不点击退出，退出由 Pipeline 的 `BidKingExit` 负责。
采集/预览/OCR/落盘任一步失败只写日志并正常返回，保证 88 秒倒计时内仍能退出。
"""

import time
import traceback

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from utils.logger import logger

from ....core.session import write_settlement
from ....core.settlement import build_settlement
from ..capture import recorder, timing
from ..capture.scrollbar import capture_live_pages
from ..layout import (
    SETTLEMENT_SCROLLBAR_TRACK,
    SETTLEMENT_THUMB_TOP,
    SETTLEMENT_VIEW,
)
from ..perceive.settlement import perceive_settlement_summary
from ..perceive.warehouse.session import (
    generate_session_previews,
    generate_settlement_cards,
    generate_warehouse_states,
)

# 结算画面稳定的判定参数
SETTLE_TIME = 0.3
SETTLE_TIMEOUT = 2.0


@AgentServer.custom_action("capture_settlement")
class CaptureSettlement(CustomAction):
    """跳过结算动画后截取三页完整包裹，然后交回 Pipeline 退出。"""

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        pages = None
        try:
            pages = self._capture(context)
        except Exception as exc:
            logger.error("❌ 结算采集异常（不影响退出）: %s", exc)
            logger.error("%s", traceback.format_exc())
        settlement_cards = None
        try:
            settlement_cards = self._generate_previews()
        except Exception as exc:
            logger.warning("⚠️ 定盘预览生成异常（不影响退出）: %s", exc)
            logger.debug("%s", traceback.format_exc())
        try:
            self._write_settlement(context, pages, settlement_cards)
        except Exception as exc:
            logger.warning("⚠️ 结算真值写入异常（不影响退出）: %s", exc)
            logger.debug("%s", traceback.format_exc())
        return CustomAction.RunResult(success=True)

    @staticmethod
    def _capture(context: Context):
        """等稳定后截三页并记录事件；返回三页帧（失败/无会话返回 None）。"""
        session_dir = recorder.session_dir()
        if session_dir is None:
            logger.warning("⚠️ 没有活动会话，跳过结算采集")
            return None

        controller = context.tasker.controller
        timing.wait_until_stable(
            controller,
            SETTLEMENT_VIEW,
            SETTLE_TIME,
            SETTLE_TIMEOUT,
            interval=0.1,
            should_stop=lambda: bool(context.tasker.stopping),
        )

        pages = capture_live_pages(
            controller,
            SETTLEMENT_SCROLLBAR_TRACK,
            SETTLEMENT_THUMB_TOP[3],
            should_stop=lambda: bool(context.tasker.stopping),
        )
        saved = sum(1 for page in pages if page is not None)
        if saved == 0:
            logger.warning("⚠️ 结算采集无可用帧，继续退出")
            return None

        recorder.record("settlement", pages, {"kind": "settlement"})
        logger.info("📸 结算包裹已采集 %d 页", saved)
        return pages

    @staticmethod
    def _generate_previews():
        """定盘后从已保存帧生成手动调试预览；返回结算卡识别结果。"""
        session_dir = recorder.session_dir()
        if session_dir is None:
            return None
        started = time.time()
        results = generate_session_previews(
            session_dir,
            include_settlement=True,
            blocks=True,
        )
        logger.info(
            "🖼️ 定盘预览已生成 %d 个（%.1fs）: %s",
            len(results),
            time.time() - started,
            session_dir / "preview",
        )

        # 用已保存帧离线重算整局仓库状态，覆盖实时追加的 warehouse.jsonl；
        # 这样即使实时写入失败，会话产物也是完整的。结算帧不参与。
        tracked = generate_warehouse_states(session_dir, write=True)
        logger.info(
            "🧭 定盘仓库状态已重算 %d 轮（%.1fs）",
            len(tracked),
            time.time() - started,
        )

        # 0b1c1：结算整卡分割与图标抠图。只是 QA/真值材料，失败不影响退出。
        started_cards = time.time()
        settlement = generate_settlement_cards(session_dir)
        if settlement is not None and not settlement.error:
            logger.info(
                "🃏 结算卡片已识别 %d 张（匹配 %d / 未决 %d，分割 unresolved %d，%.1fs）: %s",
                settlement.cards,
                settlement.item_matched,
                settlement.item_unresolved,
                settlement.unresolved,
                time.time() - started_cards,
                settlement.preview_path,
            )
        else:
            logger.warning(
                "⚠️ 结算卡片识别未完成: %s",
                settlement.error if settlement is not None else "缺少结算帧",
            )
        return settlement

    @staticmethod
    def _write_settlement(context: Context, pages, settlement_cards) -> None:
        """OCR 结算信息区 + 卡片匹配 -> settlement.json；失败不影响退出。"""
        session_dir = recorder.session_dir()
        if session_dir is None:
            logger.warning("⚠️ 没有活动会话，跳过结算真值写入")
            return
        frame = next((page for page in (pages or []) if page is not None), None)
        if frame is None:
            logger.warning("⚠️ 无结算帧，跳过结算真值写入")
            return

        summary = perceive_settlement_summary(context, frame)
        cards_payload = []
        match_summary = {}
        perception_version = ""
        stats = None
        card_error = None
        if settlement_cards is None:
            card_error = "缺少结算卡识别结果"
        else:
            cards_payload = settlement_cards.cards_payload
            match_summary = settlement_cards.match_summary or {}
            perception_version = settlement_cards.perception_version
            stats = settlement_cards.stats
            if settlement_cards.error:
                card_error = settlement_cards.error

        settlement = build_settlement(
            summary,
            cards_payload,
            match_summary=match_summary,
            perception_stats=stats,
            perception_version=perception_version,
            card_error=card_error,
        )
        if not write_settlement(session_dir, settlement):
            logger.warning("⚠️ 结算真值写入失败: %s", session_dir / "settlement.json")
            return
        flags = settlement.extra.get("flags") or []
        logger.info(
            "🧾 结算真值已保存: outcome=%s 成交人=%s 成交价=%s 实际价值=%s "
            "收益=%s 奖励金=%s 物品=%d 未决=%d flags=%s",
            settlement.outcome,
            settlement.winner,
            settlement.price,
            settlement.value,
            settlement.profit,
            settlement.reward,
            len(settlement.items),
            len(settlement.extra.get("unresolved_cards") or []),
            flags,
        )


__all__ = ["CaptureSettlement"]
