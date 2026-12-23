# -*- coding: utf-8 -*-
"""拍卖之王 - 藏品图鉴自动更新（0b1c3）。

由独立任务 ``BidKingCodexUpdate`` 入口触发（``enabled=true``）。

动作流程：打开图鉴 -> 逐个点击六个类型筛选（每次先清空筛选自动回顶）
-> 捕获首屏与滚轮翻页后的完整卡片 -> OCR 名称/价格 -> 解析品质/形状/图标
-> 与当前生效的旧库合并 -> 写出用户库到 ``<root>/data/bidking/`` 并重置
匹配器缓存。前端只通过 ``PrintT`` 显示摘要与审核入口，详细差异写入
``data/bidking/codex_last_update.json`` 与审核页。

失败时不覆盖旧库；前置节点由 Pipeline ``on_error`` 继续对局。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction
from maa.pipeline import JRecognitionType, JTemplateMatch

from .....Common.utils import click_rect, get_image, load_params
from utils.i18n import T
from utils.maafocus import PrintT
from utils.logger import logger

from ....core.catalog import Catalog
from ....core.library_paths import (
    find_app_root,
    resolve_library_paths,
    user_library_paths,
)
from ..capture import timing
from ..perceive import codex
from ..perceive.codex import (
    CODEX_CLOSE_CENTER,
    CODEX_DRAG_END,
    CODEX_DRAG_HOLD_SECONDS,
    CODEX_DRAG_START,
    CODEX_DRAG_STEP_DELAY,
    CODEX_DRAG_STEPS,
    CODEX_LIST_STABLE_ROI,
    CODEX_SCROLL_POINT,
    CODEX_TYPE_BUTTONS,
    CODEX_TYPE_ORDER,
    MAX_PAGES_PER_TYPE,
    CodexCard,
)
from ..perceive.warehouse.item_match import reset_default_matcher
from ..utils import ocr_text

CODEX_CLEAR_TEMPLATE = "BidKing/codex_clear.png"
CODEX_BUTTON_TEMPLATE = "BidKing/codex_button.png"
CODEX_CLEAR_SEARCH_ROI = (390, 570, 225, 80)
CODEX_BUTTON_SEARCH_ROI = (0, 0, 1280, 720)
CODEX_CLEAR_THRESHOLD = 0.80
CODEX_BUTTON_THRESHOLD = 0.82

PANEL_OPEN_TIMEOUT = 4.0
CLOSE_TIMEOUT = 3.5
POST_CLICK_WAIT = 0.45
SCROLL_POST_WAIT = 0.35
STABLE_SETTLE = 0.30
STABLE_TIMEOUT = 2.5
SCROLL_STABLE_TIMEOUT = 3.0
MAX_VALID_RATIO_MIN = 0.70
OCR_UPSCALE = 2.0


class _CodexError(Exception):
    """带 i18n key 的预期失败，避免把细节硬编码在流水线里。"""

    def __init__(self, key: str, *args) -> None:
        self.key = key
        self.args = args
        super().__init__(T(key, *args))


class _CodexCancelled(Exception):
    """任务被用户停止。"""


def _stopping(context: Context) -> bool:
    try:
        return bool(context.tasker.stopping)
    except Exception:
        return False


def _ocr_upscaled(
    context: Context,
    frame,
    roi,
    scale: float = OCR_UPSCALE,
    grayscale: bool = False,
):
    """裁剪 ROI 并放大后 OCR；失败时回退原图 ROI。

    离线验证中，2× 放大的卡片名称/价格 ROI 能修正小字号下少字、漏位、
    括号误判等问题（尤其是白色卡短价格）。
    """
    x, y, w, h = [int(v) for v in roi]
    height, width = frame.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    if x2 <= x1 or y2 <= y1:
        return ocr_text(context, frame, roi)
    crop = frame[y1:y2, x1:x2]
    if grayscale:
        crop = cv2.cvtColor(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if scale and scale != 1.0:
        up = cv2.resize(
            crop,
            (max(1, int(round(crop.shape[1] * scale))), max(1, int(round(crop.shape[0] * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )
        text = ocr_text(context, up, (0, 0, up.shape[1], up.shape[0]))
        if text:
            return text
    return ocr_text(context, frame, roi)



def _ocr_card_fields(context: Context, frame, card, baseline_prices: dict) -> None:
    """OCR 单张卡片的名称与价格；价格有疑点时多尺度复核。

    旧库已有价格且主识别一致时只做 1 次价格 OCR；否则再用 3× 彩色与
    2× 灰度各识别一次，至少两次一致才采用，避免单次识别只读出部分数字。
    """
    raw_name = _ocr_upscaled(context, frame, codex.name_roi(card.bbox))
    card.raw_name_text = raw_name
    card.name = codex.clean_name_text(raw_name)
    if card.name is None:
        card.price = None
        card.price_candidates = []
        return
    price_roi = codex.price_roi(card.bbox)
    primary_text = _ocr_upscaled(context, frame, price_roi, scale=OCR_UPSCALE)
    card.raw_price_text = primary_text
    primary = codex.parse_codex_price(primary_text)
    key = (card.shape, card.quality, card.name)
    expected = baseline_prices.get(key)
    if primary is not None and expected is not None and primary == expected:
        card.price = primary
        card.price_candidates = [primary_text or ""]
        return
    variants = [
        primary_text or "",
        _ocr_upscaled(context, frame, price_roi, scale=3.0) or "",
        _ocr_upscaled(
            context, frame, price_roi, scale=2.0, grayscale=True
        )
        or "",
    ]
    card.price_candidates = variants
    card.price = codex.select_majority_price(variants, expected=expected)


def _grab(controller):
    image = get_image(controller)
    if image is None or getattr(image, "size", 0) == 0:
        raise _CodexError("bidking.codex.err_screenshot")
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _match_template(
    context: Context,
    frame,
    template: str,
    roi: tuple[int, int, int, int],
    threshold: float,
) -> tuple[int, int, int, int] | None:
    result = context.run_recognition_direct(
        JRecognitionType.TemplateMatch,
        JTemplateMatch(
            template=[template],
            roi=tuple(int(v) for v in roi),
            threshold=[threshold],
        ),
        frame,
    )
    if result is None or not getattr(result, "hit", False):
        return None
    best = getattr(result, "best_result", None)
    box = getattr(best, "box", None) if best is not None else None
    if box is None or len(box) != 4:
        return None
    return tuple(int(v) for v in box)


def _panel_box(
    context: Context, frame
) -> tuple[int, int, int, int] | None:
    return _match_template(
        context,
        frame,
        CODEX_CLEAR_TEMPLATE,
        CODEX_CLEAR_SEARCH_ROI,
        CODEX_CLEAR_THRESHOLD,
    )


def _click_point(controller, x: float, y: float) -> None:
    controller.post_touch_move(int(x), int(y)).wait()
    time.sleep(0.03)
    controller.post_touch_down(int(x), int(y)).wait()
    time.sleep(0.03)
    controller.post_touch_up().wait()


def _move_pointer(controller, x: float, y: float) -> None:
    controller.post_touch_move(int(x), int(y)).wait()
    time.sleep(0.04)


@AgentServer.custom_action("codex_update")
class CodexUpdate(CustomAction):
    """扫描藏品图鉴，重建并保存用户物品图标库。"""

    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        params = load_params(getattr(argv, "custom_action_param", None))
        if not bool(params.get("enabled", False)):
            logger.debug("📖 图鉴更新未启用，跳过前置节点")
            return CustomAction.RunResult(success=True)
        open_review = bool(params.get("open_review", False))
        try:
            self._update(context, open_review=open_review)
            return CustomAction.RunResult(success=True)
        except _CodexCancelled:
            logger.info("⏹️ 图鉴更新被任务停止信号中断")
            return CustomAction.RunResult(success=False)
        except _CodexError as exc:
            logger.error("❌ 图鉴更新失败: %s", exc)
            PrintT(context, "bidking.codex.failed", str(exc))
            return CustomAction.RunResult(success=False)
        except Exception as exc:  # noqa: BLE001 - 不让更新异常中断前置/独立流程
            logger.error("❌ 图鉴更新异常: %s", exc)
            logger.error("%s", traceback.format_exc())
            PrintT(context, "bidking.codex.failed", str(exc))
            return CustomAction.RunResult(success=False)

    # ------------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------------

    def _update(self, context: Context, open_review: bool = False) -> None:
        started = time.time()
        controller = context.tasker.controller
        PrintT(context, "bidking.codex.started", len(CODEX_TYPE_ORDER))
        try:
            csv_path, _icon_path, _source = resolve_library_paths()
            baseline_prices = {
                (item.shape, item.quality, item.name): item.price
                for item in Catalog.load(csv_path).items
            }
            self._open_codex(context, controller)
            scanned: list[CodexCard] = []
            issues: list[str] = []
            type_counts: dict[str, int] = {}
            for item_type in CODEX_TYPE_ORDER:
                if _stopping(context):
                    raise _CodexCancelled
                cards = self._scan_type(
                    context, controller, item_type, issues, baseline_prices
                )
                type_counts[item_type] = len(cards)
                scanned.extend(cards)
                logger.info("📖 图鉴扫描 %s：%d 件", item_type, len(cards))
            if _stopping(context):
                raise _CodexCancelled
            self._close_codex(context, controller, raise_on_fail=True)
            self._merge_and_write(
                context, scanned, issues, type_counts, started, open_review=open_review
            )
        finally:
            # 任何失败路径都要尽量把图鉴面板关掉，避免挡在大厅/对局前面
            try:
                self._close_codex(context, controller, raise_on_fail=False)
            except Exception as exc:  # noqa: BLE001
                logger.debug("关闭图鉴兜底失败: %s", exc)

    # ------------------------------------------------------------------
    # 图鉴开关
    # ------------------------------------------------------------------

    def _open_codex(self, context: Context, controller) -> None:
        frame = _grab(controller)
        if _panel_box(context, frame) is not None:
            logger.info("📖 藏品图鉴已打开，直接开始扫描")
            return
        box = _match_template(
            context,
            frame,
            CODEX_BUTTON_TEMPLATE,
            CODEX_BUTTON_SEARCH_ROI,
            CODEX_BUTTON_THRESHOLD,
        )
        if box is None:
            raise _CodexError("bidking.codex.err_open_button")
        logger.info("📖 点击藏品图鉴入口: %s", box)
        click_rect(controller, box, delay=0.05)
        deadline = time.monotonic() + PANEL_OPEN_TIMEOUT
        while time.monotonic() < deadline:
            if _stopping(context):
                raise _CodexCancelled
            time.sleep(0.15)
            frame = _grab(controller)
            if _panel_box(context, frame) is not None:
                time.sleep(0.15)
                timing.wait_until_stable(
                    controller,
                    CODEX_LIST_STABLE_ROI,
                    0.25,
                    2.0,
                    interval=0.1,
                    should_stop=lambda: _stopping(context),
                )
                return
        raise _CodexError("bidking.codex.err_open_timeout")

    def _close_codex(
        self, context: Context, controller, raise_on_fail: bool
    ) -> bool:
        frame = _grab(controller)
        if _panel_box(context, frame) is None:
            return True
        _click_point(controller, *CODEX_CLOSE_CENTER)
        deadline = time.monotonic() + CLOSE_TIMEOUT
        while time.monotonic() < deadline:
            if _stopping(context) and not raise_on_fail:
                break
            time.sleep(0.12)
            frame = _grab(controller)
            if _panel_box(context, frame) is None:
                time.sleep(0.1)
                return True
        if raise_on_fail:
            raise _CodexError("bidking.codex.err_close_failed")
        logger.warning("⚠️ 关闭藏品图鉴后仍检测到面板")
        return False

    # ------------------------------------------------------------------
    # 类型扫描与滚轮翻页
    # ------------------------------------------------------------------

    def _wait_settle(
        self,
        context: Context,
        controller,
        pre_sleep: float = POST_CLICK_WAIT,
        timeout: float = STABLE_TIMEOUT,
    ) -> None:
        if pre_sleep > 0:
            time.sleep(pre_sleep)
        timing.wait_until_stable(
            controller,
            CODEX_LIST_STABLE_ROI,
            STABLE_SETTLE,
            timeout,
            interval=0.1,
            should_stop=lambda: _stopping(context),
        )

    def _drag_scroll(self, context: Context, controller) -> None:
        """用触摸/鼠标拖拽向上滑动列表（Maa Win32 Seize 的滚轮输入本游戏不响应）。"""
        x0, y0 = CODEX_DRAG_START
        _x1, y1 = CODEX_DRAG_END
        controller.post_touch_move(x0, y0).wait()
        time.sleep(0.04)
        controller.post_touch_down(x0, y0).wait()
        try:
            for index in range(1, CODEX_DRAG_STEPS + 1):
                if _stopping(context):
                    raise _CodexCancelled
                y = int(round(y0 + (y1 - y0) * index / CODEX_DRAG_STEPS))
                controller.post_touch_move(x0, y).wait()
                time.sleep(CODEX_DRAG_STEP_DELAY)
            # 松手前短暂停留，避免触发惯性滑动跳过整行
            time.sleep(CODEX_DRAG_HOLD_SECONDS)
        finally:
            controller.post_touch_up().wait()
        # 指针停回列表外的中性位置，避免悬停在卡片上
        _move_pointer(controller, *CODEX_SCROLL_POINT)

    @staticmethod
    def _find_duplicate(cards: list[CodexCard], card: CodexCard) -> bool:
        # 翻页只多出一行，重叠卡片一定在最近几页里；只比较尾部足够
        for previous in cards[-15:]:
            if previous.shape != card.shape or previous.quality != card.quality:
                continue
            if codex.icons_duplicate(previous.icon, card.icon):
                return True
        return False

    def _scan_type(
        self,
        context: Context,
        controller,
        item_type: str,
        issues: list[str],
        baseline_prices: dict,
    ) -> list[CodexCard]:
        frame = _grab(controller)
        clear_box = _panel_box(context, frame)
        if clear_box is None:
            raise _CodexError("bidking.codex.err_panel_closed")

        # 1) 清空筛选：自动回顶，消除上一次类型/形状/品质筛选残留；
        #    必须确认左侧筛选面板已无粉色选中态，否则后续按类型归属会串类
        click_rect(controller, clear_box, delay=0.05)
        deadline = time.monotonic() + 2.5
        cleared = False
        while time.monotonic() < deadline:
            if _stopping(context):
                raise _CodexCancelled
            time.sleep(0.12)
            frame = _grab(controller)
            if not codex.has_active_filter(frame):
                cleared = True
                break
        if not cleared:
            raise _CodexError("bidking.codex.err_clear_failed")
        self._wait_settle(context, controller, pre_sleep=0.30)

        # 2) 点击目标类型按钮并确认粉色选中描边生效
        cx, cy = CODEX_TYPE_BUTTONS[item_type]
        _click_point(controller, cx, cy)
        self._wait_settle(context, controller)
        _move_pointer(controller, *CODEX_SCROLL_POINT)
        frame = _grab(controller)
        if _panel_box(context, frame) is None:
            raise _CodexError("bidking.codex.err_panel_closed")
        if not codex.is_type_selected(frame, item_type):
            raise _CodexError("bidking.codex.err_type_not_selected", item_type)

        # 3) 首屏 + 滚轮翻页采集，直到列表底部（滚动后画面不变）
        cards: list[CodexCard] = []
        prev_frame = None
        page = 0
        bottom = False
        while page < MAX_PAGES_PER_TYPE:
            if _stopping(context):
                raise _CodexCancelled
            if page > 0:
                frame = _grab(controller)
            parsed = codex.parse_codex_frame(frame, item_type, page)
            issues.extend(parsed.issues)
            added_this_page = 0
            for card in parsed.cards:
                if self._find_duplicate(cards, card):
                    continue
                _ocr_card_fields(context, frame, card, baseline_prices)
                cards.append(card)
                added_this_page += 1
            logger.debug(
                "📜 图鉴 %s 第 %d 页：完整卡 %d，新增 %d",
                item_type,
                page + 1,
                len(parsed.cards),
                added_this_page,
            )

            if prev_frame is not None and codex.list_region_same(prev_frame, frame):
                bottom = True
                logger.debug("📜 图鉴 %s 已到列表底部（第 %d 页）", item_type, page + 1)
                break
            prev_frame = frame
            if page + 1 >= MAX_PAGES_PER_TYPE:
                break
            self._drag_scroll(context, controller)
            self._wait_settle(
                context, controller, pre_sleep=SCROLL_POST_WAIT, timeout=SCROLL_STABLE_TIMEOUT
            )
            page += 1

        if not bottom:
            raise _CodexError("bidking.codex.err_scan_incomplete", item_type)
        if not cards:
            raise _CodexError("bidking.codex.err_type_empty", item_type)
        return cards

    # ------------------------------------------------------------------
    # 合并、写文件、前端差异报告
    # ------------------------------------------------------------------

    def _launch_review_server(
        self,
        state_path,
        icons_path,
        output_dir,
        open_review: bool,
    ):
        script = (
            Path(__file__).resolve().parents[3]
            / "tools"
            / "codex_review_server.py"
        )
        if not script.is_file():
            logger.warning("⚠️ 找不到审核服务脚本: %s", script)
            return None
        url_file = state_path.parent / "server.json"
        if url_file.exists():
            try:
                url_file.unlink()
            except OSError:
                pass
        log_path = state_path.parent / "server.log"
        args = [
            sys.executable,
            str(script),
            "--state",
            str(state_path),
            "--icons",
            str(icons_path),
            "--output-dir",
            str(output_dir),
            "--url-file",
            str(url_file),
        ]
        if open_review:
            args.append("--open")
        creationflags = 0
        if os.name == "nt":
            creationflags = (
                getattr(subprocess, "DETACHED_PROCESS", 0)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        try:
            with open(log_path, "ab") as logf:
                subprocess.Popen(
                    args,
                    stdin=subprocess.DEVNULL,
                    stdout=logf,
                    stderr=logf,
                    creationflags=creationflags,
                    close_fds=True,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("⚠️ 启动审核服务失败: %s", exc)
            return None
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            if url_file.exists():
                try:
                    data = json.loads(url_file.read_text(encoding="utf-8"))
                    url = data.get("url")
                    if url:
                        return str(url)
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(0.1)
        logger.warning("⚠️ 审核服务启动超时（详见 %s）", log_path)
        return None

    def _merge_and_write(
        self,
        context: Context,
        scanned: list[CodexCard],
        issues: list[str],
        type_counts: dict[str, int],
        started: float,
        open_review: bool = False,
    ) -> None:
        csv_path, icon_path, source = resolve_library_paths()
        baseline = Catalog.load(csv_path)
        baseline_icons = codex.load_icon_library(icon_path)

        baseline_count = len(baseline)
        valid_count = sum(1 for card in scanned if card.name is not None)
        if baseline_count > 0 and valid_count < max(
            1, int(baseline_count * MAX_VALID_RATIO_MIN)
        ):
            raise _CodexError(
                "bidking.codex.err_too_few", valid_count, baseline_count
            )

        merged = codex.merge_codex_scan(baseline, baseline_icons, scanned, issues)
        report = merged.report

        app_root = find_app_root()
        if app_root is None:
            raise _CodexError("bidking.codex.err_no_app_root")
        user_paths = user_library_paths(app_root)
        if user_paths is None:
            raise _CodexError("bidking.codex.err_no_app_root")
        user_csv, user_npz = user_paths
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

        # 1) 先写保守结果与新库——用户不审核时这就是最终生效图鉴
        codex.write_library_files(merged.rows, merged.icons, user_csv, user_npz)
        reset_default_matcher()

        # 2) 写审核状态与按 id 索引的图标，供本地审核页读取/保存
        review_dir = user_csv.parent / "review"
        review_state_path = review_dir / "codex_review_state.json"
        review_icons_path = review_dir / "codex_review_icons.npz"
        review_state = merged.review_state
        review_state.update(
            {
                "generated_at": timestamp,
                "baseline_source": source,
                "baseline_library": str(csv_path),
                "output_library": str(user_csv),
                "output_icons": str(user_npz),
                "type_counts": type_counts,
            }
        )
        codex.write_review_bundle(
            review_state_path, review_icons_path, review_state, merged.review_icons
        )
        url = self._launch_review_server(
            review_state_path, review_icons_path, user_csv.parent, open_review
        )

        report.update(
            {
                "status": "ok",
                "timestamp": timestamp,
                "baseline_source": source,
                "baseline_library": str(csv_path),
                "output_library": str(user_csv),
                "output_icons": str(user_npz),
                "review_state": str(review_state_path),
                "review_url": url,
                "type_counts": type_counts,
                "duration_seconds": round(time.time() - started, 3),
            }
        )
        report_path = user_csv.parent / "codex_last_update.json"
        tmp_path = report_path.with_name(report_path.name + ".tmp")
        try:
            tmp_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp_path, report_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        added = report.get("added", [])
        changed = report.get("changes", [])
        missing = report.get("missing", [])
        corrections = report.get("name_corrections", [])
        all_issues = report.get("issues", [])

        # 前端只显示摘要、新增物品与审核入口；其余差异写在审核页和日志里。
        PrintT(
            context,
            "bidking.codex.completed",
            int(report.get("total_after", len(merged.rows))),
            len(added),
            len(changed),
            len(missing),
        )
        for item in added:
            PrintT(
                context,
                "bidking.codex.added_line",
                item["quality"],
                item["size"],
                item["name"],
                f"{int(item['price']):,}",
                item["type"],
            )
        for item in changed:
            logger.debug(
                "图鉴变更建议: %s（%s·%s）price=%s->%s type=%s->%s icon_changed=%s",
                item["name"],
                item["quality"],
                item["size"],
                item.get("price_old"),
                item.get("price_scan"),
                item.get("type_old"),
                item.get("type_scan"),
                item.get("icon_changed"),
            )
        for item in missing:
            logger.debug("图鉴未扫到（保留旧条目）: %s", item["name"])
        for correction in corrections:
            logger.debug(
                "图鉴名称归并: %s -> %s",
                correction["from"],
                correction["to"],
            )
        for issue in all_issues:
            logger.warning("⚠️ 图鉴扫描提示: %s", issue)
        PrintT(context, "bidking.codex.saved", str(user_csv))
        if url:
            PrintT(context, "bidking.codex.review_ready", url)
        logger.info(
            "📚 图鉴库已更新（保守结果）: %d 件（新增 %d，变更建议 %d，未扫到保留 %d），来源 %s -> %s，审核页 %s",
            len(merged.rows),
            len(added),
            len(changed),
            len(missing),
            source,
            user_csv,
            url or "未启动",
        )


__all__ = ["CodexUpdate"]
