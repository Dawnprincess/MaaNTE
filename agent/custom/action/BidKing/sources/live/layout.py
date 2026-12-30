# -*- coding: utf-8 -*-
"""
拍卖之王 - 屏幕布局常量（1280×720）

这些区域由游戏 UI 决定，是固定布局，不是用户可调参数，
因此不走 strategy_param / custom_action_param，避免被前端覆盖时丢失。

新增出价策略若需要识别同一区域，直接 import 复用，不要再往 JSON 里塞。
若将来支持多分辨率，可把本模块拆成 layout/ 目录按分辨率分文件。

包裹仓库/结算的视口、格子与滑条常量在 `core.geometry`，采集与离线感知共用；
本模块只保留顶栏、出价面板与稳定判定区域，并 re-export 仓库常量供既有 import 使用。
"""

try:  # 实机：custom.action.BidKing.sources.live.layout
    from ...core.geometry import (
        SETTLEMENT_SCROLLBAR_TRACK,
        SETTLEMENT_THUMB_BOTTOM,
        SETTLEMENT_THUMB_MID,
        SETTLEMENT_THUMB_TOP,
        SETTLEMENT_VIEW,
        WAREHOUSE_SCROLLBAR_TRACK,
        WAREHOUSE_THUMB_BOTTOM,
        WAREHOUSE_THUMB_MID,
        WAREHOUSE_THUMB_TOP,
        WAREHOUSE_VIEW,
    )
except ImportError:  # 离线：BidKing/ 在 sys.path 上，顶层包导入
    from core.geometry import (
        SETTLEMENT_SCROLLBAR_TRACK,
        SETTLEMENT_THUMB_BOTTOM,
        SETTLEMENT_THUMB_MID,
        SETTLEMENT_THUMB_TOP,
        SETTLEMENT_VIEW,
        WAREHOUSE_SCROLLBAR_TRACK,
        WAREHOUSE_THUMB_BOTTOM,
        WAREHOUSE_THUMB_MID,
        WAREHOUSE_THUMB_TOP,
        WAREHOUSE_VIEW,
    )

# ============ 顶栏 ============

# 系统估价区域（当轮情报披露后的最低估价）
PRICE_ROI = (1077, 100, 161, 23)

# 自身资产（顶栏余额数字）
#
# 风险：数值长度不定，区域过窄会产生**截断读数**（如真实 12,345,678 读成
# 12,345）——那是看起来合法的错误值，比读不到更危险。实测若发现截断，
# 优先把这个区域向右侧留白处扩展。见 openspec design D9。
BALANCE_ROI = (1123, 30, 123, 26)

# 本轮倒计时剩余，格式 mm:ss
COUNTDOWN_ROI = (613, 41, 66, 22)

# 当前回合数，整句「竞拍第x回合」
#
# 用整句而不是只框数字：固定标签文字既提高 OCR 准确率，又让
# 「第\s*(\d+)\s*回合」的整串匹配充当校验——不匹配即判失败，而不是截取数字。
ROUND_ROI = (554, 109, 132, 31)

# ============ 出价面板 ============

# 出价输入框
INPUT_ROI = (759, 505, 244, 30)

## 面板内"上轮出价"按钮，需先点击出价
LAST_BID_BTN = (603, 532, 102, 52)

## 输入框清除按钮
CLEAR_BTN = (608, 615, 88, 60)

# 数字按钮
DIGIT_BUTTONS = {
    "1": (263, 360, 88, 60),
    "2": (379, 360, 88, 60),
    "3": (494, 360, 88, 60),
    "4": (263, 445, 88, 60),
    "5": (379, 445, 88, 60),
    "6": (494, 445, 88, 60),
    "7": (263, 530, 88, 60),
    "8": (379, 530, 88, 60),
    "9": (494, 530, 88, 60),
    "0": (263, 615, 88, 60),
}
# ============ 结算信息区 ============

# 头部区域：成交时显示获拍人昵称，流拍时显示大号「流拍」文字。
# 左边界避开左侧头像（头像约 x 66–137）；纵向留足余量兼容流拍大字。
SETTLEMENT_HEADER_ROI = (95, 175, 360, 105)

# 「最终成交价」数值（不含标签）
SETTLEMENT_PRICE_ROI = (70, 344, 225, 40)

# 「实际价值」数值（不含标签）
SETTLEMENT_VALUE_ROI = (318, 344, 225, 40)

# 「收益」数值（不含标签）；正负另由文字红/绿色判定
SETTLEMENT_PROFIT_ROI = (568, 344, 225, 40)

# 「奖励金获取：1,705」整行（标签 + 数值）
SETTLEMENT_REWARD_ROI = (535, 655, 290, 40)

# 奖励金数值单列兜底 ROI（整行标签 OCR 失败时用）
SETTLEMENT_REWARD_VALUE_ROI = (652, 658, 120, 32)

# ============ 稳定判定 ============

# 稳定判定区域：只框"信息披露卡片"这一列。
# 每轮流程是：新情报先展示进这块区域 -> （可能）更新包裹内物品 -> 更新顶栏估价，
# 所以这块区域静止 = 新一轮的情报已经展示完，再等一小段就能读到新估价。
#
# 注意不要再把这片区域放大到包含包裹区：包裹发现物品轮廓/品质时，
# 会有一圈光沿轮廓移动，导致画面永远"不稳定"（实测会一直撞 12 秒超时）。
SETTLE_ROI = (412, 163, 421, 431)
