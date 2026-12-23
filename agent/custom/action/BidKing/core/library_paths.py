# -*- coding: utf-8 -*-
"""拍卖之王 —— 物品库路径解析（纯路径逻辑，零框架依赖）。

约定：

- 系统自带（随仓库/安装包发布）的物品表与图标库位于 ``BidKing/data/``；
- 用户通过图鉴更新得到的物品表与图标库位于应用根目录 ``data/bidking/``；
- 两套文件必须成对存在才视为可用；任何一套缺失都回退到系统自带库，
  避免把新 CSV 与旧 NPZ 混在一起导致匹配错位。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

BUNDLED_CSV_NAME = "items.csv"
BUNDLED_ICON_NAME = "items_icons.npz"
USER_SUBDIR = ("data", "bidking")


def bundled_data_dir() -> Path:
    """随包发布的物品库目录（``<BidKing>/data``）。"""
    return Path(__file__).resolve().parent.parent / "data"


def bundled_library_paths() -> tuple[Path, Path]:
    """返回 (items.csv, items_icons.npz) 的系统自带路径。"""
    base = bundled_data_dir()
    return base / BUNDLED_CSV_NAME, base / BUNDLED_ICON_NAME


def find_app_root() -> Optional[Path]:
    """向上寻找应用根目录。

    开发布局下根目录含 ``agent/`` + ``assets/``；打包布局（install-mxu）
    下含 ``agent/`` + ``resource/``。找不到返回 None。
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if not (parent / "agent").is_dir():
            continue
        if (parent / "assets").is_dir() or (parent / "resource").is_dir():
            return parent
    return None


def user_data_dir(app_root: Optional[Path] = None) -> Optional[Path]:
    root = Path(app_root) if app_root is not None else find_app_root()
    if root is None:
        return None
    return root.joinpath(*USER_SUBDIR)


def user_library_paths(
    app_root: Optional[Path] = None,
) -> Optional[tuple[Path, Path]]:
    base = user_data_dir(app_root)
    if base is None:
        return None
    return base / BUNDLED_CSV_NAME, base / BUNDLED_ICON_NAME


def resolve_library_paths(
    app_root: Optional[Path] = None,
) -> tuple[Path, Path, str]:
    """解析当前生效的物品库路径。

    返回 ``(csv_path, icon_path, source)``，source 为 ``"user"`` 或
    ``"bundled"``。只有用户目录下的两个文件都存在时才使用用户库。
    """
    paths = user_library_paths(app_root)
    if paths is not None and paths[0].is_file() and paths[1].is_file():
        return paths[0], paths[1], "user"
    csv_path, icon_path = bundled_library_paths()
    return csv_path, icon_path, "bundled"


__all__ = [
    "BUNDLED_CSV_NAME",
    "BUNDLED_ICON_NAME",
    "bundled_data_dir",
    "bundled_library_paths",
    "find_app_root",
    "user_data_dir",
    "user_library_paths",
    "resolve_library_paths",
]
