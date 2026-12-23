#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""拍卖之王 - 图鉴审核本地服务（0b1c3）。

由 codex_update 动作扫描完成后以独立进程启动，只监听 127.0.0.1。
浏览器打开页面后可以预览图标、编辑新增物品/变更建议；点击保存直接原子
覆盖 ``<data>/bidking/items.csv`` 与 ``items_icons.npz``。不打开或直接
关闭页面时，扫描生成的保守结果保持生效，无需任何后续任务。
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

import cv2
import numpy as np

BIDKING_DIR = Path(__file__).resolve().parents[1]
if str(BIDKING_DIR) not in sys.path:
    sys.path.insert(0, str(BIDKING_DIR))

from core.catalog import QUALITIES  # noqa: E402
from sources.live.perceive import codex  # noqa: E402

SHUTDOWN_IDLE_SECONDS = 30 * 60


def _icon_data_url(icon: np.ndarray, size: int = 48) -> str:
    rgba = np.asarray(icon, dtype=np.uint8)
    if rgba.shape[:2] != (size, size) and rgba.ndim == 3:
        rgba = cv2.resize(rgba, (size, size), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".png", rgba)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def _options(values, selected: str) -> str:
    out = []
    for value in values:
        sel = " selected" if value == selected else ""
        out.append(
            f'<option value="{html.escape(str(value))}"{sel}>{html.escape(str(value))}</option>'
        )
    return "".join(out)


def _icon_img(data_url: str, title: str) -> str:
    if not data_url:
        return '<span class="noicon">无图标</span>'
    return f'<img class="icon" src="{data_url}" title="{html.escape(title)}" alt="{html.escape(title)}">'


def _load_ctx(state_path: Path, icons_path: Path):
    state, icons = codex.load_review_bundle(state_path, icons_path)
    return state, icons


def render_html(state: dict, review_icons: dict[str, np.ndarray], output_dir: Path) -> str:
    quality_opts = list(QUALITIES)
    type_opts = list(codex.CODEX_TYPE_ORDER) + ["未知类"]
    icon_urls: dict[str, str] = {}

    def url(icon_id: Optional[str]) -> str:
        if not icon_id or icon_id not in review_icons:
            return ""
        if icon_id not in icon_urls:
            icon_urls[icon_id] = _icon_data_url(review_icons[icon_id])
        return icon_urls[icon_id]

    items = state.get("items", [])
    new_items = [item for item in items if item.get("origin") == "new"]
    changed_items = [
        item for item in items if item.get("origin") == "baseline" and item.get("change")
    ]
    missing = state.get("missing", [])
    issues = state.get("issues", [])
    corrections = state.get("name_corrections", [])
    summary = state.get("summary", {})
    generated_at = state.get("generated_at", "")
    baseline_source = state.get("baseline_source", "")
    output_csv = output_dir / "items.csv"

    def new_rows() -> str:
        rows = []
        for item in new_items:
            checked = " checked" if item.get("included") else ""
            price = "" if item.get("price") is None else str(item.get("price"))
            rows.append(
                f'''<tr data-origin="new" data-id="{html.escape(str(item["id"]))}">
<td><input type="checkbox" class="include"{checked}></td>
<td>{_icon_img(url(item.get("icon_id")), str(item.get("name", "")))}</td>
<td><input class="name" value="{html.escape(str(item.get("name") or ""))}"></td>
<td><input class="price" type="number" min="1" value="{html.escape(price)}" placeholder="请输入价格"></td>
<td><select class="quality">{_options(quality_opts, str(item.get("quality")))}</select></td>
<td><select class="type">{_options(type_opts, str(item.get("type")))}</select></td>
<td class="shape"><input class="rows" type="number" min="1" max="5" value="{int(item.get("rows", 1))}">×<input class="cols" type="number" min="1" max="5" value="{int(item.get("cols", 1))}"></td>
</tr>'''
            )
        if not rows:
            rows.append('<tr><td colspan="7" class="empty">没有新增候选</td></tr>')
        return "\n".join(rows)

    def change_rows() -> str:
        rows = []
        for item in changed_items:
            change = item.get("change") or {}
            item_id = html.escape(str(item["id"]))
            price_val = "" if item.get("price") is None else str(item.get("price"))
            price_hint = ""
            if change.get("price_scan") is not None:
                scan_price = change["price_scan"]
                price_hint = (
                    f'<div class="hint">扫描价格：{int(scan_price):,} '
                    f'<button type="button" class="mini" onclick="usePrice(this, {int(scan_price)})">采用</button></div>'
                )
            elif change.get("price_ocr_failed"):
                price_hint = '<div class="hint">扫描价格：识别失败/无</div>'
            candidates = change.get("price_candidates") or []
            if candidates:
                raw_text = " / ".join(
                    html.escape(str(v)) for v in candidates[:3]
                )
                price_hint += f'<div class="hint">OCR原文：{raw_text}</div>'
            type_hint = ""
            if change.get("type_scan") is not None:
                old_type = change.get("type_old")
                if change.get("type_applied"):
                    type_hint = f'<div class="hint">旧库类型：{html.escape(str(old_type))}（已自动补全）</div>'
                else:
                    type_hint = f'<div class="hint">扫描类型：{html.escape(str(change.get("type_scan")))}（默认保留旧值）</div>'
            icon_cell = _icon_img(url(item.get("icon_id")), "当前图标")
            if change.get("icon_scan_id"):
                old_id = change.get("icon_old_id") or item.get("icon_id")
                scan_id = change.get("icon_scan_id")
                current_is_scan = item.get("icon_id") == scan_id
                old_checked = "" if current_is_scan else " checked"
                new_checked = " checked" if current_is_scan else ""
                icon_cell = (
                    f'<div class="iconpair">'
                    f'<label><input type="radio" name="icon_{item_id}" value="old"{old_checked}>旧</label>'
                    f'{_icon_img(url(old_id), "旧图标")}'
                    f'<label><input type="radio" name="icon_{item_id}" value="new"{new_checked}>扫描</label>'
                    f'{_icon_img(url(scan_id), "扫描候选图标")}'
                    f'</div>'
                    f'<div class="hint">扫描图标与旧图差异较大，默认保留旧图标</div>'
                )
            rows.append(
                f'''<tr data-origin="baseline" data-id="{item_id}">
<td>{icon_cell}</td>
<td>{html.escape(str(item.get("name")))}</td>
<td>{html.escape(str(item.get("quality")))}</td>
<td class="shape">{int(item.get("rows", 1))}×{int(item.get("cols", 1))}</td>
<td><input class="price" type="number" min="1" value="{html.escape(price_val)}">{price_hint}</td>
<td><select class="type">{_options(type_opts, str(item.get("type")))}</select>{type_hint}</td>
</tr>'''
            )
        if not rows:
            rows.append('<tr><td colspan="6" class="empty">没有旧物品变更建议</td></tr>')
        return "\n".join(rows)

    def missing_rows() -> str:
        rows = []
        for item in missing:
            rows.append(
                f"<tr><td>{html.escape(str(item.get('name')))}</td>"
                f"<td>{html.escape(str(item.get('quality')))}</td>"
                f"<td>{html.escape(str(item.get('size')))}</td>"
                f"<td>{int(item.get('price', 0)):,}</td>"
                f"<td>{html.escape(str(item.get('type')))}</td></tr>"
            )
        if not rows:
            rows.append('<tr><td colspan="5" class="empty">无缺失条目</td></tr>')
        return "\n".join(rows)

    notes_html = ""
    if corrections:
        notes_html += '<div class="panel"><h2>名称 OCR 归并</h2><ul>'
        for corr in corrections:
            notes_html += (
                f'<li>「{html.escape(str(corr.get("from")))}」→ '
                f'「{html.escape(str(corr.get("to")))}」</li>'
            )
        notes_html += "</ul></div>"
    if issues:
        notes_html += '<div class="panel"><h2>扫描提示（%d）</h2><ul>' % len(issues)
        for issue in issues[:100]:
            notes_html += f"<li>{html.escape(str(issue))}</li>"
        if len(issues) > 100:
            notes_html += f"<li>…另有 {len(issues) - 100} 条，见 codex_last_update.json</li>"
        notes_html += "</ul></div>"

    title = "拍卖之王图鉴更新审核"
    return f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ color-scheme: light; }}
body {{ font-family: "Microsoft YaHei", system-ui, sans-serif; margin: 0; background: #f4f5f7; color: #222; }}
header {{ background: #24292f; color: #fff; padding: 16px 24px; position: sticky; top: 0; z-index: 10; }}
header h1 {{ margin: 0 0 6px; font-size: 20px; }}
header .meta {{ font-size: 12px; opacity: .85; }}
main {{ padding: 16px 24px 90px; max-width: 1500px; margin: 0 auto; }}
.panel {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 14px 16px; margin-bottom: 16px; }}
.panel h2 {{ margin: 0 0 10px; font-size: 16px; }}
.hint {{ font-size: 12px; color: #8a5a00; margin-top: 3px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th, td {{ border-bottom: 1px solid #e5e5e5; padding: 7px 8px; text-align: left; vertical-align: middle; }}
th {{ background: #f0f1f3; position: sticky; top: 65px; z-index: 5; }}
tr:hover td {{ background: #fafbfc; }}
input, select {{ font: inherit; padding: 4px 6px; border: 1px solid #bbb; border-radius: 4px; }}
input.price {{ width: 110px; }}
input.name {{ width: 170px; }}
input.rows, input.cols {{ width: 46px; }}
.icon {{ width: 42px; height: 42px; object-fit: contain; background: repeating-conic-gradient(#eee 0% 25%, #fff 0% 50%) 50% / 12px 12px; border: 1px solid #ccc; border-radius: 4px; }}
.iconpair {{ display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }}
.iconpair label {{ font-size: 12px; }}
.mini {{ font-size: 12px; padding: 2px 7px; cursor: pointer; }}
.noicon {{ color: #999; font-size: 12px; }}
.empty {{ color: #888; text-align: center; padding: 16px; }}
.toolbar {{ position: fixed; bottom: 0; left: 0; right: 0; background: #fff; border-top: 1px solid #ccc; padding: 10px 24px; display: flex; align-items: center; gap: 14px; z-index: 20; }}
button.primary {{ background: #1f883d; color: #fff; border: 0; border-radius: 6px; padding: 9px 22px; font-size: 14px; cursor: pointer; }}
button.primary:disabled {{ opacity: .6; cursor: wait; }}
button.secondary {{ background: #eee; border: 1px solid #bbb; border-radius: 6px; padding: 8px 14px; cursor: pointer; }}
#status {{ font-size: 13px; color: #555; }}
#status.ok {{ color: #1a7f37; }}
#status.err {{ color: #cf222e; }}
ul {{ margin: 0; padding-left: 20px; }}
li {{ margin: 3px 0; font-size: 13px; }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <div class="meta">生成时间：{html.escape(str(generated_at))} ｜ 基线：{html.escape(str(baseline_source))} ｜ 结果文件：{html.escape(str(output_csv))}</div>
</header>
<main>
<div class="panel">
  <h2>说明</h2>
  <div style="font-size:13px;line-height:1.6">
  当前页面打开时，<b>保守结果已经写入 items.csv / items_icons.npz 并可直接使用</b>：
  旧物品的名称、价格、图标默认保持旧值（仅「未知类→扫描类型」自动补全），未扫到的旧条目保留；
  新增物品默认按扫描值加入（价格识别失败的候选默认不加入，可在此补填价格并勾选加入）。
  修改后点击底部「保存为最终图鉴」会直接覆盖结果文件；不保存关闭页面则沿用已生成的保守结果。
  共计：旧库 {int(summary.get("baseline_count", 0))} 件，结果 {int(summary.get("total_after", 0))} 件，
  新增候选 {len(new_items)}，变更建议 {len(changed_items)}，未扫到保留 {len(missing)}。
  </div>
</div>

<div class="panel">
  <h2>新增物品（{len(new_items)}）</h2>
  <table>
    <thead><tr><th>纳入</th><th>图标</th><th>名称</th><th>价格</th><th>品质</th><th>类型</th><th>形状(行×列)</th></tr></thead>
    <tbody>
{new_rows()}
    </tbody>
  </table>
</div>

<div class="panel">
  <h2>旧物品变更建议（{len(changed_items)}）</h2>
  <div class="hint" style="margin-bottom:8px">以下差异是扫描结果与旧库的对比，默认保留旧值；可在表中直接修改当前最终值。</div>
  <table>
    <thead><tr><th>图标</th><th>名称</th><th>品质</th><th>形状(行×列)</th><th>价格（当前结果）</th><th>类型（当前结果）</th></tr></thead>
    <tbody>
{change_rows()}
    </tbody>
  </table>
</div>

<div class="panel">
  <h2>未扫到物品（保留旧条目，{len(missing)}）</h2>
  <table>
    <thead><tr><th>名称</th><th>品质</th><th>形状</th><th>价格</th><th>类型</th></tr></thead>
    <tbody>
{missing_rows()}
    </tbody>
  </table>
</div>

{notes_html}
</main>

<div class="toolbar">
  <button class="primary" id="saveBtn" onclick="saveReview()">保存为最终图鉴</button>
  <span id="status">尚未修改；不保存则当前保守结果直接生效</span>
</div>

<script>
function usePrice(btn, value) {{
  const row = btn.closest('tr');
  row.querySelector('.price').value = value;
}}
async function saveReview() {{
  const btn = document.getElementById('saveBtn');
  const status = document.getElementById('status');
  btn.disabled = true;
  status.className = '';
  status.textContent = '保存中...';
  const new_items = Array.from(document.querySelectorAll('tr[data-origin="new"]')).map(tr => ({{
    id: tr.dataset.id,
    include: tr.querySelector('.include').checked,
    name: tr.querySelector('.name').value,
    price: tr.querySelector('.price').value,
    quality: tr.querySelector('.quality').value,
    type: tr.querySelector('.type').value,
    rows: tr.querySelector('.rows').value,
    cols: tr.querySelector('.cols').value
  }}));
  const existing_updates = Array.from(document.querySelectorAll('tr[data-origin="baseline"]')).map(tr => {{
    const radio = tr.querySelector('input[type="radio"]:checked');
    return {{
      id: tr.dataset.id,
      price: tr.querySelector('.price').value,
      type: tr.querySelector('.type').value,
      icon_choice: radio ? radio.value : 'current'
    }};
  }});
  try {{
    const resp = await fetch('/save', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ new_items, existing_updates }})
    }});
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || ('HTTP ' + resp.status));
    status.className = 'ok';
    status.textContent = '已保存：' + data.message + '（可直接关闭本页面）';
  }} catch (e) {{
    status.className = 'err';
    status.textContent = '保存失败：' + e.message;
  }} finally {{
    btn.disabled = false;
  }}
}}
</script>
</body>
</html>'''


class ReviewServer:
    def __init__(
        self,
        state_path: Path,
        icons_path: Path,
        output_dir: Path,
        open_browser: bool = False,
    ) -> None:
        self.state_path = state_path
        self.icons_path = icons_path
        self.output_dir = output_dir
        self.open_browser = open_browser
        self.lock = threading.Lock()
        self.last_request = time.monotonic()
        self.state, self.icons = _load_ctx(state_path, icons_path)
        self.httpd: Optional[ThreadingHTTPServer] = None

    def handle(self, handler: BaseHTTPRequestHandler, method: str) -> None:
        self.last_request = time.monotonic()
        path = urlparse(handler.path).path
        if method == "GET" and path == "/":
            with self.lock:
                state = json.loads(json.dumps(self.state, ensure_ascii=False))
                icons = dict(self.icons)
            body = render_html(state, icons, self.output_dir).encode("utf-8")
            handler.send_response(200)
            handler.send_header("Content-Type", "text/html; charset=utf-8")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)
            return
        if method == "POST" and path == "/save":
            length = int(handler.headers.get("Content-Length", "0"))
            raw = handler.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
                with self.lock:
                    rows, icons, new_state = codex.apply_review_payload(
                        self.state, self.icons, payload
                    )
                    csv_path = self.output_dir / "items.csv"
                    npz_path = self.output_dir / "items_icons.npz"
                    codex.write_library_files(rows, icons, csv_path, npz_path)
                    tmp = self.state_path.with_name(self.state_path.name + ".tmp")
                    tmp.write_text(
                        json.dumps(new_state, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    os.replace(tmp, self.state_path)
                    self.state = new_state
                body = json.dumps(
                    {"ok": True, "message": f"已写入 {len(rows)} 件物品"},
                    ensure_ascii=False,
                ).encode("utf-8")
                status = 200
            except Exception as exc:  # noqa: BLE001
                body = json.dumps(
                    {"ok": False, "error": str(exc)}, ensure_ascii=False
                ).encode("utf-8")
                status = 400
            handler.send_response(status)
            handler.send_header("Content-Type", "application/json; charset=utf-8")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)
            return
        if method == "POST" and path == "/shutdown":
            body = b'{"ok": true}'
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body)
            threading.Thread(target=handler.server.shutdown, daemon=True).start()
            return
        handler.send_response(404)
        handler.end_headers()


def _make_handler(server: ReviewServer):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            server.handle(self, "GET")

        def do_POST(self):  # noqa: N802
            server.handle(self, "POST")

        def log_message(self, fmt, *args):  # noqa: A003
            sys.stderr.write(
                "[%s] %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), fmt % args)
            )

    return Handler


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="BidKing 图鉴审核本地服务")
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--icons", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--url-file", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args(argv)

    review = ReviewServer(args.state, args.icons, args.output_dir, args.open)
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), _make_handler(review))
    review.httpd = httpd
    port = httpd.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    args.url_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_url = args.url_file.with_name(args.url_file.name + ".tmp")
    tmp_url.write_text(
        json.dumps({"url": url, "pid": os.getpid(), "port": port}), encoding="utf-8"
    )
    os.replace(tmp_url, args.url_file)

    def _idle_watch():
        while True:
            time.sleep(60)
            if time.monotonic() - review.last_request > SHUTDOWN_IDLE_SECONDS:
                httpd.shutdown()
                return

    threading.Thread(target=_idle_watch, daemon=True).start()
    if args.open:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
