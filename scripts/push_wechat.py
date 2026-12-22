"""把预测结果推到微信：企业微信群机器人 / Server酱（二选一，读环境变量）。

设置（任选其一；建议 setx 写入用户环境变量，不要提交到仓库）：
  setx KX_WEBHOOK "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=xxxxx"
  setx KX_SCKEY   "SCTxxxxx"        # Server酱 https://sct.ftqq.com

用法：
  python scripts\\push_wechat.py --file report\\微信分桶_2026342期.txt --title "快乐8 2026342 预测"
  python scripts\\push_wechat.py --text "..." --dry      # 干跑，只打印
"""
from __future__ import annotations

import argparse, base64, hashlib, hmac, json, os, time, urllib.parse, urllib.request
from pathlib import Path


def _post(url: str, data: bytes, ctype: str) -> str:
    req = urllib.request.Request(url, data=data, headers={"Content-Type": ctype})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode("utf-8", "replace")


def send_wecom(url: str, text: str) -> str:
    body = json.dumps({"msgtype": "text", "text": {"content": text[:4000]}}, ensure_ascii=False).encode("utf-8")
    return _post(url, body, "application/json")


def send_serverchan(sckey: str, title: str, text: str) -> str:
    body = urllib.parse.urlencode({"title": title, "desp": text}).encode()
    return _post(f"https://sctapi.ftqq.com/{sckey}.send", body, "application/x-www-form-urlencoded")


def send_dingtalk(url: str, text: str, secret: str | None = None) -> str:
    if secret:
        ts = str(round(time.time() * 1000))
        sign = base64.b64encode(hmac.new(secret.encode(), f"{ts}\n{secret}".encode(), hashlib.sha256).digest())
        url += ("&" if "?" in url else "?") + f"timestamp={ts}&sign={urllib.parse.quote_plus(sign)}"
    body = json.dumps({"msgtype": "text", "text": {"content": text[:18000]}}, ensure_ascii=False).encode("utf-8")
    return _post(url, body, "application/json")


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--file")
    g.add_argument("--text")
    ap.add_argument("--title", default="快乐8 每日预测")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    text = Path(a.file).read_text(encoding="utf-8") if a.file else a.text
    hook = os.environ.get("KX_WEBHOOK")
    dt = os.environ.get("KX_DINGTALK_URL")
    dt_secret = os.environ.get("KX_DINGTALK_SECRET")
    sckey = os.environ.get("KX_SCKEY")
    if a.dry or not (hook or dt or sckey):
        print(f"[推送] 干跑/未配置（内容 {len(text)} 字）：\n{text}")
        return 0
    if hook:
        print("[推送] 企业微信:", send_wecom(hook, text))
    elif dt:
        print("[推送] 钉钉:", send_dingtalk(dt, text, dt_secret))
    else:
        print("[推送] Server酱:", send_serverchan(sckey, a.title, text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
