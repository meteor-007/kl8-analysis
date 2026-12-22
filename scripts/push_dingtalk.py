"""钉钉推送：走钉钉插件自带的 dws CLI（登录态与插件共用）。

用法：
    python scripts\\push_dingtalk.py --file report\\微信分桶_2026342期.txt
    python scripts\\push_dingtalk.py --file ... --group "快乐8群"   # 发群
    python scripts\\push_dingtalk.py --file ... --to 陈志伟         # 发单聊（默认）
    python scripts\\push_dingtalk.py --file ... --dry               # 只预览

不写 token；失败返回非 0，调用方自行决定是否降级到 webhook。
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DWS = Path(os.environ.get(
    "DWS_EXE",
    r"C:\Users\zhiwei.chen\.dsh\cache\dingtalk\desktop\dws-1.0.71-win32-x64\dws.exe",
))
LIMIT = 1800  # 单条文本安全上限（钉钉文本消息约 2 万字符，这里留足余量）


def build(text: str, title: str) -> str:
    body = f"【{title}】\n{text}" if title else text
    if len(body) > LIMIT:
        body = body[:LIMIT] + "\n…（已截断，完整内容见 Excel/本地 txt）"
    return body


def send(text: str, to: str | None, group: str | None, dry: bool) -> int:
    if not DWS.exists():
        print(f"[钉钉] 找不到 dws：{DWS}（钉钉插件未安装？）")
        return 2
    cmd = [str(DWS), "chat"]
    if group:
        cmd += ["+send-to-group", "--group", group]
    else:
        cmd += ["+dm", "--to", to or "陈志伟"]
    cmd += ["--content", text, "--yes", "--format", "json"]
    if dry:
        print(f"[dry] {' '.join(cmd[:6])} … content={len(text)} 字")
        return 0
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (p.stdout or "").strip()
    if out:
        print(out[:800])
    if p.stderr.strip():
        print("stderr:", p.stderr.strip()[:500])
    return 0 if p.returncode == 0 and '"success":true' in out.replace(" ", "") else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="要推送的 txt 文件")
    ap.add_argument("--title", default="", help="消息标题（会加【】前缀）")
    ap.add_argument("--to", default="", help="单聊对象姓名，默认陈志伟")
    ap.add_argument("--group", default="", help="群名或 openConversationId；给了就发群")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    f = Path(a.file)
    if not f.exists():
        print(f"[钉钉] 文件不存在：{f}")
        return 2
    text = build(f.read_text(encoding="utf-8"), a.title)
    rc = send(text, a.to or None, a.group or None, a.dry)
    print(f"[钉钉] rc={rc} target={'群:'+a.group if a.group else '单聊:'+(a.to or '陈志伟')} 字数={len(text)}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
