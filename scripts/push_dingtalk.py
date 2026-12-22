"""钉钉推送（唯一通道，硬性防护）。

规则（全部写死在脚本里，不允许通过参数放宽）：
1. 目标只能是「单聊 陈志伟」，没有 --to / --group，参数改了也没用。
2. 只接受 report\\微信分桶_<7位期号>期.txt 这一种文件；标题必须是「快乐8 <期> 预测」。
3. 同一任务同一期只发一次（--tag 区分任务：daily/fetch3d/ticai，默认 daily）；每天最多 3 条（状态记在 work\\push_state.json）。
4. KX_DINGTALK=0 或 KX_DINGTALK_OFF=1 时直接拒绝。
5. 失败只返回非 0 并打印原因，不做任何降级发送。

用法：
    python scripts\\push_dingtalk.py --file report\\微信分桶_2026342期.txt --title "快乐8 2026342 预测"
    python scripts\\push_dingtalk.py --file ... --title ... --tag fetch3d --dry
"""
import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DWS = Path(os.environ.get(
    "DWS_EXE",
    r"C:\Users\zhiwei.chen\.dsh\cache\dingtalk\desktop\dws-1.0.71-win32-x64\dws.exe",
))
TARGET = "陈志伟"           # 唯一允许的接收人，写死
TAG_ALLOWED = {"daily", "fetch3d", "ticai"}   # 允许的任务标记（只影响去重，不影响目标）
LIMIT_CHARS = 1800          # 单条文本安全上限
DAILY_MAX = 3               # 每天最多发送条数
STATE = ROOT / "work" / "push_state.json"
NAME_RE = re.compile(r"^微信分桶_(\d{7})期\.txt$")
TITLE_RE = re.compile(r"^快乐8 (\d{7}) 预测$")


def die(msg: str) -> int:
    print(f"[钉钉·拒绝] {msg}")
    return 3


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:
        return {"sent": {}, "days": {}}


def save_state(st: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")


def today() -> str:
    return dt.date.today().isoformat()


def check_env() -> str | None:
    if os.environ.get("KX_DINGTALK", "1").strip() == "0":
        return "KX_DINGTALK=0"
    if os.environ.get("KX_DINGTALK_OFF", "0").strip() == "1":
        return "KX_DINGTALK_OFF=1"
    return None


def build(text: str, title: str) -> str:
    body = f"【{title}】\n{text}"
    if len(body) > LIMIT_CHARS:
        body = body[:LIMIT_CHARS] + "\n…（已截断，完整内容见本地 Excel/txt）"
    return body


def send(body: str) -> int:
    if not DWS.exists():
        return die(f"找不到 dws：{DWS}")
    cmd = [str(DWS), "chat", "+dm", "--to", TARGET, "--content", body, "--yes", "--format", "json"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (p.stdout or "").strip()
    if out:
        print(out[:600])
    if p.stderr.strip():
        print("stderr:", p.stderr.strip()[:400])
    ok = p.returncode == 0 and '"success":true' in out.replace(" ", "")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--tag", default="daily", help="任务标记，只允许 daily/fetch3d/ticai（只用于去重）")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--force", action="store_true", help="仅用于人工补发同一期，目标仍然是单聊陈志伟")
    a = ap.parse_args()

    why = check_env()
    if why:
        return die(f"推送已被关闭（{why}）")
    if a.tag not in TAG_ALLOWED:
        return die(f"--tag 只允许 {sorted(TAG_ALLOWED)}，收到：{a.tag}")

    f = Path(a.file).resolve()
    m = NAME_RE.match(f.name)
    if not m:
        return die(f"文件名不合规，只允许 微信分桶_<7位期号>期.txt：{f.name}")
    if ROOT / "report" not in f.parents:
        return die(f"文件不在 report\\ 下：{f}")
    period = m.group(1)
    mt = TITLE_RE.match(a.title.strip())
    if not mt or mt.group(1) != period:
        return die(f"标题不合规，必须是「快乐8 {period} 预测」：{a.title}")

    text = f.read_text(encoding="utf-8")
    if "快乐8" not in text:
        return die("正文不含「快乐8」，疑似发错文件")
    body = build(text, a.title)

    st = load_state()
    key = f"{period}:{a.tag}"
    if key in st.get("sent", {}) and not a.force:
        return die(f"{period} 期（{a.tag}）已经发过（{st['sent'][key]}），同任务同期不重复发送；确需补发用 --force")
    n_today = st.get("days", {}).get(today(), 0)
    if n_today >= DAILY_MAX and not a.force:
        return die(f"今天已发 {n_today} 条，达到上限 {DAILY_MAX}")

    if a.dry:
        print(f"[dry] 目标=单聊{TARGET} 期号={period} 任务={a.tag} 字数={len(body)} 今日已发={n_today}")
        return 0

    rc = send(body)
    if rc == 0:
        st.setdefault("sent", {})[key] = dt.datetime.now().isoformat(timespec="seconds")
        st.setdefault("days", {})[today()] = n_today + 1
        save_state(st)
    print(f"[钉钉] rc={rc} 目标=单聊{TARGET} 期号={period} 任务={a.tag} 字数={len(body)}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
