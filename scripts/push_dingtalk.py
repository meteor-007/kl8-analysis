"""钉钉推送（唯一通道，硬性防护；三项目各自发送自己的微信桶内容）。

规则（全部写死在脚本里，不允许通过参数放宽）：
1. 目标只能是「单聊 陈志伟」，没有 --to / --group，参数改了也没用。
2. 只接受三个项目各自的「微信桶/一键转发」产物：
   - kl8   : report\\微信分桶_<7位期号>期.txt            标题「<期号>数据分析」
   - 3d    : 04-每日报告\\微信分桶三彩种_<7位期号>.txt     标题「<期号>三彩种数据分析」（含 3D/排3/排5/专家热码 四部分）
   - ticai : 优先 reports\\竞彩\\<8位日期>\\微信分桶_<日期>.txt；
             缺省回退到 竞彩全景推演分析_<日期>.md 的「📦 微信分桶」段
             标题「<日期>竞彩数据分析」
3. 长文自动拆条：单条超过 1500 字按行拆分，分条发送并带「（i/n）」，一条逻辑推送算 1 次额度。
4. 同一项目同一期同一任务只发一次；每天最多 3 次逻辑推送（状态记在 work\\push_state.json）。
5. KX_DINGTALK=0 或 KX_DINGTALK_OFF=1 时直接拒绝。
6. 失败只返回非 0 并打印原因，不做任何降级发送。

用法：
    python scripts\\push_dingtalk.py --project kl8   --period 2026342 --tag daily
    python scripts\\push_dingtalk.py --project 3d    --period 2026342 --tag fetch3d
    python scripts\\push_dingtalk.py --project ticai --period 20261222 --tag ticai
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
LIMIT_CHARS = 1500          # 单条文本安全上限（超过则拆条）
DAILY_MAX = 3               # 每天最多推送次数（按逻辑推送计，拆条不额外计数）
STATE = ROOT / "work" / "push_state.json"
MD_MARKER = "📦 微信分桶（按推荐等级）"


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
    return f"【{title}】\n{text}"


def split_text(text: str, limit: int = LIMIT_CHARS) -> list[str]:
    """按行拆分，保证每段不超过 limit 字符。"""
    chunks, cur, size = [], [], 0
    for line in text.splitlines():
        step = len(line) + 1
        if cur and size + step > limit:
            chunks.append("\n".join(cur))
            cur, size = [], 0
        cur.append(line)
        size += step
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def send(body: str) -> int:
    if not DWS.exists():
        return die(f"找不到 dws：{DWS}")
    cmd = [str(DWS), "chat", "+dm", "--to", TARGET, "--content", body, "--yes", "--format", "json"]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (p.stdout or "").strip()
    if out:
        print(out[:400])
    if p.stderr.strip():
        print("stderr:", p.stderr.strip()[:300])
    ok = p.returncode == 0 and '"success":true' in out.replace(" ", "")
    return 0 if ok else 1


def resolve(project: str, period: str) -> tuple[Path, str, str]:
    """返回 (文件路径, 标题, 必须出现的标记文本)。"""
    if project == "kl8":
        if not re.fullmatch(r"\d{7}", period):
            raise ValueError("kl8 期号必须是 7 位数字")
        f = ROOT / "report" / f"微信分桶_{period}期.txt"
        return f, f"{period}数据分析", "快乐8"
    if project == "3d":
        if not re.fullmatch(r"\d{7}", period):
            raise ValueError("3d 期号必须是 7 位数字")
        f = Path(r"C:\D-pan\Dpanqianyi\3D分析-gemini") / "04-每日报告" / f"微信分桶三彩种_{period}.txt"
        return f, f"{period}三彩种数据分析", "福彩3D"
    if project == "ticai":
        if not re.fullmatch(r"\d{8}", period):
            raise ValueError("ticai 日期必须是 8 位数字（YYYYMMDD）")
        d = Path(r"C:\D-pan\Dpanqianyi\ticai") / "reports" / "竞彩" / period
        f_txt = d / f"微信分桶_{period}.txt"
        if f_txt.exists():
            return f_txt, f"{period}竞彩数据分析", MD_MARKER
        f_md = d / f"竞彩全景推演分析_{period}.md"
        return f_md, f"{period}竞彩数据分析", MD_MARKER
    raise ValueError(f"未知 project：{project}")


def extract_ticai(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith(MD_MARKER):
            return "\n".join(lines[i:]).strip()
    raise ValueError("md 中找不到「📦 微信分桶」段")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="kl8", choices=["kl8", "3d", "ticai"])
    ap.add_argument("--period", default="", help="kl8/3d 为 7 位期号，ticai 为 8 位日期")
    ap.add_argument("--file", default="", help="兼容旧用法：仅 kl8，且必须与 --period 一致")
    ap.add_argument("--title", default="", help="兼容旧用法：仅 kl8，且必须为「<期号>数据分析」")
    ap.add_argument("--tag", default="daily", help="任务标记，只允许 daily/fetch3d/ticai（只用于去重）")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--force", action="store_true", help="仅用于人工补发同一期，目标仍然是单聊陈志伟")
    a = ap.parse_args()

    why = check_env()
    if why:
        return die(f"推送已被关闭（{why}）")
    if a.tag not in TAG_ALLOWED:
        return die(f"--tag 只允许 {sorted(TAG_ALLOWED)}，收到：{a.tag}")

    period = a.period.strip()
    if a.file:
        f0 = Path(a.file).resolve()
        m = re.match(r"^微信分桶_(\d{7})期\.txt$", f0.name)
        if not m:
            return die(f"旧用法只允许 微信分桶_<7位期号>期.txt：{f0.name}")
        if period and period != m.group(1):
            return die("--period 与 --file 期号不一致")
        period = m.group(1)
    if not period:
        return die("缺少 --period（kl8/3d 为 7 位期号，ticai 为 8 位日期）")

    try:
        path, title, must = resolve(a.project, period)
    except ValueError as e:
        return die(str(e))

    if a.file and Path(a.file).resolve() != path:
        return die(f"--file 与 project={a.project} 期号={period} 的标准路径不一致：{path}")
    if a.title and a.title.strip() != title:
        return die(f"标题必须是「{title}」：{a.title}")

    if not path.exists():
        return die(f"文件不存在：{path}")
    text = extract_ticai(path) if path.suffix.lower() == ".md" else path.read_text(encoding="utf-8")
    if must not in text:
        return die(f"正文不含「{must}」，疑似发错文件：{path}")
    if a.project == "kl8" and "report" not in path.parts:
        return die(f"kl8 文件必须位于 report\\ 下：{path}")

    chunks = split_text(text)
    bodies = [
        build(ch, title if len(chunks) == 1 else f"{title}（{i + 1}/{len(chunks)}）")
        for i, ch in enumerate(chunks)
    ]

    st = load_state()
    key = f"{a.project}|{period}:{a.tag}"
    if key in st.get("sent", {}) and not a.force:
        return die(f"{period}（{a.project}/{a.tag}）已经发过（{st['sent'][key]}），同项目同任务同期不重复；确需补发用 --force")
    n_today = st.get("days", {}).get(today(), 0)
    if n_today >= DAILY_MAX and not a.force:
        return die(f"今天已发 {n_today} 次，达到上限 {DAILY_MAX}")

    total = sum(len(b) for b in bodies)
    if a.dry:
        print(f"[dry] 目标=单聊{TARGET} 项目={a.project} 期号={period} 任务={a.tag} "
              f"拆条={len(bodies)} 总字数={total} 今日已发={n_today}")
        print(f"[dry] 文件={path}")
        return 0

    for i, body in enumerate(bodies, 1):
        rc = send(body)
        print(f"[钉钉] 第 {i}/{len(bodies)} 条 rc={rc} 字数={len(body)}")
        if rc != 0:
            print(f"[钉钉·失败] 第 {i} 条发送失败；已发 {i - 1} 条，本期不记为已发送")
            return rc

    st.setdefault("sent", {})[key] = dt.datetime.now().isoformat(timespec="seconds")
    st.setdefault("days", {})[today()] = n_today + 1
    save_state(st)
    print(f"[钉钉] rc=0 目标=单聊{TARGET} 项目={a.project} 期号={period} 任务={a.tag} "
          f"拆条={len(bodies)} 总字数={total}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
