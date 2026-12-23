"""QQ 邮箱推送（SMTP 发信，唯一收件人写死在配置里，不接受 --to）。

用法：
    python scripts\\push_email.py --project kl8   --period 2026342 --tag daily
    python scripts\\push_email.py --project 3d    --period 2026342 --tag fetch3d
    python scripts\\push_email.py --project ticai --period 20261222 --tag ticai
    python scripts\\push_email.py ... --dry / --force

配置（环境变量优先，其次 work\\mail.json，二者都不进 git）：
    KX_MAIL_USER  发件 QQ 邮箱，如 123456@qq.com（=SMTP 登录名）
    KX_MAIL_PASS  SMTP 授权码（QQ 邮箱设置→账号→开启 POP3/SMTP→生成授权码，16 位）
    KX_MAIL_TO    收件邮箱（默认同 KX_MAIL_USER）
    KX_SMTP_HOST  默认 smtp.qq.com，端口 465（SSL）

防呆：不做任何降级，失败返回非 0；同一项目同一期同一任务只发一次；每任务每天最多 3 封。
"""
import argparse
import datetime as dt
import json
import os
import smtplib
import sys
from email.message import EmailMessage
from email.header import Header
from email.mime.text import MIMEText
from email.utils import formataddr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from push_dingtalk import (  # noqa: E402
    ROOT, TAG_ALLOWED, DAILY_MAX_PER_TAG, resolve, extract_ticai,
)

STATE = ROOT / "work" / "email_state.json"
CFG = ROOT / "work" / "mail.json"


def cfg() -> dict:
    c = {}
    try:
        c = json.loads(CFG.read_text(encoding="utf-8"))
    except Exception:
        c = {}
    for k, env in (("user", "KX_MAIL_USER"), ("pass", "KX_MAIL_PASS"), ("to", "KX_MAIL_TO")):
        if os.environ.get(env):
            c[k] = os.environ[env].strip()
    c["host"] = os.environ.get("KX_SMTP_HOST", "smtp.qq.com")
    c.setdefault("to", c.get("user", ""))
    return c


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except Exception:
        return {"sent": {}, "days": {}}


def save_state(st: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")


def die(msg: str) -> int:
    print(f"[邮件·拒绝] {msg}")
    return 3


def tag_count(st: dict, day: str, tag: str) -> int:
    v = st.get("days", {}).get(day, {})
    return int(v.get(tag, 0)) if isinstance(v, dict) else 0


def bump(st: dict, day: str, tag: str) -> None:
    days = st.setdefault("days", {})
    v = days.get(day)
    if not isinstance(v, dict):
        v = {}
        days[day] = v
    v[tag] = int(v.get(tag, 0)) + 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="kl8", choices=["kl8", "3d", "ticai"])
    ap.add_argument("--period", required=True)
    ap.add_argument("--tag", default="daily")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--attach", action="append", default=[],
                    help="附件路径（可重复；png/jpg/pdf，≤10MB）")
    a = ap.parse_args()

    if a.tag not in TAG_ALLOWED:
        return die(f"--tag 只允许 {sorted(TAG_ALLOWED)}")
    c = cfg()
    for k in ("user", "pass", "to"):
        if not c.get(k):
            return die(f"缺少配置 {k}（KX_MAIL_USER/KX_MAIL_PASS/KX_MAIL_TO 或 work\\mail.json）")
    if "@" not in c["user"] or "@" not in c["to"]:
        return die("邮箱格式不对")

    try:
        path, title, must = resolve(a.project, a.period)
    except ValueError as e:
        return die(str(e))
    if not path.exists():
        return die(f"文件不存在：{path}")
    text = extract_ticai(path) if path.suffix.lower() == ".md" else path.read_text(encoding="utf-8")
    if must not in text:
        return die(f"正文不含「{must}」，疑似发错文件：{path}")

    atts = []
    for s in a.attach:
        p = Path(s).resolve()
        if not p.exists():
            return die(f"附件不存在：{p}")
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".pdf"):
            return die(f"附件类型不允许：{p.name}")
        if p.stat().st_size > 10 * 1024 * 1024:
            return die(f"附件超过 10MB：{p.name}")
        atts.append(p)

    st = load_state()
    key = f"{a.project}|{a.period}:{a.tag}"
    if key in st.get("sent", {}) and not a.force and not a.dry:
        return die(f"{a.period}（{a.project}/{a.tag}）已经发过（{st['sent'][key]}），同项目同任务同期不重复")
    n_tag = tag_count(st, dt.date.today().isoformat(), a.tag)
    if n_tag >= DAILY_MAX_PER_TAG and not a.force and not a.dry:
        return die(f"任务 {a.tag} 今天已发 {n_tag} 封，达到上限 {DAILY_MAX_PER_TAG}")

    subject = title
    body = f"【{title}】\n{text}"
    if atts:
        msg = EmailMessage()
        msg.set_content(body)
        for p in atts:
            mt = {".png": "image/png", ".jpg": "image/jpeg",
                  ".jpeg": "image/jpeg", ".pdf": "application/pdf"}[p.suffix.lower()]
            maintype, subtype = mt.split("/")
            msg.add_attachment(p.read_bytes(), maintype=maintype, subtype=subtype,
                               filename=p.name)
    else:
        msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = Header(subject, "utf-8") if not atts else subject
    msg["From"] = formataddr(("快乐8预测", c["user"]))
    msg["To"] = c["to"]

    if a.dry:
        print(f"[dry] 收件={c['to']} 发件={c['user']} 项目={a.project} 期号={a.period} "
              f"任务={a.tag} 字数={len(body)} 附件={[p.name for p in atts]} 今日该任务已发={n_tag}")
        print(f"[dry] 文件={path}")
        return 0

    last = None
    for host, port, mode in ((c["host"], 587, "starttls"), (c["host"], 465, "ssl"), (c["host"], 25, "starttls")):
        s = None
        try:
            if mode == "ssl":
                s = smtplib.SMTP_SSL(host, port, timeout=25)
            else:
                s = smtplib.SMTP(host, port, timeout=25)
                s.ehlo()
                s.starttls()
                s.ehlo()
            s.login(c["user"], c["pass"])
            s.sendmail(c["user"], [c["to"]], msg.as_string())
            s.quit()
            last = None
            break
        except Exception as e:
            last = e
            try:
                if s is not None:
                    s.close()
            except Exception:
                pass
    if last is not None:
        print(f"[邮件] 发送失败（587/465/25 均失败）：{type(last).__name__}: {last}")
        return 1

    st.setdefault("sent", {})[key] = dt.datetime.now().isoformat(timespec="seconds")
    bump(st, dt.date.today().isoformat(), a.tag)
    save_state(st)
    print(f"[邮件] 已发送 -> {c['to']} 项目={a.project} 期号={a.period} 任务={a.tag} "
          f"字数={len(body)} 附件={[p.name for p in atts]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
