import json, sys, re, os
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(r"C:\D-pan\Dpanqianyi\数据分析清单")
sys.path.insert(0,str(ROOT))
from kl8pred.core.data import load_history
from kl8pred.core.contract import DISABLED
from kl8pred.core.periods import resolve_forecast_period
from openpyxl import Workbook
from openpyxl.styles import Font

H=load_history(); periods=[int(p) for p in H.periods]; draws=H.draws
L=[json.loads(l) for l in (ROOT/"work/ledger/forecasts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
last=[r for r in L if int(r["period"])==max(int(x["period"]) for x in L)][0]
target=int(last["period"])
prev=max((r for r in L if int(r["period"])<target), key=lambda r:int(r["period"]))
_pp=resolve_forecast_period(int(prev["period"]), prev.get("data_upto_period"), periods)
if _pp is None:
    raise SystemExit(f"[错误] 上期留痕期号 {prev['period']} 在开奖数据中找不到对应期（跨年改号？）")
ti=periods.index(_pp); actual=set(int(x) for x in draws[ti])
txt=(ROOT/"docs/27法对照表.md").read_text(encoding="utf-8")
keys29=[m.group(1) for m in re.finditer(r"\|\s*\d+[a-c]?\s*\|[^|]+\|\s*`([^`]+)`\s*\|",txt) if m.group(1) not in DISABLED]

def consensus(row,keys=None):
    v=Counter()
    for k,m in row["methods"].items():
        if keys and k not in keys: continue
        for n in m["top20"]: v[int(n)]+=1
    return v
_en46=set(k for k in prev["methods"] if k not in DISABLED)
v46=consensus(prev,_en46); v29=consensus(prev,set(keys29))
top46=sorted(v46,key=lambda n:(-v46[n],n))[:20]; top29=sorted(v29,key=lambda n:(-v29[n],n))[:20]
hot10=sorted(np.argsort(H.mask[max(0,ti-75):ti].sum(0))[::-1][:10]+1)
rec=[]
for k,m in prev["methods"].items():
    if k in DISABLED: continue
    top=set(int(x) for x in m["top20"])
    rec.append(dict(key=k,name=m["name"],hits=len(top&actual),picks=sorted(top)))
rec.sort(key=lambda r:(-r["hits"],r["key"]))

print("="*72)
print(f"[复盘] {prev['period']}（数据截止 {prev['data_upto_period']}，生成 {prev['generated_at']}）")
print("实际开出:", " ".join(f"{n:02d}" for n in sorted(actual)))
print(f"{len(rec)}法共识20码: {len(set(top46)&actual)}/20（期望5.0）")
print(f"{len(keys29)}法共识20码: {len(set(top29)&actual)}/20（期望5.0）")
print(f"自建热号top10: {' '.join(f'{n:02d}' for n in hot10)} → {len(set(hot10)&actual)}/10（期望2.5）")
hs=[r["hits"] for r in rec]
print(f"{len(rec)}法单法: 均值{np.mean(hs):.2f} 中位{np.median(hs):.1f} 最高{max(hs)} 最低{min(hs)}")
print("命中最高10:", [(r['key'],r['hits']) for r in rec[:10]])
print("命中最低5:", [(r['key'],r['hits']) for r in rec[-5:]])
top5=rec[:5]; p5=[]
for r in top5:
    m=last["methods"].get(r["key"])
    p5.append((r["key"],r["name"],r["hits"],sorted(int(x) for x in m["top20"]) if m else []))
_s5=[set(x[3]) for x in p5 if x[3]]
inter=sorted(set.intersection(*_s5)) if _s5 else []
uni=sorted(set.union(*_s5)) if _s5 else []
_tc=Counter()
for _s in _s5: _tc.update(_s)
tiers={c:sorted(n for n,v in _tc.items() if v==c) for c in (5,4,3,2,1)}
sel3=sorted(n for n,v in _tc.items() if v>=3)
def tier_lines(prefix=""):
    out=[f"{prefix}{c}票（{len(tiers[c])}）: "+" ".join(f"{x:02d}" for x in tiers[c]) for c in (4,3,2,1) if tiers[c]]
    return out
print("="*72)
print(f"[复盘前五法·本期单独预测] {target}")
for k,nm,h,pk in p5:
    print(f"  {k}（{nm}，上期{h}/20）: "+" ".join(f"{x:02d}" for x in pk))
if inter:
    print(f"  五法交集({len(inter)}): "+" ".join(f"{x:02d}" for x in inter))
else:
    print("  五法无共同号码，按得票从高到低：")
    for _l in tier_lines("  "): print(_l)
print(f"  五法并集({len(uni)}): "+" ".join(f"{x:02d}" for x in uni))
print(f"  五法≥3票({len(sel3)}): "+" ".join(f"{x:02d}" for x in sel3))

_en_last=set(k for k in last["methods"] if k not in DISABLED)
vn=consensus(last,_en_last); vn29=consensus(last,set(keys29))
cons20=sorted(vn29,key=lambda n:(-vn29[n],n))[:20]
print("="*72)
print(f"[预测] 目标期 {target}，留痕 {len(_en_last)} 法，异常 {len(last['errors'])}")
print(f"{len(keys29)}法共识20码:", " ".join(f"{n:02d}" for n in cons20))
print("得票:", ", ".join(f"{n:02d}:{vn29[n]}" for n in cons20))

# 近期命中（4 期滚动 + 200 期回测）
roll=json.loads((ROOT/"work/ledger/rolling.json").read_text(encoding="utf-8"))["methods"]
means=[v["mean_all"] for v in roll.values() if v["n_total"]>=4]
print("="*72)
print(f"[近期命中] 已结算 {max(v['n_total'] for v in roll.values())} 期；{len(means)} 法 mean_all: 均值{np.mean(means):.3f} 最高{max(means):.2f} 最低{min(means):.2f} ≥5.5 的 {sum(1 for x in means if x>=5.5)} 法")
bt=json.loads((ROOT/"report/backtest.json").read_text(encoding="utf-8")) if (ROOT/"report/backtest.json").exists() else None
if bt and bt.get("results"):
    rs=bt["results"]; vals=[r["mean_hits"] for r in rs if isinstance(r.get("mean_hits"),(int,float))]
    top=sorted(rs,key=lambda r:-r["mean_hits"])[:3]; bot=sorted(rs,key=lambda r:r["mean_hits"])[:3]
    print(f"[200期回测] {len(vals)} 法: 均值{np.mean(vals):.3f} 最高{max(vals):.2f}({top[0]['key']}) 最低{min(vals):.2f}({bot[0]['key']}) lift>=1.05(5.25) 的 {sum(1 for x in vals if x>=5.25)} 法; 随机期望{bt.get('random_expect')}")
    print("  前三:", [(r['key'],r['mean_hits'],r['lift']) for r in top], " 后三:", [(r['key'],r['mean_hits'],r['lift']) for r in bot])

# Excel
wb=Workbook(); ws=wb.active; ws.title=f"{prev['period']}复盘"
ws.append(["key","名称","命中/20","预测20码"])
for r in rec: ws.append([r["key"],r["name"],r["hits"]," ".join(f"{n:02d}" for n in r["picks"])])
for c in ws[1]: c.font=Font(bold=True)
ws.freeze_panes="A2"
ws2=wb.create_sheet(f"{target}预测")
ws2.append(["key","名称","家族","前20码"])
for k,m in last["methods"].items():
    if k in DISABLED: continue
    ws2.append([k,m["name"],m.get("family","")," ".join(f"{n:02d}" for n in m["top20"])])
for c in ws2[1]: c.font=Font(bold=True)
ws2.freeze_panes="A2"
ws3=wb.create_sheet("共识码")
ws3.append(["排名","号码",f"得票({len(keys29)}法)","复盘期开出"])
for i,n in enumerate(cons20): ws3.append([i+1,int(n),vn29[n],"是" if n in actual else "否"])
for c in ws3[1]: c.font=Font(bold=True)

ws5=wb.create_sheet("前五法预测")
ws5.append(["方法","上期命中/20","本期20码"])
for k,nm,h,pk in p5: ws5.append([f"{k}（{nm}）",h," ".join(f"{x:02d}" for x in pk)])
if inter:
    ws5.append(["五法交集",""," ".join(f"{x:02d}" for x in inter)])
else:
    for c in (4,3,2,1):
        if tiers[c]: ws5.append([f"五法{c}票",len(tiers[c])," ".join(f"{x:02d}" for x in tiers[c])])
ws5.append(["五法并集",""," ".join(f"{x:02d}" for x in uni)])
ws5.append(["五法≥3票",len(sel3)," ".join(f"{x:02d}" for x in sel3)])
for c in ws5[1]: c.font=Font(bold=True)

c6=[int(x) for x in cons20[:6]]
buckets=[cons20[i:i+5] for i in range(0,20,5)]
wechat=[f"【快乐8 第{target}期 参考】",
        f"数据截止 {prev['period']}；本组为方法覆盖度记录，不构成投注建议。","",
        f"一、共识20码（{len(keys29)}法得票）"," ".join(f"{n:02d}" for n in cons20),"",
        "二、分桶（4桶×5码）"]
for i,b in enumerate(buckets): wechat.append(f"{'ABCD'[i]}桶: "+" ".join(f"{n:02d}" for n in b))
wechat += ["","三、搭配参考",
        "选二: "+f"{c6[0]:02d}+{c6[1]:02d} / {c6[2]:02d}+{c6[3]:02d} / {c6[4]:02d}+{c6[5]:02d}",
        "选三: "+f"{c6[0]:02d}+{c6[1]:02d}+{c6[2]:02d} / {c6[3]:02d}+{c6[4]:02d}+{c6[5]:02d}","",
        "四、上期命中前五法·本期单独预测"]
for k,nm,h,pk in p5: wechat.append(f"{k}（上期{h}/20）: "+" ".join(f"{x:02d}" for x in pk))
if inter:
    wechat.append("五法交集: "+" ".join(f"{x:02d}" for x in inter))
else:
    wechat.append("五法无共同号码，按得票从高到低：")
    wechat += tier_lines()
wechat += ["五法并集: "+" ".join(f"{x:02d}" for x in uni),"",
        "五法≥3票: "+" ".join(f"{x:02d}" for x in sel3),"",
        "五、口径","每期独立，任选20码期望命中5.0；选二盈亏线10.53%（2元中19元），选三3.77%（2元中53元）。","",
        f"六、{len(keys29)}法逐法明细（各20码）"]
for k in keys29:
    m=last["methods"].get(k)
    if m: wechat.append(f"{k}: "+" ".join(f"{int(x):02d}" for x in m["top20"]))
wechat += ["","七、号码得票统计（80码，票数降序）"]
_vord=sorted(range(1,81),key=lambda n:(-vn29.get(n,0),n))
_dist="，".join(f"{c}票×{sum(1 for n in range(1,81) if vn29.get(n,0)==c)}号" for c in range(0,30) if any(vn29.get(n,0)==c for n in range(1,81)))
wechat.append("得票分布: "+_dist)
for i in range(0,80,16):
    wechat.append(" ".join(f"{n:02d}:{vn29.get(n,0)}" for n in _vord[i:i+16]))
vn46={}
for _k,_m in last["methods"].items():
    if _k in DISABLED: continue
    for _x in _m["top20"]: vn46[int(_x)]=vn46.get(int(_x),0)+1
n46=len(_en_last)
wechat += ["",f"八、{n46}法全码得票占比（80码，票数降序，占比=票数/{n46}）"]
_d46="，".join(f"{c}票×{sum(1 for n in range(1,81) if vn46.get(n,0)==c)}号" for c in range(0,47) if any(vn46.get(n,0)==c for n in range(1,81)))
wechat.append("得票分布: "+_d46)
_v46=sorted(range(1,81),key=lambda n:(-vn46.get(n,0),n))
for i in range(0,80,16):
    wechat.append(" ".join(f"{n:02d}:{vn46.get(n,0)}({vn46.get(n,0)/n46*100:.0f}%)" for n in _v46[i:i+16]))
wtext="\n".join(wechat)
(ROOT/f"report/微信分桶_{target}期.txt").write_text(wtext,encoding="utf-8")
ws4=wb.create_sheet("微信分桶原文")
for i,ln in enumerate(wechat): ws4.cell(row=i+1,column=1,value=ln)
ws6=wb.create_sheet(f"{n46}法全码得票")
ws6.append(["号码","票数","占比%"])
for _n in _v46: ws6.append([_n,vn46.get(_n,0),round(vn46.get(_n,0)/n46*100,1)])
for c in ws6[1]: c.font=Font(bold=True)
xlsx=ROOT/f"report/预测明细_{target}期.xlsx"; wb.save(xlsx)
print("="*72); print(wtext)
print("saved:",xlsx.name)
# 推送：唯一通道=QQ 邮箱（push_email.py，收件人写死；同任务同期一次）
# 附件：本期预测着色图 + 上期命中着色图（若上期已开奖）
try:
    import subprocess
    atts=[]
    try:
        from viz29_color import render as _render29, load_actual as _actual
        atts.append(str(_render29(int(target))))
        _prev=int(target)-1; _act=_actual(_prev)
        if _act:
            try: atts.append(str(_render29(_prev,_act)))
            except Exception as e2: print("hit chart skipped:",e2)
    except Exception as e:
        print("chart skipped:",e)
    cmd=[sys.executable,str(ROOT/"scripts/push_email.py"),
         "--project","kl8","--period",str(target),"--tag","daily"]
    for p in atts: cmd+=["--attach",p]
    subprocess.run(cmd,check=False)
except Exception as e:
    print("push skipped:",e)
json.dump(dict(prev=int(prev["period"]),recap=rec,cons20=cons20),open(ROOT/"work/audit/_recap.json","w",encoding="utf-8"),ensure_ascii=False,indent=1,default=int)
