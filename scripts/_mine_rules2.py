import sys, json, math
import numpy as np
sys.path.insert(0, r"C:\D-pan\Dpanqianyi\数据分析清单")
from kl8pred.core.data import load_history
H=load_history(); P=H.mask.astype(np.float64); N=P.shape[0]; N0=N-300
OUT=P[1:]; MARG=P.mean(0)
def cond_stats(c):
    cp=c[:-1]; n=cp.sum()
    if n<1: return None
    r=cp@OUT/n
    h1=cp.copy(); h1[N0:]=0; h2=cp.copy(); h2[:N0]=0
    n1=h1.sum(); n2=h2.sum()
    r1=h1@OUT/n1 if n1 else None
    r2=h2@OUT/n2 if n2 else None
    return n,n1,n2,r,r1,r2
rows=[]
def scan(kind,label,c,minn=10):
    s=cond_stats(c)
    if s is None or s[0]<minn: return
    n,n1,n2,r,r1,r2=s
    inc=r/MARG
    if r1 is not None: inc1=r1/MARG
    else: inc1=np.zeros(80)
    inc2=(r2/MARG) if r2 is not None else np.zeros(80)
    m=int(np.argmax(inc1)) if n1>=10 else int(np.argmax(inc))
    rows.append(dict(kind=kind,label=label,n=int(n),n1=int(n1),n2=int(n2),m=m+1,
        rate=round(float(r[m]),3),inc=round(float(inc[m]),3),
        inc1=round(float(inc1[m]),3),inc2=round(float(inc2[m]),3)))
for a in range(80): scan("single",f"{a+1:02d} 出",P[:,a])
for a in range(80):
    pa=P[:,a]
    for b in range(a+1,80):
        c=pa*P[:,b]
        if c.sum()>=60: scan("pair",f"{a+1:02d}+{b+1:02d} 同出",c,minn=40)
for a in range(80):
    for k in (2,3,4):
        c=np.ones(N)
        for j in range(k): c*=np.concatenate([np.zeros(j),P[:N-j,a]])
        scan("streak",f"{a+1:02d} 连出{k}期",c,minn=8)
        c0=np.ones(N)
        for j in range(k): c0*=np.concatenate([np.ones(j),1-P[:N-j,a]])
        scan("absent",f"{a+1:02d} 缺席{k}期",c0,minn=8)
print("rules",len(rows))
top=sorted([r for r in rows if r["n1"]>=25], key=lambda r:-r["inc1"])
print("inc>=1.15 & n1>=25:", sum(1 for r in top if r["inc1"]>=1.15))
print("inc>=1.25 & n1>=25:", sum(1 for r in top if r["inc1"]>=1.25))
for r in top[:20]:
    print(f'{r["label"]} → {r["m"]:02d} | n={r["n"]} | 条件率={r["rate"]:.3f} | 增量={r["inc"]} | 前半增量={r["inc1"]} | 后半增量={r["inc2"]}')
json.dump(top[:200], open(r"work\audit\_rules_inc.json","w",encoding="utf-8"), ensure_ascii=False, indent=1, default=int)
