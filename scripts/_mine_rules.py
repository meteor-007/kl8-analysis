import sys, json, math
import numpy as np
sys.path.insert(0, r"C:\D-pan\Dpanqianyi\数据分析清单")
from kl8pred.core.data import load_history

H = load_history()
P = H.mask.astype(np.float64)
N = P.shape[0]
N0 = N - 300
OUT = P[1:]                 # outcome at t+1
def split_stats(c):
    cp = c[:-1]
    h1 = cp.copy(); h1[N0:] = 0
    h2 = cp.copy(); h2[:N0] = 0
    n1 = h1.sum(); n2 = h2.sum()
    r1 = (h1 @ OUT)/n1 if n1 else np.zeros(80)
    r2 = (h2 @ OUT)/n2 if n2 else np.zeros(80)
    return n1, n2, r1, r2

rows = []
def scan(kind, label, c, min_n=15):
    cp = c[:-1]; n = cp.sum()
    if n < min_n: return
    n1, n2, r1, r2 = split_stats(c)
    if n1 < 1: return
    full = cp @ OUT / n
    m = int(np.argmax(r1)) if n1 >= 15 else int(np.argmax(full))
    lift = full[m]/0.25
    l1 = r1[m]/0.25; l2 = r2[m]/0.25 if n2 else 0
    top = np.argsort(full)[::-1][:3]
    rows.append(dict(kind=kind, label=label, n=int(n), n1=int(n1), n2=int(n2),
                     m=int(m+1), lift=round(float(lift),3), l1=round(float(l1),3), l2=round(float(l2),3),
                     top=[(int(i+1), round(float(full[i]/0.25),2)) for i in top],
                     m2=int(np.argmax(r2)+1) if n2 else 0, l2_alt=round(float(r2.max()/0.25),2) if n2 else 0))

# 1 单号出现
for a in range(80):
    scan("single", f"{a+1:02d} 出", P[:,a])
# 2 双号同出
for a in range(80):
    pa = P[:,a]
    for b in range(a+1,80):
        c = pa*P[:,b]
        if c.sum() >= 60:
            scan("pair", f"{a+1:02d}+{b+1:02d} 同出", c, min_n=40)
# 3 连出 k 期 / 缺席 k 期
for a in range(80):
    for k in (2,3,4):
        c = np.ones(N)
        for j in range(k):
            c *= np.concatenate([np.zeros(j), P[:N-j,a]])
        scan("streak", f"{a+1:02d} 连出{k}期", c, min_n=8)
        c0 = np.ones(N)
        for j in range(k):
            c0 *= np.concatenate([np.ones(j), 1-P[:N-j,a]])
        scan("absent", f"{a+1:02d} 缺席{k}期", c0, min_n=8)

print("rules:", len(rows))
# OOS 幸存者
surv = [r for r in rows if r["n1"]>=15 and r["n2"]>=8 and r["l1"]>=1.25 and r["l2"]>=1.05]
print("survivors:", len(surv))
surv.sort(key=lambda r:-r["l2"])
# Top20 by H1
rows_h1 = sorted([r for r in rows if r["n1"]>=15], key=lambda r:-r["l1"])[:20]

def fmt(r):
    return f'{r["label"]} → {r["m"]:02d} | n={r["n"]} | lift={r["lift"]} | H1={r["l1"]} | H2={r["l2"]} | top3={r["top"]}'

out = dict(n_rules=len(rows), n_surv=len(surv),
           survivors=[fmt(r) for r in surv[:15]],
           top20=[fmt(r) for r in rows_h1])
import os
os.makedirs(r"work\audit", exist_ok=True)
json.dump(out, open(r"work\audit\_rules_scan.json","w",encoding="utf-8"), ensure_ascii=False, indent=1, default=int)

# 用户四个例子
def example(a_list, k=None, absent=None):
    c = np.ones(N)
    if k:
        for j in range(k):
            c *= np.concatenate([np.zeros(j), P[:N-j, a_list[0]-1]])
        lab = f"{a_list[0]:02d} 连出{k}期"
    elif absent:
        for j in range(absent):
            c *= np.concatenate([np.ones(j), 1-P[:N-j, a_list[0]-1]])
        lab = f"{a_list[0]:02d} 缺席{absent}期"
    else:
        for a in a_list: c *= P[:,a-1]
        lab = "+".join(f"{a:02d}" for a in a_list)
    cp = c[:-1]; n = int(cp.sum())
    r = cp @ OUT / n
    idx = np.argsort(r)[::-1][:5]
    return lab, n, [(int(i+1), round(float(r[i]*100),1), round(float(r[i]/0.25),2)) for i in idx]


# 零假设校准
def bsurv(n, th=1.05):
    if n<=0: return 0.0
    k=math.ceil(th*0.25*n)
    if k>n: return 0.0
    if n>=60:
        mu=n*0.25; sd=math.sqrt(n*0.25*0.75)
        return 0.5*math.erfc(((k-0.5)-mu)/(sd*math.sqrt(2)))
    return sum(math.comb(n,i)*0.25**i*0.75**(n-i) for i in range(k,n+1))
null_exp=float(np.mean([bsurv(r["n2"]) for r in rows if r["n2"]>=8]))
strong=[r for r in rows if r["n1"]>=30 and r["l1"]>=1.5]
print("null_expect", round(null_exp,3), "strong", len(strong),
      "strong_mean_l2", round(float(np.mean([r["l2"] for r in strong])),3) if strong else 0,
      "strong_l2>=1.25", sum(1 for r in strong if r["l2"]>=1.25))
top_stable=sorted([r for r in rows if r["n1"]>=40], key=lambda r:-r["l1"])[:15]
for r in top_stable: print("TOP", fmt(r))
ex = [example([1]), example([1,2]), example([1],k=3), example([1],absent=5), example([40],k=3), example([40,41])]
for lab,n,top in ex:
    print(f"EX {lab} (n={n}): " + ", ".join(f"{m:02d}:{p}% lift{l}" for m,p,l in top))
json.dump(dict(n_rules=len(rows), n_surv=len(surv), examples=[(lab,n,top) for lab,n,top in ex],
               survivors=out["survivors"], top20=out["top20"]),
          open(r"work\audit\_rules_scan.json","w",encoding="utf-8"), ensure_ascii=False, indent=1, default=int)
print("done")
