import sys, json
import numpy as np
sys.path.insert(0, r"C:\D-pan\Dpanqianyi\数据分析清单")
from kl8pred.core.data import load_history
H=load_history(); P=H.mask.astype(np.float64); N=P.shape[0]; N0=N-300
OUT=P[1:]; MARG=P.mean(0)
rules=[]
def scan(label,c,minn):
    cp=c[:-1]; n=cp.sum()
    if n<minn: return
    r=cp@OUT/n; inc=r/MARG
    h1=cp.copy(); h1[N0:]=0; h2=cp.copy(); h2[:N0]=0
    n1=h1.sum(); n2=h2.sum()
    inc1=(h1@OUT/n1/MARG) if n1 else np.zeros(80)
    inc2=(h2@OUT/n2/MARG) if n2 else np.zeros(80)
    m=int(np.argmax(inc1)) if n1>=10 else int(np.argmax(inc))
    rules.append(dict(label=label,c=c,m=m,n=int(n),inc=float(inc[m]),inc1=float(inc1[m]),inc2=float(inc2[m])))
for a in range(80): scan(f"{a+1:02d} 出",P[:,a],10)
for a in range(80):
    for b in range(a+1,80):
        c=P[:,a]*P[:,b]
        if c.sum()>=60: scan(f"{a+1:02d}+{b+1:02d} 同出",c,40)
for a in range(80):
    for k in (2,3,4):
        c=np.ones(N)
        for j in range(k): c*=np.concatenate([np.zeros(j),P[:N-j,a]])
        scan(f"{a+1:02d} 连出{k}期",c,8)
        c0=np.ones(N)
        for j in range(k): c0*=np.concatenate([np.ones(j),1-P[:N-j,a]])
        scan(f"{a+1:02d} 缺席{k}期",c0,8)
# 7 块 walk-forward：条件在块内，结果在块内命中率 / 该号边际
B=7; bs=N//B
def block_lifts(r):
    m=r["m"]; cp=r["c"][:-1]; out=OUT[:,m]
    lifts=[]
    for b in range(B):
        lo,hi=b*bs,min((b+1)*bs,N-1)
        n=cp[lo:hi].sum()
        if n<5: lifts.append(None); continue
        lifts.append(round(float(out[lo:hi]@cp[lo:hi]/n/MARG[m]),2))
    return lifts
print("DBG rules=",len(rules), flush=True)
top=sorted([r for r in rules if r["n"]>=30],key=lambda r:-r["inc1"])[:12]
print("DBG top=",len(top), [ (r["label"], round(r["inc1"],2), r["n"]) for r in top ], flush=True)
for r in top:
    if r["n"]>=25:
        bl=block_lifts(r)
        good=sum(1 for x in bl if x is not None and x>=1.3)
        print(f'{r["label"]} -> {r["m"]:02d} | n={r["n"]} | inc={r["inc"]:.2f} H1={r["inc1"]:.2f} H2={r["inc2"]:.2f} | 7块={bl} | >=1.3块数={good}')
