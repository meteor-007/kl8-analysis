import sys, argparse
import numpy as np
sys.path.insert(0, r"C:\D-pan\Dpanqianyi\数据分析清单")
from kl8pred.core.data import load_history
ap=argparse.ArgumentParser(); ap.add_argument("--x",type=int,default=75); ap.add_argument("--k",type=int,default=10)
a=ap.parse_args()
H=load_history(); P=H.mask.astype(float); N=P.shape[0]
cnt=P[-a.x:].sum(0); order=np.argsort(cnt)[::-1]; top=order[:a.k]
hits=[]
for t in range(max(a.x,N-500),N-1):
    c=P[t-a.x:t].sum(0); o=np.argsort(c)[::-1][:a.k]
    hits.append(P[t+1,o].sum()/a.k)
print(f"数据 {N} 期，最后一期 {H.periods[-1]}")
print(f"窗口 X={a.x}，top{a.k} 近 500 期实测命中 {np.mean(hits):.3f}/{a.k}（随机 {a.k*0.25:.1f}，lift {np.mean(hits)/0.25:.3f}）")
print("推荐：", " ".join(f"{n+1:02d}" for n in sorted(top)))
print("频次：", " ".join(f"{n+1:02d}={int(cnt[n])}" for n in top[:10]))
