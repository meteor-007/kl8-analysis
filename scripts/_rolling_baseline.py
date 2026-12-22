import sys, json
import numpy as np
sys.path.insert(0, r"C:\D-pan\Dpanqianyi\数据分析清单")
from kl8pred.core.data import load_history
H=load_history(); P=H.mask.astype(np.float64); N=P.shape[0]
P2=20*19/80/79; P3=20*19*18/80/79/78
print("baseline pair2=%.4f%% triple3=%.4f%%"%(P2*100,P3*100))
rows=[]
for X in [50,75,100,150,300]:
    for K in [10,15,20,25,30]:
        hit=[];p2=[];p3=[]
        for t in range(X,N-1):
            cnt=P[t-X:t].sum(0); order=np.argsort(cnt)[::-1]
            top=order[:K]
            hit.append(P[t+1,top].sum()/K)
            p2.append(float(P[t+1,order[0]]*P[t+1,order[1]]))
            p3.append(float(P[t+1,order[0]]*P[t+1,order[1]]*P[t+1,order[2]]))
        rows.append(dict(X=X,K=K,n=len(hit),hit=float(np.mean(hit)),p2=float(np.mean(p2)),p3=float(np.mean(p3)),
                         lift=float(np.mean(hit)/0.25),lift2=float(np.mean(p2)/P2),lift3=float(np.mean(p3)/P3)))
for r in rows:
    print("X=%3d K=%2d hit=%.3f lift=%.3f | 选二 lift=%.3f | 选三 lift=%.3f"%(r["X"],r["K"],r["hit"],r["lift"],r["lift2"],r["lift3"]))
json.dump(rows,open(r"work\audit\_rolling_baseline.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
# 名单：X=75,K=10 的最近一期推荐
X=75;K=10
cnt=P[-X:].sum(0); order=np.argsort(cnt)[::-1][:K]+1
print("X=75 top10:", order.tolist())
