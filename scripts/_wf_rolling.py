import sys, json
import numpy as np
sys.path.insert(0, r"C:\D-pan\Dpanqianyi\数据分析清单")
from kl8pred.core.data import load_history
H=load_history(); P=H.mask.astype(np.float64); N=P.shape[0]
P2=20*19/80/79; P3=20*19*18/80/79/78
def ev(t0,t1,X):
    p2=[];p3=[];h10=[];h20=[]
    for t in range(max(t0,X),min(t1,N-1)):
        cnt=P[t-X:t].sum(0); o=np.argsort(cnt)[::-1]
        p2.append(float(P[t+1,o[0]]*P[t+1,o[1]]))
        p3.append(float(P[t+1,o[0]]*P[t+1,o[1]]*P[t+1,o[2]]))
        h10.append(P[t+1,o[:10]].sum()/10); h20.append(P[t+1,o[:20]].sum()/20)
    return np.mean(p2)/P2, np.mean(p3)/P3, np.mean(h10)/0.25, np.mean(h20)/0.25, len(p2)
rows=[]
for b in range(7):
    t0=61+300*b; t1=min(t0+300,N-1)
    r75=ev(t0,t1,75); r50=ev(t0,t1,50); r100=ev(t0,t1,100)
    rows.append(dict(block=b+1,t0=t0,t1=t1,r75=list(r75),r50=list(r50),r100=list(r100)))
    print("B%d %4d-%4d | %.2f %.2f %.3f %.3f (%d) | %.2f %.3f | %.2f %.3f"%(
        b+1,t0,t1,r75[0],r75[1],r75[2],r75[3],r75[4],r50[0],r50[2],r100[0],r100[2]))
json.dump(rows,open(r"work\audit\_wf_rolling.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
