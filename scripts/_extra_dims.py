import sys, json
from datetime import datetime
import numpy as np
sys.path.insert(0, r"C:\D-pan\Dpanqianyi\数据分析清单")
from kl8pred.core.data import load_history
H=load_history(); P=H.mask.astype(np.float64); N=P.shape[0]; periods=list(H.periods)
per_o=[];O=[];D=[]
for line in open(r"data\kl8_history_ordered.txt",encoding="utf-8"):
    if "numbers:" not in line: continue
    d=line.split(",")[0].replace("date:","")
    p=int(line.split("period:")[1].split(",")[0])
    O.append([int(x) for x in line.split("numbers:")[1].strip().split("-")]); D.append(d); per_o.append(p)
O=np.array(O);D=np.array(D)
idx=np.searchsorted(periods,per_o); ok=[i for i in range(len(per_o)) if idx[i]<N and periods[idx[i]]==per_o[i]]
O=O[ok];D=D[ok];per=np.array(per_o)[ok]
S=O.sum(1); odd=(O%2==1).sum(1); big=(O>=41).sum(1)
dates=[datetime.strptime(x,"%Y-%m-%d") for x in D]
mon=np.array([d.month for d in dates]); dom=np.array([d.day for d in dates]); ptail=per%10
def anova(arr,g):
    vals=[arr[g==k] for k in np.unique(g)]
    gm=arr.mean(); ssb=sum(len(v)*(v.mean()-gm)**2 for v in vals); ssw=sum(((v-v.mean())**2).sum() for v in vals)
    return float((ssb/(len(vals)-1))/(ssw/(len(arr)-len(vals))))
print("月份 sum F=%.2f odd F=%.2f big F=%.2f"%(anova(S,mon),anova(odd,mon),anova(big,mon)))
print("日  sum F=%.2f odd F=%.2f"%(anova(S,dom),anova(odd,dom)))
print("期号尾 sum F=%.2f odd F=%.2f"%(anova(S,ptail),anova(odd,ptail)))

# 期内位置依赖：奇偶 MI（190 对），置换零分布
par=(O%2==1).astype(int)
def mi(a,b):
    tab=np.zeros((2,2))
    for i in range(2):
        for j in range(2): tab[i,j]=((a==i)&(b==j)).sum()
    tab=tab/tab.sum(); pa=tab.sum(1); pb=tab.sum(0); out=0.0
    for i in range(2):
        for j in range(2):
            if tab[i,j]>0: out+=tab[i,j]*np.log2(tab[i,j]/(pa[i]*pb[j]))
    return out
mis=[mi(par[:,p],par[:,q]) for p in range(20) for q in range(p+1,20)]
rng=np.random.default_rng(0); nullmax=[]
for _ in range(500):
    perm=np.array([rng.permutation(r) for r in par])
    nullmax.append(max(mi(perm[:,p],perm[:,q]) for p in range(20) for q in range(p+1,20)))
print("parity MI: max=%.5f mean=%.5f | null max q95=%.5f p=%.3f"%(
    max(mis),np.mean(mis),np.quantile(nullmax,0.95),np.mean(np.array(nullmax)>=max(mis))))
# 相邻位置大小差方向
d=np.diff(O,axis=1)
print("P(下一球>上一球)=%.4f (期望0.5)"%( (d>0).mean()))
# 奇偶交替率
alt=(np.diff(O,axis=1)>0)  # placeholder
alt=(np.diff(par,axis=1)!=0).mean()
print("相邻位置奇偶交替率=%.4f (期望~0.5)"%alt)
# 第1球 vs 第20球 奇偶/大小联合
for nm,arr in [("par",par),("big",(O>=41).astype(int))]:
    a,b=arr[:,0],arr[:,19]; tab=np.zeros((2,2))
    for i in range(2):
        for j in range(2): tab[i,j]=((a==i)&(b==j)).sum()
    n=tab.sum(); row=tab.sum(1); col=tab.sum(0)
    chi=float(sum((tab[i,j]-row[i]*col[j]/n)**2/(row[i]*col[j]/n) for i in range(2) for j in range(2)))
    print("第1球vs第20球 %s chi2=%.2f"%(nm,chi))
json.dump(dict(mi_max=float(max(mis)),mi_null_q95=float(np.quantile(nullmax,0.95))),
          open(r"work\audit\_extra_dims.json","w",encoding="utf-8"),ensure_ascii=False,indent=1)
