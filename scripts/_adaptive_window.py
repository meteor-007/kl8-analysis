import sys, json
from datetime import datetime
import numpy as np
sys.path.insert(0, r"C:\D-pan\Dpanqianyi\数据分析清单")
from kl8pred.core.data import load_history
H=load_history(); P=H.mask.astype(np.float64); N=P.shape[0]; periods=list(H.periods)

per_o=[]; O=[]; D=[]
for line in open(r"data\kl8_history_ordered.txt",encoding="utf-8"):
    if "numbers:" not in line: continue
    d=line.split(",")[0].replace("date:","")
    p=int(line.split("period:")[1].split(",")[0])
    nums=[int(x) for x in line.split("numbers:")[1].strip().split("-")]
    per_o.append(p); D.append(d); O.append(nums)
O=np.array(O); D=np.array(D)
idx=np.searchsorted(periods, per_o)
ok=[i for i in range(len(per_o)) if idx[i]<N and periods[idx[i]]==per_o[i]]
print("aligned", len(ok), "of", len(per_o))
O=O[ok]; D=D[ok]; P_o=P[[idx[i] for i in ok]]

# ---- A. 位次 ----
rep={}
chi_pos=[]
for p in range(20):
    cnt=np.bincount(O[:,p]-1,minlength=80); e=cnt.sum()/80
    chi=float(((cnt-e)**2/e).sum()); chi_pos.append(chi)
rep["pos80chi2"]=[round(x,1) for x in chi_pos]
print("pos chi2 min/max:", round(min(chi_pos),1), round(max(chi_pos),1), "(df79 5%=100.8 1%=113)")
pchi=[]; bchi=[]
for p in range(20):
    for nm,arr in [("par",(O[:,p]%2==1).astype(int)),("big",(O[:,p]>=41).astype(int))]:
        a,b=arr[:-1],arr[1:]; tab=np.zeros((2,2))
        for i in range(2):
            for j in range(2): tab[i,j]=((a==i)&(b==j)).sum()
        n=tab.sum(); row=tab.sum(1); col=tab.sum(0)
        chi=float(sum((tab[i,j]-row[i]*col[j]/n)**2/(row[i]*col[j]/n) for i in range(2) for j in range(2)))
        (pchi if nm=="par" else bchi).append(chi)
print("parity trans max", round(max(pchi),2), "#>3.84", sum(1 for x in pchi if x>3.84), "/20")
print("big trans max", round(max(bchi),2), "#>3.84", sum(1 for x in bchi if x>3.84), "/20")

# ---- B. 星期 ----
S=P_o@np.arange(1,81); odd=P_o@((np.arange(1,81)%2==1).astype(int))
zones=np.stack([(P_o[:,(np.arange(1,81)-1)//10==z]).sum(1) for z in range(8)],1)
wd=np.array([datetime.strptime(d,"%Y-%m-%d").weekday() for d in D])
print("weekday counts", np.bincount(wd).tolist())
def anova(arr):
    groups=[arr[wd==w] for w in range(7)]
    gm=arr.mean(); ssb=sum(len(g)*(g.mean()-gm)**2 for g in groups); ssw=sum(((g-g.mean())**2).sum() for g in groups)
    return float((ssb/6)/(ssw/(len(arr)-7)))
print("sum by weekday F=%.2f"%anova(S), " odd F=%.2f"%anova(odd))
tab=np.zeros((7,8))
for w in range(7): tab[w]=zones[wd==w].sum(0)
e=tab.sum(1,keepdims=True)*tab.sum(0,keepdims=True)/tab.sum()
print("zone x weekday chi2=%.1f df42"%(((tab-e)**2/e).sum()))

# ---- C. 自适应窗口 ----
Xs=[10,15,20,30,40,50,75,100,150,200,300]
hit_arr=np.zeros((N,len(Xs)))
for i,X in enumerate(Xs):
    for t in range(X,N-1):
        cnt=P[t-X:t].sum(0); top=np.argsort(cnt)[::-1][:20]
        hit_arr[t,i]=P[t+1,top].sum()
ev=slice(500,N-1)
print("=== 固定窗口（评估 %d 期）==="%(N-1-500))
fixed={}
for i,X in enumerate(Xs):
    m=float(hit_arr[ev,i].mean()); fixed[X]=round(m,3)
    print(f"X={X:3d} hits={m:.3f}")
L=20; meta=np.full(N,np.nan); pick=np.zeros(len(Xs),int)
for t in range(500,N-1):
    perf=hit_arr[t-L:t,:].mean(0); j=int(np.argmax(perf)); pick[j]+=1; meta[t]=hit_arr[t,j]
mask=~np.isnan(meta)
mmeta=float(meta[mask].mean())
print("meta hits=%.3f"%mmeta, "picks:", {Xs[i]:int(pick[i]) for i in range(len(Xs)) if pick[i]>0})
json.dump(dict(pos_chi2=rep, parity_max=max(pchi), big_max=max(bchi), sumF=anova(S), oddF=anova(odd),
               fixed=fixed, meta=mmeta, pick={str(Xs[i]):int(pick[i]) for i in range(len(Xs))}),
          open(r"work\audit\_adaptive_window.json","w",encoding="utf-8"), ensure_ascii=False, indent=1)
print("done")
