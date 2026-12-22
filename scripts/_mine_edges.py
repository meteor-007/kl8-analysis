import sys, json, math
import numpy as np
sys.path.insert(0, r"C:\D-pan\Dpanqianyi\数据分析清单")
from kl8pred.core.data import load_history

H = load_history()
M = H.mask.astype(np.int32)
N = M.shape[0]
rows = []
def add(dim, rule, n, obs, exp, lift1, lift2, note=""):
    lift = obs/exp if exp else 0
    sd = math.sqrt(exp*(1-0.25)) if dim=="rate" else None
    rows.append(dict(dim=dim, rule=rule, n=n, obs=round(obs,2), exp=round(exp,2),
                     lift=round(lift,4), lift1=round(lift1,4) if lift1 is not None else None, lift2=round(lift2,4) if lift2 is not None else None, note=note))

# 1 遗漏分桶: P(下期出现 | 本期遗漏=m)
buckets = [("m=0",0,0),("m=1",1,1),("m=2",2,2),("m=3",3,3),("m=4-6",4,6),("m=7-10",7,10),("m=11-19",11,19),("m>=20",20,999)]
for label,a,b in buckets:
    tot=[0,0]; obs=[0,0]
    for x in range(80):
        col=M[:,x]; last=-1
        for t in range(N-1):
            if col[t]: last=t
            else:
                m=t-last-1
                if a<=m<=b:
                    h=0 if t<N//2 else 1
                    tot[h]+=1
                    if M[t+1,x]: obs[h]+=1
    T=sum(tot); O=sum(obs)
    if T>300:
        add("rate",f"遗漏 {label} → 下期出现率",T,O,0.25*T,obs[0]/(0.25*tot[0]) if tot[0] else 0, obs[1]/(0.25*tot[1]) if tot[1] else 0, f"n1={tot[0]},n2={tot[1]}")

# 2 和值: 上期分位 → 本期均值
S=H.draws.sum(1).astype(float); mu=S.mean()
q=np.quantile(S,[0.2,0.4,0.6,0.8])
for lab,sel in [("Q1低",S[:-1]<=q[0]),("Q5高",S[:-1]>=q[3])]:
    nxt=S[1:][sel]; n=len(nxt)
    h=n//2
    add("mean",f"上期和值{lab} → 本期和值均值",n,nxt.sum(),n*mu,nxt[:h].mean()/mu,nxt[h:].mean()/mu,f"均值{nxt.mean():.1f}")
r=np.corrcoef(S[:-1],S[1:])[0,1]
add("corr","和值 lag1 自相关",N-1,r,0,r,r,f"r={r:.3f}")

SP=(H.draws.max(1)-H.draws.min(1)).astype(float); msp=SP.mean()
q2=np.quantile(SP,[0.2,0.8])
for lab,sel in [("低",SP[:-1]<=q2[0]),("高",SP[:-1]>=q2[1])]:
    nxt=SP[1:][sel]; n=len(nxt); h=n//2
    add("mean",f"上期跨度{lab} → 本期跨度均值",n,nxt.sum(),n*msp,nxt[:h].mean()/msp,nxt[h:].mean()/msp,f"均值{nxt.mean():.1f}")
r3=np.corrcoef(SP[:-1],SP[1:])[0,1]
add("corr","跨度 lag1 自相关",N-1,r3,0,r3,r3,f"r={r3:.3f}")

# 3 重号数: 上期重号分桶 → 本期重号均值
OV=np.array([len(set(H.draws[t])&set(H.draws[t-1])) for t in range(1,N)],float)
muo=OV.mean()
for lab,sel in [("<=3",OV[:-1]<=3),(">=7",OV[:-1]>=7)]:
    nxt=OV[1:][sel]; n=len(nxt); h=n//2
    add("mean",f"上期重号{lab} → 本期重号均值",n,nxt.sum(),n*muo,nxt[:h].mean()/muo,nxt[h:].mean()/muo,f"均值{nxt.mean():.3f}")
r2=np.corrcoef(OV[:-1],OV[1:])[0,1]
add("corr","重号数 lag1 自相关",len(OV)-1,r2,0,r2,r2,f"r={r2:.3f}")

# 4 尾数转移: 上期尾数热 vs 冷 → 下期该尾号码出现率
tail=np.array([x%10 for x in range(1,81)])
CNT=np.stack([ (M[:,tail==d]).sum(1) for d in range(10)],1)  # (N,10)
for lab,cond in [("热(>=3)",CNT[:-1]>=3),("冷(<=1)",CNT[:-1]<=1)]:
    tot=0;obs=0; t1=[0,0]; o1=[0,0]
    for t in range(N-1):
        for d in range(10):
            if cond[t,d]:
                idx=np.where(tail==d)[0]
                h=0 if t<N//2 else 1
                tot+=len(idx); t1[h]+=len(idx)
                o=int(M[t+1,idx].sum()); obs+=o; o1[h]+=o
    add("rate",f"上期尾数{lab} → 下期该尾号出现率",tot,obs,0.25*tot,o1[0]/(0.25*t1[0]) if t1[0] else 0,o1[1]/(0.25*t1[1]) if t1[1] else 0)
rc=[np.corrcoef(CNT[1:,d],CNT[:-1,d])[0,1] for d in range(10)]
add("corr","尾数计数 lag1 相关(10尾均值)",9*10,np.mean(rc),0,np.mean(rc),np.mean(rc),f"r={np.mean(rc):.3f}")

# 5 连号马尔可夫
run=((M[:,:-1]&M[:,1:]).any(1)).astype(float)
p=run.mean()
n11=int(((run[:-1]==1)&(run[1:]==1)).sum()); n10=int(((run[:-1]==1)&(run[1:]==0)).sum())
add("rate","有连号 → 下期仍有连号",n11+n10,n11,(n11+n10)*p,None,None,f"P={n11/max(n11+n10,1):.3f} vs {p:.3f}")

# 6 区段转移
zone=np.array([(x-1)//10 for x in range(1,81)])
Z=np.stack([(M[:,zone==z]).sum(1) for z in range(8)],1).astype(float)
rz=[np.corrcoef(Z[1:,z],Z[:-1,z])[0,1] for z in range(8)]
add("corr","区段计数 lag1 相关(8区均值)",7*8,np.mean(rz),0,np.mean(rz),np.mean(rz),f"r={np.mean(rz):.3f}")

# 7 连出: 连续k期出现后下期出现率
for k in (1,2,3):
    tot=0;obs=0;t1=[0,0];o1=[0,0]
    for t in range(k,N-1):
        cur=M[t-k+1:t+1,:].sum(0)==k
        idx=np.where(cur)[0]
        if len(idx)==0: continue
        h=0 if t<N//2 else 1
        tot+=len(idx); t1[h]+=len(idx); o=int(M[t+1,idx].sum()); obs+=o; o1[h]+=o
    add("rate",f"连续{k}期出现 → 下期再出",tot,obs,0.25*tot,o1[0]/(0.25*t1[0]) if t1[0] else 0,o1[1]/(0.25*t1[1]) if t1[1] else 0)

# 7b 近10期热度 → 下期出现率
for lab,cond in [("热(>=4次)",lambda c:c>=4),("冷(0次)",lambda c:c==0),("温(1-3次)",lambda c:(c>=1)&(c<=3))]:
    tot=0;obs=0;t1=[0,0];o1=[0,0]
    for t in range(10,N-1):
        c=M[t-10:t,:].sum(0)
        idx=np.where(cond(c))[0]
        if len(idx)==0: continue
        h=0 if t<N//2 else 1
        tot+=len(idx); t1[h]+=len(idx); o=int(M[t+1,idx].sum()); obs+=o; o1[h]+=o
    add("rate",f"近10期{lab} → 下期出现率",tot,obs,0.25*tot,o1[0]/(0.25*t1[0]) if t1[0] else 0,o1[1]/(0.25*t1[1]) if t1[1] else 0)

# 8 出球位次(有序文件): 首球/末球
p='data\\kl8_history_ordered.txt'; ord_draws=[]
with open(p,'r',encoding='utf-8') as f:
    for line in f:
        if 'numbers:' not in line: continue
        nums=line.split('numbers:')[1].strip().split('-')
        if len(nums)==20: ord_draws.append([int(x) for x in nums])
O=np.array(ord_draws)[::-1]
first=O[:,0]; last=O[:,-1]
for nm,arr in [("首球",first),("末球",last)]:
    odd=(arr%2==1).mean(); big=(arr>=41).mean()
    h=len(arr)//2
    add("rate",f"{nm}奇数率",len(arr),int((arr%2==1).sum()),0.5*len(arr),(arr[:h]%2==1).mean()/0.5,(arr[h:]%2==1).mean()/0.5,f"P={odd:.3f}")
    add("rate",f"{nm}大数(41-80)率",len(arr),int((arr>=41).sum()),0.5*len(arr),(arr[:h]>=41).mean()/0.5,(arr[h:]>=41).mean()/0.5,f"P={big:.3f}")
h=len(first)//2
add("mean",f"首球均值(期望40.5)",len(first),first.sum(),len(first)*40.5,first[:h].mean()/40.5,first[h:].mean()/40.5,f"均值{first.mean():.2f}")

# 9 和值按7分期号取模
per=np.array(H.periods); mod=per%7
grp=[S[mod==m].mean() for m in range(7)]
add("mean","和值按7分期号取模的组均值",7,np.sum(grp),7*mu,None,None,f"min{min(grp):.0f}/max{max(grp):.0f}")

import os
os.makedirs(r"work\audit", exist_ok=True)
with open(r"work\audit\_mine_edges.md","w",encoding="utf-8") as f:
    f.write("N=%d\n"%N)
    for r in rows:
        l1="-" if r["lift1"] is None else r["lift1"]
        l2="-" if r["lift2"] is None else r["lift2"]
        f.write("|".join(str(x) for x in [r["rule"],r["n"],r["obs"],r["exp"],r["lift"],l1,l2,r["note"]])+"\n")
print("written work/audit/_mine_edges.md")
