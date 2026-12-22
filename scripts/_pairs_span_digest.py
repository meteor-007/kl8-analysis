"""同出/跨度搭配：补充统计量摘要（供报告取数）。"""
import sys; sys.dont_write_bytecode = True
import json, math
import numpy as np
from pathlib import Path
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
rows = []
for line in (ROOT / "data/kl8_history_unordered.txt").read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line:
        continue
    d = dict(p.split(":", 1) for p in line.split(","))
    rows.append((int(d["period"]), np.array(sorted(int(x) for x in d["numbers"].split("-")))))
rows.sort()
D = np.stack([r[1] for r in rows]); N = len(D)
M = np.zeros((N, 80), np.int8)
for i, d in enumerate(D):
    M[i, d - 1] = 1
J = json.loads((ROOT / "work/audit/_pairs_span.json").read_text(encoding="utf-8"))

PAIR_LIST = [(a, b) for a in range(1, 81) for b in range(a + 1, 81)]
PA_A = np.array([a - 1 for a, b in PAIR_LIST])
PA_B = np.array([b - 1 for a, b in PAIR_LIST])
W300 = 300
p2 = 190 / 3160


def pair_counts(lo, hi):
    A = M[lo:hi][:, PA_A]; B = M[lo:hi][:, PA_B]
    return (A & B).sum(0)


for name, lo, hi in (("last300", N - 300, N), ("full", 0, N)):
    c = pair_counts(lo, hi); W = hi - lo
    z = (c - W * p2) / math.sqrt(W * p2 * (1 - p2))
    print(f"\n== {name} pairs: mean {c.mean():.2f} sd {c.std(ddof=1):.2f} min {c.min()} max {c.max()} "
          f"| z>2 {(z>2).sum()} z>3 {(z>3).sum()} zmax {z.max():.2f} "
          f"expected>2 {3160*0.0228:.0f} expected>3 {3160*0.00135:.1f}")
    for i in np.argsort(-c)[:12]:
        print(f"   {PAIR_LIST[i][0]:02d}+{PAIR_LIST[i][1]:02d} n={c[i]} z={z[i]:+.2f}")


def diff_counts(lo, hi):
    out = {}
    for dd in range(1, 80):
        a = np.arange(80 - dd); b = a + dd
        out[dd] = int((M[lo:hi][:, a] & M[lo:hi][:, b]).sum())
    return out


c300 = diff_counts(N - 300, N); cf = diff_counts(0, N)
z300 = {dd: (c300[dd] - 300 * 190 * (80 - dd) / 3160) / math.sqrt(300 * 190 * (80 - dd) / 3160 * 0.94) for dd in c300}
zf = {dd: (cf[dd] - N * 190 * (80 - dd) / 3160) / math.sqrt(N * 190 * (80 - dd) / 3160 * 0.94) for dd in cf}
k = sorted(z300)
print("\n== diff z corr(300, full) r=%.3f" % np.corrcoef([z300[d] for d in k], [zf[d] for d in k])[0, 1])
for dd in (42, 12, 71, 48, 21, 30, 3, 65):
    print(f"   d={dd:2d} obs300={c300[dd]:5d} exp300={300*190*(80-dd)/3160:7.1f} z300={z300[dd]:+.2f} | "
          f"obsFull={cf[dd]:6d} expFull={N*190*(80-dd)/3160:8.1f} zFull={zf[dd]:+.2f}")

big = (D > 40).sum(1)
ss = np.array([math.comb(int(x), 2) + math.comb(20 - int(x), 2) for x in big], float)
kk = np.arange(21); pv = stats.hypergeom(80, 40, 20).pmf(kk)
exp_ss = float((np.array([math.comb(int(x), 2) + math.comb(20 - int(x), 2) for x in kk]) * pv).sum())
print("\n== same-size pairs: obs mean %.2f exp %.2f diff %+.2f | big var %.3f hyper var %.3f"
      % (ss.mean(), exp_ss, ss.mean() - exp_ss, big.var(ddof=1), (kk**2 * pv).sum() - ((kk * pv).sum()) ** 2))


def trans_cond(lo, hi, reps=400, seed=7):
    Mr, Mn = M[lo:hi - 1], M[lo + 1:hi]
    na = Mr.sum(0).astype(float); pb = Mn.mean(0)
    nab = Mr.T.astype(float) @ Mn.astype(float)
    den = np.sqrt(na[:, None] * pb[None, :] * (1 - pb[None, :]))
    zc = (nab - na[:, None] * pb[None, :]) / den
    obs = np.abs(zc).max()
    rng = np.random.default_rng(seed)
    mx = []
    for _ in range(reps):
        perm = rng.permutation(len(Mn))
        nb = Mr.T.astype(float) @ Mn[perm].astype(float)
        mx.append(np.abs((nb - na[:, None] * pb[None, :]) / den).max())
    mx = np.array(mx)
    return obs, mx, zc, na, pb, nab


for name, lo, hi in (("last300", N - 300, N), ("full", 0, N)):
    obs, mx, zc, na, pb, nab = trans_cond(lo, hi)
    print(f"\n== trans-cond {name}: max|z_cond| obs {obs:.2f} null q95 {np.quantile(mx,.95):.2f} "
          f"q99 {np.quantile(mx,.99):.2f} p={(mx>=obs).mean():.3f}")
    if name == "full":
        i, j = np.unravel_index(np.abs(zc).argmax(), zc.shape)
        print(f"   top cond cell {i+1}->{j+1}: nab={nab[i,j]:.0f} na={na[i]:.0f} pb={pb[j]:.3f} z={zc[i,j]:+.2f}")

cp = pair_counts(N - 300, N)
z = (cp - W300 * p2) / math.sqrt(W300 * p2 * (1 - p2))
print("\n== top 15 pairs by z (last300)")
for i in np.argsort(-z)[:15]:
    print(f"   {PAIR_LIST[i][0]:02d}+{PAIR_LIST[i][1]:02d} n={cp[i]} z={z[i]:+.2f} lift={cp[i]/(W300*p2):.2f}")
print("\n== stored blocks (last300)")
print(json.dumps({k: J["last300"][k] for k in ("triples", "trans", "stick")}, ensure_ascii=False)[:1500])
