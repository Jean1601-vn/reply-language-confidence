"""Mo phong co mau (muc 4.6 cua bai bao). Chay: python mo_phong_co_mau.py (vai phut)."""
import numpy as np, pandas as pd
from scipy import stats as st
def mp(rng,eff,sd,acc,n=642,M=5,rho=.3,reps=2000):
    p=np.zeros(reps);eq=np.zeros(reps);K=0;cut=np.quantile(rng.normal(0,1,200000)+rng.normal(0,.6,200000),acc)
    for i in range(reps):
        diff=rng.normal(0,1,n); sh=rng.normal(0,sd*rho**.5,n)
        w=(diff[:,None]+rng.normal(0,.6,(n,M))>=cut)&(diff[:,None]+rng.normal(0,.6,(n,M))>=cut)
        d=eff+sh[:,None]+rng.normal(0,sd*(1-rho)**.5,(n,M)); k_=w.sum(0); mm=(d*w).sum(0)/k_; K+=k_.mean()/reps
        inf=((d-mm)*w/k_/M).sum(1)[w.any(1)]; G=len(inf); se=np.sqrt((inf**2).sum()*G/(G-1)); e=mm.mean()
        p[i]=2*st.t.sf(abs(e/se),G-1); q9=st.t.ppf(.95,G-1)*se; eq[i]=(e-q9>-5)&(e+q9<5)
    return 100*(p<.05).mean(),100*(eq.astype(bool)&(p>=.05)).mean(),K
rng=np.random.default_rng(642); rows=[]
for M in (3,5):
  for acc in (.65,.80):
    for sd in (15,25):
        a0=mp(rng,0,sd,acc,M=M); b1=mp(rng,5,sd,acc,M=M); rows.append((M,acc,sd,round(a0[2]),round(a0[0],1),round(a0[1],1),round(b1[0],1)))
print(pd.DataFrame(rows,columns=["mo hinh","dung","SD","cap","bao nham","verdict tuong duong","phat hien 5"]).to_string(index=False))
