import pandas as pd,numpy as np
from sklearn.ensemble import RandomForestClassifier as RF
w=pd.read_excel('★독감 프로젝트 분석용 데이터.xlsx',sheet_name='주별 환자수',parse_dates=['주 시작일(월)'])
w=w.set_index('주 시작일(월)')
assert (w.index.to_series().diff().dropna().dt.days==7).all()
y=w['전체'].astype(float)
school=w[['6-11세','12-17세']].sum(axis=1).astype(float)
target=((y.shift(-4)>=1.5*y)&(y.shift(-4)>=10000)).astype(int)
valid=y.shift(-4).notna()
covid=lambda i:(i>=pd.Timestamp('2020-01-01'))&(i<pd.Timestamp('2022-10-01'))
t4=w.index+pd.Timedelta(weeks=4)
usable=valid & ~covid(w.index) & ~covid(t4)
woy=w.index.isocalendar().week.astype(float).values
cal=pd.DataFrame({'sin':np.sin(2*np.pi*woy/52),'cos':np.cos(2*np.pi*woy/52),'woy':woy},index=w.index)
def feats(d):
    a=y.shift(d); s=school.shift(d)
    f=cal.copy()
    f['level']=np.log(a)
    for k in (1,2,4): f[f'r{k}']=np.log(a/a.shift(k))
    f['school_r2']=np.log(s/s.shift(2)); f['school_share']=s/a
    return f
starts=[pd.Timestamp(x) for x in ('2022-10-01','2023-07-01','2024-07-01','2025-07-01','2026-07-01')]
def run(F,thr):
    preds=[];
    for a,b in zip(starts,starts[1:]):
        base=usable & F.notna().all(axis=1).values
        tr=base&(t4<a); te=base&(w.index>=a)&(w.index<b)
        m=RF(n_estimators=500,min_samples_leaf=3,max_features='sqrt',random_state=0,class_weight='balanced').fit(F[tr],target[tr])
        preds.append(pd.Series(m.predict_proba(F[te])[:,1],index=w.index[te]))
    p=pd.concat(preds); return p, p>=thr
def rep(name,al):
    t=target.loc[al.index].astype(bool)
    tp=(t&al).sum(); fn=(t&~al).sum(); fp=(~t&al).sum()
    print(f'{name:28s} n={len(al)} surge={t.sum()} caught={tp} missed={fn} false={fp} alarms={al.sum()} recall={tp/t.sum():.0%} prec={tp/max(al.sum(),1):.0%}')
for thr in (0.3,0.5):
    print('--- thr',thr)
    rep('calendar only',run(cal,thr)[1])
    for d in (0,2,4): rep(f'RF delay {d}w',run(feats(d),thr)[1])
p,al=run(feats(0),0.5)
idx=al.index
rep('rule: rose vs last week',(y/y.shift(1)>=1.2).loc[idx])
t=target.loc[idx].astype(bool)
for a,b in zip(starts,starts[1:]):
    m=(idx>=a)&(idx<b); print(a.date(),m.sum(),'surge',t[m].sum(),'caught',(t[m]&al[m]).sum(),'false',(~t[m]&al[m]).sum())
print('2025 autumn'); print(pd.DataFrame({'y':y.loc[idx],'t':t,'p':p.round(2)}).loc['2025-09':'2025-11'])
