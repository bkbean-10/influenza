# 대시보드의 추가 계산기 2개에 쓰는 모형을 만들고, 과거 자료로 성능을 확인한다. 프로젝트 폴더에서 실행한다.
#  (1) 다음 달 먹는 독감약 처방: 월말비율을 넣은 릿지 회귀 (선행지표검증.py 와 같은 방식, 코로나 기간 제외)
#  (2) 4주 뒤 급증 위험: 급증예측.py 의 랜덤포레스트를 입력이 적은 작은 모형(학령기 지표 제외, 나무 100개)으로 줄인 것
import pandas as pd,numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestClassifier as RF
X='★독감 프로젝트 분석용 데이터.xlsx'
mon=pd.read_excel(X,sheet_name='월별 통합표'); rx=mon.set_index(pd.PeriodIndex(mon['연월'],freq='M'))['먹는 독감약 처방건수'].astype(float)
w=pd.read_excel(X,sheet_name='주별 환자수',parse_dates=['주 시작일(월)']).set_index('주 시작일(월)')
y=w['전체'].astype(float)
covid=lambda i:(i>=pd.Timestamp('2020-01-01'))&(i<pd.Timestamp('2022-10-01'))

# (1) 월말비율 회귀
end=y.index+pd.Timedelta(days=6)
last4={m:y[end<=m.end_time].tail(4) for m in rx.index}
ratio=pd.Series({m:v.iloc[-1]/v.mean() for m,v in last4.items() if len(v)==4})
D=pd.DataFrame({'prev':rx.shift(1),'ratio':ratio.reindex(rx.index).shift(1),'y':rx})
D['sin']=np.sin(2*np.pi*D.index.month/12); D['cos']=np.cos(2*np.pi*D.index.month/12)
D=D.loc['2018-02':].dropna()
D=D[~((D.index>=pd.Period('2020-01','M'))&(D.index<=pd.Period('2022-09','M')))]
C=['prev','sin','cos','ratio']
def fit(tr):
    mu,sd=tr[C].mean(),tr[C].std(ddof=0)
    return mu,sd,Ridge(alpha=1).fit((tr[C]-mu)/sd,tr.y)
err=[]
for t in pd.period_range('2023-01','2025-12',freq='M'):
    mu,sd,m=fit(D[D.index<t]); err.append(abs(max(0,m.predict((D.loc[[t],C]-mu)/sd)[0])-D.y[t]))
MAE=float(np.mean(err))
mu,sd,m=fit(D)
last=rx.index[-1]
monthly={'mu':[float(v) for v in mu],'sd':[float(v) for v in sd],'coef':[float(v) for v in m.coef_],'b':float(m.intercept_),
 'mae':round(MAE),'month':(last+1).strftime('%Y-%m'),'prev':int(rx[last]),'weeks':[int(v) for v in last4[last]]}

# (2) 급증 위험
def feats():
    woy=y.index.isocalendar().week.astype(float).values
    f=pd.DataFrame({'sin':np.sin(2*np.pi*woy/52),'cos':np.cos(2*np.pi*woy/52),'woy':woy,'level':np.log(y)},index=y.index)
    for k in (1,2,4): f[f'r{k}']=np.log(y/y.shift(k))
    return f
F=feats()
target=((y.shift(-4)>=1.5*y)&(y.shift(-4)>=10000)).astype(int)
t4=y.index+pd.Timedelta(weeks=4)
usable=y.shift(-4).notna()&~covid(y.index)&~covid(t4)&F.notna().all(axis=1)
def model(tr): return RF(n_estimators=100,min_samples_leaf=3,max_features='sqrt',random_state=0,class_weight='balanced').fit(F[tr].values,target[tr])
starts=[pd.Timestamp(x) for x in ('2022-10-01','2023-07-01','2024-07-01','2025-07-01','2026-07-01')]
p=[]
for a,b in zip(starts,starts[1:]):
    te=usable&(y.index>=a)&(y.index<b)
    p.append(pd.Series(model(usable&(t4<a)).predict_proba(F[te].values)[:,1],index=y.index[te]))
p=pd.concat(p); t=target.loc[p.index].astype(bool); al=p>=0.5
score={'weeks':len(p),'surge':int(t.sum()),'caught':int((t&al).sum()),'false':int((~t&al).sum())}
final=model(usable)
def tree(e):
    t_=e.tree_
    return [[int(t_.feature[i]),round(float(t_.threshold[i]),5),int(t_.children_left[i]),int(t_.children_right[i])] if t_.children_left[i]>=0
            else round(float(t_.value[i][0][1]/t_.value[i][0].sum()),3) for i in range(t_.node_count)]
# 예시 값: 2025-10-06 주 (실제 값). 검산용으로 파이썬 확률도 함께 구한다.
ex=y.index[-1]; i=len(y)-1
surge={'trees':[tree(e) for e in final.estimators_],'score':score,'date':ex.strftime('%Y-%m-%d'),
 'y':[int(y.iloc[i-k]) for k in (0,1,2,4)]}
check={'ex_p':float(final.predict_proba(F.loc[[ex]].values)[0,1])}
if __name__=='__main__':
    print('monthly MAE',monthly['mae'],monthly['month'],monthly['prev'],monthly['weeks'])
    print('monthly fit by month (in-sample, median abs err)',pd.Series(np.abs(m.predict((D[C]-mu)/sd)-D.y),index=D.index).groupby(D.index.month).median().round().to_dict())
    print('surge',score,'example',surge['y'],check)
