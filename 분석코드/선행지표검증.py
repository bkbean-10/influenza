# 선행지표 검증: 15쪽 방식(릿지 alpha=1, 매월 재학습)을 따라 하고, 규모 지표 결합과 코로나 제외를 비교한다.
# 프로젝트 폴더에서 실행한다.
import pandas as pd,numpy as np
from sklearn.linear_model import Ridge
X='★독감 프로젝트 분석용 데이터.xlsx'
mon=pd.read_excel(X,sheet_name='월별 통합표'); rx=mon.set_index(pd.PeriodIndex(mon['연월'],freq='M'))['먹는 독감약 처방건수'].astype(float)
w=pd.read_excel(X,sheet_name='주별 환자수',parse_dates=['주 시작일(월)']).set_index('주 시작일(월)')['전체']
rows={}
for m in rx.index:
    end=w.index+pd.Timedelta(days=6)
    v=w[(end<=m.end_time)].tail(4).values.astype(float)
    if len(v)<4: continue
    rows[m]={'월말비율':v[3]/v.mean(),'직전3주대비':v[3]/v[:3].mean(),'전주대비':v[3]/v[2]-1,'기울기':np.polyfit(range(4),v,1)[0],'마지막주':v[3],'월합계':mon.set_index('연월').loc[str(m),'독감환자수']}
f=pd.DataFrame(rows).T
D=f.shift(1)                      # 예측 월에는 직전 달 지표를 사용
D['직전처방']=rx.shift(1)
D['sin']=np.sin(2*np.pi*D.index.month/12); D['cos']=np.cos(2*np.pi*D.index.month/12)
D['y']=rx; D=D.loc['2018-02':].dropna()
covid=(D.index>=pd.Period('2020-01','M'))&(D.index<=pd.Period('2022-09','M'))
def run(cols,drop):
    base=D[~covid] if drop else D
    out={}
    for t in pd.period_range('2023-01','2025-12',freq='M'):
        tr=base[base.index<t]; c=['직전처방','sin','cos']+cols
        mu,sd=tr[c].mean(),tr[c].std(ddof=0)
        model=Ridge(alpha=1).fit((tr[c]-mu)/sd,tr.y)
        out[t]=max(0,model.predict(((D.loc[[t],c]-mu)/sd))[0])
    e=(pd.Series(out)-D.y.loc[list(out)]).abs()
    return [e[e.index.year==y].mean() for y in (2023,2024,2025)]
sets={'기준(지표 없음)':[],'월말비율':['월말비율'],'4주 기울기':['기울기'],'마지막 주 건수':['마지막주'],'월합계':['월합계'],
 '월말비율+마지막 주':['월말비율','마지막주'],'월말비율+월합계':['월말비율','월합계'],'월말비율+기울기':['월말비율','기울기'],'전주 대비':['전주대비'],'직전 3주 대비':['직전3주대비']}
for drop in (False,True):
    print('\n###','코로나 기간을 학습에서 제외' if drop else '코로나 기간 포함(15쪽 방식)')
    r=pd.DataFrame({k:run(v,drop) for k,v in sets.items()},index=['2023','2024','2025']).T
    r['3년평균']=r.mean(axis=1)
    r['기준대비 개선%']=(1-r['3년평균']/r.loc['기준(지표 없음)','3년평균'])*100
    print(r.round(0).astype(int).to_string())
ind=['월말비율','직전3주대비','전주대비','마지막주','월합계','기울기']
for name,d in [('전체',D),('코로나 제외',D[~covid])]:
    print('상관',name,len(d),d[ind].corrwith(d.y).round(2).to_dict())
