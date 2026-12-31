# '다음 입고 전 예상 판매량' 예측 방법 비교. 전국 주별 독감 의료이용의 증감 배수를 거래처 판매에 적용한다고 가정한다.
# 과거 자료만으로 배수를 만들고 2023~2025년을 평가한다. 프로젝트 폴더에서 실행한다.
import pandas as pd,numpy as np
w=pd.read_excel('★독감 프로젝트 분석용 데이터.xlsx',sheet_name='주별 환자수',parse_dates=['주 시작일(월)']).set_index('주 시작일(월)')['전체'].astype(float)
assert (w.index.to_series().diff().dropna().dt.days==7).all()
y=w.values; idx=w.index
covid=np.array([pd.Timestamp('2020-01-01')<=d<pd.Timestamp('2022-10-01') for d in idx])
BINS=[0,0.9,1.1,1.5,np.inf]
def bucket(r): return int(np.searchsorted(BINS,r,side='right')-1)
def cum(t,h): return y[t+1:t+h+1].sum()/y[t]          # 이번 주 대비 앞으로 h주 합계
def samples(h,end):                                    # end 이전에 결과가 끝난 주만
    return [(idx[t].month,bucket(y[t]/y[t-1]),cum(t,h)) for t in range(1,len(y)-h) if t+h<end and not covid[t-1:t+h+1].any()]
def lookup(S,month,b,q):
    for span,use_b in ((1,True),(2,True),(3,True),(6,False)):
        v=[c for m,bb,c in S if min((m-month)%12,(month-m)%12)<=span and (bb==b or not use_b)]
        if len(v)>=8: break
    return np.quantile(v,q),len(v)
if __name__=='__main__':
    test=[t for t,d in enumerate(idx) if d>=pd.Timestamp('2023-01-01')]
    for h in (1,2,3,4):
        rows=[]; cache={}
        for t in test:
            if t+h>=len(y): continue
            m=idx[t].month; key=(idx[t].year,m)
            if key not in cache: cache[key]=samples(h,next(i for i,d in enumerate(idx) if (d.year,d.month)==key))
            r=y[t]/y[t-1]; a=cum(t,h)
            rows.append({'act':a,'지금 수준 유지':h,'증가율 그대로':sum(min(r,2.5)**i for i in range(1,h+1)),
                         '과거 비슷한 때(중앙값)':lookup(cache[key],m,bucket(r),0.5)[0],'과거 비슷한 때(상위 25%)':lookup(cache[key],m,bucket(r),0.75)[0],'season':y[t]>=10000})
        d=pd.DataFrame(rows)
        for name,s in (('전체',d),('유행기(주 1만 이상)',d[d.season])):
            print(f'\n{h}주 · {name} {len(s)}건')
            for c in d.columns[1:-1]:
                e=(s[c]-s.act)/s.act
                print(f'  {c:16s} 오차 중앙값 {e.abs().median():.0%}  20% 넘게 모자람 {(e<-0.2).mean():.0%}  50% 넘게 남음 {(e>0.5).mean():.0%}')
