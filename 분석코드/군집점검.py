# 약 군집(겨울 집중형) 선정 기준 점검. 프로젝트 폴더에서 실행한다.
# 대상: 8개 연도 모두 처방 1,000건 이상인 성분코드 (발표 자료의 558개와 개수가 같음)
import pandas as pd,numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
d=pd.read_excel('★독감 프로젝트 분석용 데이터.xlsx',sheet_name='약별 월별처방',dtype={'성분코드':str}).set_index('성분코드')
m=d.iloc[:,1:].fillna(0)
ALL=range(2018,2026)
yr=pd.DataFrame({y:m[[f'{y}-{i:02d}' for i in range(1,13)]].sum(axis=1) for y in ALL})
keep=yr.index[(yr>=1000).all(axis=1)]
def profile(years):
    sh=[m.loc[keep,[f'{y}-{i:02d}' for i in range(1,13)]].values/yr.loc[keep,[y]].values for y in years]
    return pd.DataFrame(np.mean(sh,axis=0),index=keep)
def cluster(P,k=2):
    l=KMeans(k,n_init=20,random_state=0).fit_predict(P.values)
    win=[P[l==i][[10,11,0]].mean().sum() for i in range(k)]
    return l,pd.Series(l==int(np.argmax(win)),index=keep)
P=profile(ALL); base=cluster(P)[1]
print('대상',len(keep),'겨울 집중형',base.sum())
for k in (2,3,4):
    l,w=cluster(P,k); print(f'묶음 {k}개: 구분도 {silhouette_score(P,l):.2f}, 크기 {np.bincount(l)}, 겨울형 {w.sum()}, 기존과 겹침 {(w&base).sum()}')
for name,years in [('코로나 연도 제외',[2018,2019,2023,2024,2025]),('2018~2019만',[2018,2019]),('2023~2025만',[2023,2024,2025])]:
    w=cluster(profile(years))[1]; print(f'{name}: 겨울형 {w.sum()}, 기존과 겹침 {(w&base).sum()}')
share=P[[10,11,0]].sum(axis=1)
print('11~1월 비중 중앙값: 겨울형 %.1f%%, 나머지 %.1f%%'%(share[base].median()*100,share[~base].median()*100))
