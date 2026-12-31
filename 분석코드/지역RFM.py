import pandas as pd,numpy as np
r=pd.read_excel('★독감 프로젝트 분석용 데이터.xlsx',sheet_name='지역별 월별')
p=r.pivot(index='연월',columns='시도',values='먹는 독감약 처방건수')
q=p.loc['2023-01':'2025-12']; assert len(q)==36
t=pd.DataFrame({'R':p.loc['2025-11':'2025-12'].sum()/p.loc['2024-11':'2024-12'].sum(),
 'F':(q>q.mean()).sum(),'M':q.sum()})
for c in 'RFM': t[c+'s']=np.ceil(t[c].rank(method='min')/len(t)*3).astype(int)
t['sum']=t.Rs+t.Fs+t.Ms
print(t.sort_values(['sum','M'],ascending=False).to_string())
