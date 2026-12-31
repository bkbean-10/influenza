# public/dashboard.html 을 분석용 데이터에서 다시 만든다. 프로젝트 폴더에서 실행한다.
import pandas as pd,numpy as np,json
X='★독감 프로젝트 분석용 데이터.xlsx'
r=pd.read_excel(X,sheet_name='지역별 월별')
months=sorted(r['연월'].unique())
pt=r.pivot(index='연월',columns='시도',values='독감환자수').loc[months]
rx=r.pivot(index='연월',columns='시도',values='먹는 독감약 처방건수').loc[months]
mon=pd.read_excel(X,sheet_name='월별 통합표')
reg={'전국':{'pt':mon['독감환자수'].astype(int).tolist(),'rx':mon['먹는 독감약 처방건수'].astype(int).tolist()}}
assert mon['연월'].tolist()==months
for s in pt.columns: reg[s]={'pt':pt[s].astype(int).tolist(),'rx':rx[s].astype(int).tolist()}
w=pd.read_excel(X,sheet_name='주별 환자수',parse_dates=['주 시작일(월)']).tail(70)
weeks=[[d.strftime('%Y-%m-%d'),int(v)] for d,v in zip(w['주 시작일(월)'],w['전체'])]
# 지역 RFM (발표 자료 지역 RFM 쪽과 같은 계산)
R=rx.loc['2025-11':'2025-12'].sum()/rx.loc['2024-11':'2024-12'].sum(); M=rx.loc['2023-01':'2025-12'].sum()
hi=lambda v:np.ceil(v.rank(method='min')/len(v)*3)==3
names={(True,True):'우선 확보',(False,True):'규모 관리',(True,False):'증가 주시',(False,False):'기본 관리'}
rfm=[{'name':s,'R':round(float(R[s]),2),'M':int(M[s]),'g':names[(bool(hi(R)[s]),bool(hi(M)[s]))]} for s in pt.columns]
# 시도 경계(통계청 2013, southkorea/southkorea-maps) -> SVG 경로
import math
geo=json.load(open('분석코드/시도경계_통계청2013.json',encoding='utf-8'))
short={'서울특별시':'서울','부산광역시':'부산','대구광역시':'대구','인천광역시':'인천','광주광역시':'광주','대전광역시':'대전','울산광역시':'울산','세종특별자치시':'세종','경기도':'경기','강원도':'강원','충청북도':'충북','충청남도':'충남','전라북도':'전북','전라남도':'전남','경상북도':'경북','경상남도':'경남','제주특별자치도':'제주'}
polys={short[ft['properties']['name']]:(ft['geometry']['coordinates'] if ft['geometry']['type']=='MultiPolygon' else [ft['geometry']['coordinates']]) for ft in geo['features']}
assert sorted(polys)==sorted(pt.columns)
K=math.cos(math.radians(36))
xs=[p[0]*K for v in polys.values() for poly in v for ring in poly for p in ring]; ys=[p[1] for v in polys.values() for poly in v for ring in poly for p in ring]
W=600; sc=(W-10)/(max(xs)-min(xs)); H=round((max(ys)-min(ys))*sc+10)
tx=lambda p:(round((p[0]*K-min(xs))*sc+5,1),round((max(ys)-p[1])*sc+5,1))
def area_center(ring):
    pts=[tx(p) for p in ring]; a=cx=cy=0
    for (x0,y0),(x1,y1) in zip(pts,pts[1:]+pts[:1]):
        c=x0*y1-x1*y0; a+=c; cx+=(x0+x1)*c; cy+=(y0+y1)*c
    return abs(a/2),cx/(3*a),cy/(3*a)
shapes={}
for n,v in polys.items():
    d=''.join('M'+'L'.join('%g %g'%tx(p) for p in ring)+'Z' for poly in v for ring in poly)
    _,x,y=max(area_center(poly[0]) for poly in v)
    shapes[n]={'d':d,'x':round(x,1),'y':round(y,1)}
# 다음 입고 전 판매량 배수표 (판매량예측검증.py 와 같은 계산)
import sys; sys.path.insert(0,'분석코드')
import 판매량예측검증 as F
S={h:F.samples(h,len(F.y)) for h in (1,2,3,4)}
fc=[[[[round(float(F.lookup(S[h],m,b,q)[0]),3) for q in (0.5,0.75)] for h in (1,2,3,4)] for b in range(4)] for m in range(1,13)]
import 추가계산기 as E
data=json.dumps({'mo':E.monthly,'sg':E.surge,'fc':fc,'geo':{'w':W,'h':H,'shapes':shapes},'months':months,'regions':reg,'weeks':weeks,'rfm':rfm},ensure_ascii=False,separators=(',',':'))
tpl=open('분석코드/대시보드_틀.html',encoding='utf-8').read()
assert tpl.count('/*DATA*/null')==1
open('public/dashboard.html','w',encoding='utf-8').write(tpl.replace('/*DATA*/null',data))
print('public/dashboard.html',len(data))
