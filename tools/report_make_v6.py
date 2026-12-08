import copy, docx
from docx.text.paragraph import Paragraph
from docx.oxml.ns import qn
d=docx.Document('중간보고서_202103005_이재웅_v5.docx')
def one(pred):
    ps=[p for p in d.paragraphs if pred(p.text)]
    assert len(ps)==1,(len(ps)); return ps[0]
def rep(p, old, new):
    assert p.text.count(old)==1,(old,p.text[:50])
    for r in p.runs:
        if old in r.text: r.text=r.text.replace(old,new); return
    t=p.text.replace(old,new); p.runs[0].text=t
    for r in p.runs[1:]: r._r.getparent().remove(r._r)
def body_rep(old,new):
    n=0
    for t in d.element.body.iter(qn('w:t')):
        if t.text and old in t.text: t.text=t.text.replace(old,new); n+=1
    assert n>=1,(old,n); return n
rep(one(lambda t:t.startswith('시드 곡 하나(개선')),'Million Playlist Dataset Challenge의','Million Playlist Dataset Challenge(Chen et al., 2018)의')
rep(one(lambda t:t.startswith('본 프로젝트는 Yandex Music')),'Yambda 데이터셋 중','Yambda 데이터셋(Ploshkin et al., 2025) 중')
rep(one(lambda t:t.startswith('오디오 임베딩 제공:')),'직접 실험할 수 있다.','직접 실험할 수 있고, 청취 기록이 적은 곡도 오디오로 추천할 수 있다(van den Oord et al., 2013).')
p=one(lambda t:t.startswith('수업에서 다룬 NCF'))
rep(p,'NCF(NeuMF) 구조를','NCF(NeuMF; He et al., 2017) 구조를'); rep(p,'높도록)로 학습한다.','높도록)로 학습한다(Rendle et al., 2009).')
rep(one(lambda t:t.startswith('Basic 모델은 같은 시드 곡이면')),'Transformer로 현재','Transformer(SASRec 구조; Kang & McAuley, 2018)로 현재')
h24=one(lambda t:t.strip()=='2.4 기초 분석'); old=one(lambda t:t.strip()=='전처리 계획')
new=copy.deepcopy(h24._p); old._p.addprevious(new)
np_=Paragraph(new,h24._parent); np_.runs[0].text='2.5 전처리 계획'
for r in np_.runs[1:]: r._r.getparent().remove(r._r)
old._p.getparent().remove(old._p)
rep(one(lambda t:t.startswith('그림 2.')),'그림 2.','그림 1.')
rep(one(lambda t:t.startswith('2. 좋아요가 1건')),'long-tail Recall(인기 상위 곡을 제외한 나머지 다수의 비인기 곡)이 필요하다.','long-tail(인기 상위 곡을 제외한 나머지 다수의 비인기 곡) Recall이 필요하다.')
body_rep('Long-tail','long-tail'); 
for t in d.tables:
    for r in t.rows:
        for c in r.cells:
            for cp in c.paragraphs:
                if 'Transformer구조' in cp.text: rep(cp,'Transformer구조','Transformer 구조')
p=one(lambda t:t.startswith('평가 질의는 세션마다'))
rep(p,'정답이 있는 시드 하나를','오디오 임베딩이 있고 정답이 있는 시드 하나를'); rep(p,'(테스트 33,360개, 사용자 5,904명)','(테스트 32,975개, 사용자 5,882명)')
rep(one(lambda t:t.startswith('- 중복 채점 방지')),'평균 10.6개(최대 960개)','평균 10.4개(최대 951개)')
body_rep('34,380','33,959'); body_rep('33,360','32,975')
rep(one(lambda t:t.startswith('추천 결과가 순위 목록이므로')),'후보는 시드 곡 자신을 제외한 전체 곡이며,','후보는 오디오 임베딩이 있는 847,921곡에서 시드 곡을 제외한 전체이며(세 모델 모두 오디오를 쓰므로 임베딩이 없는 시드 2.8%와 정답 곡 2.5%는 평가에서 제외),')
d.save('중간보고서_202103005_이재웅_v6.docx'); print('saved v6')
