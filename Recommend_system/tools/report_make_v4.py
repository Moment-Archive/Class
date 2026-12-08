import copy, sys
import docx
from docx.text.paragraph import Paragraph
from docx.table import Table

SRC, DST = sys.argv[1], sys.argv[2]
d = docx.Document(SRC)


def pars():
    return list(d.paragraphs)


def find(start):
    ps = [p for p in pars() if p.text.strip().startswith(start)]
    assert len(ps) == 1, (start, len(ps))
    return ps[0]


def set_text(p, text):
    runs = p.runs
    assert runs, p.text
    runs[0].text = text
    runs[0].italic = None
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


def delete(p):
    p._p.getparent().remove(p._p)


def clone_par_after(anchor_el, template_p, text):
    new = copy.deepcopy(template_p._p)
    anchor_el.addnext(new)
    np_ = Paragraph(new, template_p._parent)
    set_text(np_, text)
    return np_


def set_cell(c, text):
    for extra in c.paragraphs[1:]:
        extra._p.getparent().remove(extra._p)
    p = c.paragraphs[0]
    if p.runs:
        set_text(p, text)
    else:
        p.add_run(text)


def tables_with_header(h):
    return [t for t in d.tables if t.rows[0].cells[0].text.strip() == h]


def clone_table_after(anchor_el, template_t, rows):
    """template 표를 복사해 rows(2차원 리스트)로 채운다. 행 수가 모자라면 지우고, 열 수는 template과 같아야 함."""
    new = copy.deepcopy(template_t._tbl)
    anchor_el.addnext(new)
    t = Table(new, template_t._parent)
    while len(t.rows) > len(rows):
        t._tbl.remove(t.rows[-1]._tr)
    assert len(t.rows) == len(rows)
    for r, vals in zip(t.rows, rows):
        assert len(r.cells) == len(vals)
        for c, v in zip(r.cells, vals):
            set_cell(c, v)
    return t


# ================= 1.3 =================
set_text(find("'끝까지 들었다'"),
         "완청 기준(80%)과 정답 범위(다음 10곡)를 이렇게 정한 근거는 2.5절에 EDA 결과와 함께 제시한다.")
delete(find("EDA 결과 재생 비율은"))
delete(find("EDA 결과 이어 들은 정답 곡"))

# ================= 2.1 / 2.3 =================
delete(find("처리 가능한 규모:"))  # 2.3 아래 잘못 들어간 문단
set_text(find("Yandex Music 카탈로그 전체는"),
         "처리 가능한 규모: Yambda-50M은 원본 Yambda-5B(사용자 100만 명)에서 사용자를 1/100 무작위로 뽑은 버전으로, "
         "사용자 1만 명이 들은 934,057곡과 청취 약 4,650만 건으로 구성되어 개인 PC에서 처리할 수 있다. 오디오 임베딩은 "
         "Yandex Music 카탈로그 전체(약 772만 곡) 기준으로 제공되므로, 이 중 50M에 등장하는 곡의 임베딩(847,921곡, 90.8%)만 골라 사용한다.")

# 표 2 likes 용도
t2 = tables_with_header("파일")[0]
for r in t2.rows:
    if r.cells[0].text.strip() == "likes":
        set_cell(r.cells[3], "긍정 신호(분석용)")

# ================= 2.4 =================
set_text(find("그림 2. 오디오 임베딩 유사도"), "그림 1. 시드와 다음 곡의 오디오 임베딩 유사도 분포")
p = find("2. 좋아요가 1건 이상인 곡은")
set_text(p, p.text.replace("(그림 1)", "(표 3)")
         .replace('정답을 꽤 맞힐 수 있다', '정답을 상당수 맞힐 가능성이 크다'))
p = find("테스트 정답 곡 중 학습 기간(최근 8주)에 한 번도")
set_text(p, "3. " + p.text.strip())
p = find("3. 오디오 임베딩의 코사인 유사도는")
set_text(p, "4. " + p.text.strip()[3:].replace("0.440으로 높아,", "0.440으로 높아(그림 1),"))

# ================= 2.5 =================
items = [
    "청취 세션: 같은 사용자의 연속 청취 간격이 30분 이상이면 새 세션으로 나눈다. 근거: 간격의 90%가 400초 이하이고 "
    "95번째 백분위수가 약 37분(2,215초)으로, 그 사이에 자연스러운 경계가 있다(세션 2,454,768개).",
    "완청 기준 80%: 청취는 '바로 넘김(0~5% 재생, 23%)'과 '끝까지 들음(95~100% 재생, 57%)'으로 양분되어 있어, "
    "기준을 70%·80%·90%로 바꿔도 테스트 기간 시드-정답 쌍 수가 ±3% 안에서만 달라진다. 따라서 80%를 사용한다.",
    "시드와 정답: 사용자가 직접 골라(is_organic = 1) 80% 이상 재생한 곡을 시드로 하고, 같은 세션에서 시드 다음 10곡 안의 "
    "직접 고른 완청 곡을 정답으로 한다. 같은 아티스트·같은 앨범 곡도 포함한다(정답 중 각각 17.7%, 8.3%로 앨범 순서 재생이 "
    "정답을 지배하지 않음). 정답이 1곡 이상인 테스트 시드가 352,926개로 충분하므로 범위를 넓히지 않는다. 학습용 곡 쌍도 같은 기준으로 만든다.",
    "좋아요는 정답 조건에서 제외: 좋아요 덕분에만 정답이 되는 경우가 0.15%에 불과해, 정답을 '직접 골라 완청한 곡'으로 단순화한다.",
    "재생 비율: 100에서 자른다. 30% 미만 청취(스킵)는 정답·평가에는 쓰지 않고, 개선 모델의 입력 특징과 부정 샘플에만 사용한다.",
    "곡 필터링 없음: 테스트 정답의 8.7%가 학습 기간 청취 5회 미만 곡이어서, 청취 수로 곡을 지우면 처음부터 맞힐 수 없는 정답이 "
    "생긴다. 따라서 곡은 제거하지 않고, 청취가 적은 곡을 오디오 임베딩이 보완하는지를 Cold Recall과 Ablation A1로 확인한다.",
]
old = [find("청취 세션:"), find("시드와 정답:"), find("재생 비율은 100에서"), find("상호작용이 적은 곡")]
tmpl = old[0]
anchor = old[-1]._p
for o in old[:-1]:
    delete(o)
last = anchor
for txt in items:
    last = clone_par_after(last, tmpl, txt)._p
delete(Paragraph(anchor, tmpl._parent))

# ================= 3.3 개선 근거 → 표 =================
g1 = find("개선 근거: 학습 기간에서")
g2 = find("시드가 같아도 세션(직전 분위기)이 바뀌면")
g3 = find("같은 사용자가 같은 시드 뒤에 똑같은 곡을")
set_text(g1, "개선 근거: 학습 기간에서 같은 시드 곡 뒤에 이어 들은 곡끼리의 오디오 유사도를 비교하였다(똑같은 곡을 다시 들은 경우는 제외, 표 5).")
t3 = tables_with_header("항목")[0]  # 2열 표(표 3) 서식 복사
cap_tmpl = find("표 3. 데이터 기초 통계")
tb = clone_table_after(g1._p, t3, [["비교한 두 곡", "평균 오디오 유사도"],
                                   ["같은 세션 안에서 같은 시드 뒤에 이어 들은 두 곡", "0.495"],
                                   ["같은 사용자가 다른 세션에서 같은 시드 뒤에 들은 곡", "0.427"],
                                   ["다른 사용자가 같은 시드 뒤에 들은 곡", "0.386"],
                                   ["(참고) 시드와 무작위 곡", "0.119"]])
cap = clone_par_after(tb._tbl, cap_tmpl, "표 5. 같은 시드 뒤에 이어 들은 곡끼리의 오디오 유사도")
set_text(g2, "시드가 같아도 세션(직전 분위기)이 바뀌면 이어 듣는 곡이 달라지고, 사용자가 바뀌면 더 달라진다. 시드만 입력으로 받는 "
             "Basic 모델은 이 차이를 반영할 수 없으므로, 사용자 취향과 현재 분위기를 함께 담은 직전 청취 시퀀스를 입력으로 쓰는 순차 모델이 필요하다.")
set_text(g3, "또한 같은 사용자가 같은 시드 뒤에 똑같은 곡을 다시 이어 들은 경우가 26%로 다른 사용자 사이(6%)보다 훨씬 많아, 개인의 반복 청취 습관도 반영할 필요가 있다.")

# ================= 3.4 Ablation =================
h33 = find("3.3 Improved")
h34 = clone_par_after(g3._p, h33, "3.4 추가 실험 (Ablation) 계획")
t7 = tables_with_header("지표")[0]  # 3열 표 서식 복사
ta = clone_table_after(h34._p, t7, [
    ["실험", "변경 내용", "확인하려는 것"],
    ["A1", "입력에서 오디오 임베딩 제거 (곡 ID만 사용)", "오디오 정보가 전체 성능과 콜드 곡 추천에 주는 기여"],
    ["A2", "입력 시퀀스 길이 N = 0(시드만), 5, 20", "직전 청취 흐름을 반영하는 것의 효과 (N = 0이면 시드만 보는 조건)"],
    ["A3", "부정 샘플: 무작위 vs 실제 싫어요·스킵 곡", "'안 들은 곡 = 싫은 곡'이라는 BPR 가정을 실제 부정 신호로 바꿨을 때의 효과"],
    ["A4", "학습용 곡 쌍에서 같은 아티스트 쌍 제외", "아티스트 단서를 빼고 학습했을 때 아티스트 필터 평가 성능이 오르는지 (분위기 자체를 더 잘 학습하는지)"],
])
clone_par_after(ta._tbl, cap_tmpl, "표 6. 추가 실험 계획")

# ================= 4.1 =================
p = find("전체 43주(301일, 1주 = 604,800초) 중")
set_text(p, "전체 43주(301일, 1주 = 604,800초) 중 마지막 1주(43주)를 테스트, 그 직전 1주(42주)를 검증 기간으로 두고, 학습에는 그 "
            "이전 최근 8주(34~41주)를 사용한다. 학습 기간을 4·8·16·41주로 늘리면 테스트 정답 중 학습 기간에 없던 곡의 비율은 "
            "5.5%·4.5%·3.9%·3.3%로 줄지만 감소 폭이 갈수록 작고 연산량은 매번 두 배가 된다. 음악 취향과 인기 곡은 시간에 따라 바뀌므로 "
            "테스트 직전 기간으로 학습하는 것이 실제 서비스 조건에도 가깝다. 따라서 8주를 기본으로 하고 16주는 비교 실험으로 둔다.")
p = find("평가는 테스트 기간의 세션마다")
set_text(p, "평가 질의는 세션마다 정답이 있는 시드 하나를 고정된 랜덤 시드로 무작위 선택해 만들고(테스트 33,360개, 사용자 5,904명), "
            "모델에는 시드와 그 이전 청취만 주어 같은 세션에서 이어 들은 정답 곡을 맞히게 한다. 이 방식을 택한 이유는 다음과 같다.")
reasons = [
    "중복 채점 방지: 한 세션에서 연달아 나오는 시드들은 '다음 10곡' 정답 범위가 대부분 겹친다. 모든 시드를 질의로 쓰면 같은 정답을 "
    "여러 번 채점하게 되고, 세션당 시드가 평균 10.6개(최대 960개)라 상위 10% 세션이 전체 시드의 43%를 차지해 소수의 긴 세션이 점수를 좌우한다.",
    "세션별 동일 비중: 세션당 질의 1개로 두면 세션 길이와 관계없이 모든 청취 세션이 평가에 같은 비중으로 반영된다.",
    "개선 모델 평가 가능: 세션의 첫 시드만 쓰면 시드 앞에 같은 세션의 청취가 5곡 이상 있는 질의가 14%뿐이라 '직전 청취 흐름'의 효과"
    "(개선 모델, A2)를 확인하기 어렵다. 위치를 무작위로 고르면 이 비율이 51%가 된다.",
    "재현성: 선택한 질의 목록을 파일로 저장해 세 모델이 같은 질의로 평가받는다. 학습에는 질의 선택과 무관하게 모든 시드-정답 쌍을 사용한다.",
]
last = p._p
for r_ in reasons:
    last = clone_par_after(last, p, "- " + r_)._p
set_text(find("타임스탬프 기준의 전역 시간 분할"), "타임스탬프 기준의 전역 시간 분할(global temporal split)을 사용한다. 랜덤 분할은 미래의 정보가 학습에 섞여 성능을 실제보다 높게 만들기 때문에 사용하지 않는다. 세 모델은 동일한 분할 파일, 동일한 평가 질의, 동일한 평가 함수, 고정된 랜덤 시드로 비교한다.")

# 표 (데이터 분할) 에 질의 수 열 추가
ts = tables_with_header("구분")
tsplit = [t for t in ts if "Train" in t.rows[1].cells[0].text][0]
col = tsplit.add_column(tsplit.columns[3].width)
vals = ["평가 질의 수 (세션당 시드 1개)", "– (학습은 전체 쌍 사용)", "34,380", "33,360"]
src_cells = [r.cells[3] for r in tsplit.rows]
for r, v, s in zip(tsplit.rows, vals, src_cells):
    new_tc = copy.deepcopy(s._tc)
    r.cells[4]._tc.getparent().replace(r.cells[4]._tc, new_tc)
for r, v in zip(tsplit.rows, vals):
    set_cell(r.cells[4], v)
# 다른 열 너비 조정(새 열 추가로 넘치지 않게): 전체 폭을 열 수로 나눔
total = sum((tsplit.rows[0].cells[i].width or 0) for i in range(4))
if total:
    for r in tsplit.rows:
        for cell in r.cells:
            cell.width = int(total / 5)

# 캡션 번호: 표 6 → 7, 표 7 → 8
set_text(find("표 6. 데이터 분할"), "표 7. 데이터 분할")
set_text(find("표 7. 평가지표"), "표 8. 평가지표 (K = 10: 한 화면 분량, K = 50: 믹스 재생 목록 한 개 분량)")

# ================= 4.4 =================
p = find("기말 보고서에서 아래 형식으로")
set_text(p, "기말 보고서에서 세 모델을 동일한 분할·질의·평가 함수로 비교한다. Recall@10·50, NDCG@10·50을 "
            "전체 평가와 아티스트 필터 평가로 함께 제시하고, 롱테일·Cold Recall과 시드 곡의 인기도(인기 곡 / 롱테일 곡)별 성능 차이, "
            "성능 저하 원인을 함께 분석한다.")

# 기울임체 남은 것 제거
for p in d.paragraphs:
    for r in p.runs:
        if r.italic:
            r.italic = None

d.save(DST)
print("saved", DST)
