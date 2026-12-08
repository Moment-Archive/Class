"""
fill_report_midterm.py — (보고서 편집 도구, 실험 코드 아님) eda_midterm.py 결과(reports/eda_results.json)로 중간 보고서 docx의 빈칸을 채운다

[원리]
- python-docx로 문서를 열어, 노란 형광 표시가 된 '[__]' 자리(run)를 찾아 결과 문장으로 바꾸고 형광 표시를 지운다.
  run = 같은 서식을 가진 글자 묶음. 서식(글꼴 크기 등)을 유지하려고 run의 text만 바꾼다.
- 그림 자리(표 안의 칸)는 기존 글자를 지우고 reports/figures/*.png 를 넣는다.
- 원본은 reports/backup/ 에 한 번만 복사해 둔 뒤 같은 파일에 덮어쓴다.

실행: python scripts/05_fill_report.py
"""
import json
import os
import shutil

import docx
from docx.shared import Cm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(ROOT, "중간보고서_202103005_이재웅 (3).docx")
BAK = os.path.join(ROOT, "reports", "backup", "중간보고서_원본_EDA채우기전.docx")
FIG = os.path.join(ROOT, "reports", "figures")
R = json.load(open(os.path.join(ROOT, "reports", "eda_results.json"), encoding="utf-8"))

os.makedirs(os.path.dirname(BAK), exist_ok=True)
if not os.path.exists(BAK):
    shutil.copy2(DOC, BAK)  # 처음 실행할 때만 원본 백업 (재실행해도 원본 백업이 덮이지 않게)
d = docx.Document(BAK)      # 항상 백업(원본)에서 시작해 재실행해도 같은 결과가 나오게 한다


def pct(x, nd=1):
    return f"{x * 100:.{nd}f}%"


def ro(numtxt):
    """숫자 뒤 조사 '으로/로' 선택: 마지막 숫자를 읽었을 때 받침이 있으면(영·삼·육) '으로', 없거나 ㄹ이면 '로'."""
    return "으로" if numtxt[-1] in "036" else "로"


def f3ro(x):
    """소수 셋째 자리 숫자 + 알맞은 조사 '으로/로'."""
    t = f"{x:.3f}"
    return t + ro(t)


def n(x):
    return f"{x:,}"


def set_run(run, text):
    """run의 글자를 바꾸고 형광 표시를 지운다 (서식은 유지)."""
    run.text = text
    run.font.highlight_color = None


def fill_placeholder(par, text):
    """문단에서 '['로 시작하는 placeholder run들을 하나의 결과 문장으로 바꾼다."""
    runs = [r for r in par.runs if r.font.highlight_color is not None]
    assert runs, f"placeholder 없음: {par.text[:40]}"
    set_run(runs[0], text)
    for r in runs[1:]:
        r._r.getparent().remove(r._r)  # 나머지 형광 run 삭제


def find_par(start):
    ps = [p for p in d.paragraphs if p.text.startswith(start)]
    assert len(ps) == 1, start
    return ps[0]


def cell_set(cell, text):
    fill_placeholder(cell.paragraphs[0], text)


sp = R["split"]
ac, cx = R["audio_cos"], R["audio_context_excl_identical"]
ctx = R["audio_context"]
th = R["pairs_by_threshold"]
lr = R["like_rate_by_ratio_bin"]
mid = [v for k, v in lr.items() if 5 <= int(k) <= 90]
hi = lr["95"]  # 95~100% 구간
cold_pairs = R["cold_answer_share_vs_train8w"] * sp["test"]["pairs"]

# ---------- 1.3 재생 비율 기준 ----------
fill_placeholder(find_par("'끝까지 들었다'"), (
    f"EDA 결과 재생 비율은 스킵(30% 미만) {pct(R['ratio_skip'])}, 부분(30~80%) {pct(R['ratio_partial'])}, "
    f"완청(80% 이상) {pct(R['ratio_full'])}로 양 끝에 몰려 있어 스킵과 완청이 뚜렷이 갈린다(그림 2). "
    f"구간별 좋아요 전환율은 {pct(min(mid))}~{pct(max(mid))}로 완만하며 80~95% 구간"
    f"({pct(lr['80'])}~{pct(lr['90'])})이 가장 높다. 기준을 70%·80%·90%로 바꿔도 테스트 기간 시드-정답 쌍 수는 "
    f"{n(th['70']['test_pairs'])}·{n(th['80']['test_pairs'])}·{n(th['90']['test_pairs'])}개로 ±3% 안에서만 달라지므로 "
    f"80%로 확정한다. 단, 95% 이상 구간의 좋아요 전환율이 {pct(hi)}로 오히려 낮은 이유는 기말 분석에서 확인한다."))

# ---------- 1.3 아티스트·앨범, 정답 범위 ----------
fill_placeholder(find_par("[EDA 후 확인: 이어 들은 곡"), (
    f"EDA 결과 이어 들은 정답 곡 중 시드와 같은 아티스트의 곡은 {pct(R['same_artist_share'])}, 같은 앨범의 곡은 "
    f"{pct(R['same_album_share'])}로, 같은 앨범을 이어 재생한 경우가 정답의 대부분을 차지하지는 않는다. 따라서 같은 앨범 곡도 "
    f"정답에서 제외하지 않고, 아티스트·앨범 단서의 영향은 아티스트 필터 평가(4.3)로 따로 확인한다. 정답이 1곡 이상인 시드는 "
    f"테스트 기간에만 {n(sp['test']['seeds_with_answer'])}개(세션 {n(sp['test']['sessions_with_answer'])}개, 사용자 "
    f"{n(sp['test']['users_with_answer'])}명)로 충분하므로 정답 범위는 '다음 10곡'으로 유지한다. 좋아요는 같은 사용자·같은 곡의 "
    f"청취 기록 중 앞뒤 10분 이내로 가장 가까운 청취에 연결해 판정했는데(좋아요의 {pct(R['likes_matched_to_listen'], 0)}가 연결됨), "
    f"좋아요 덕분에만 정답이 된 곡은 {pct(R['answers_liked_only_share'], 2)}에 그쳐 정답은 사실상 '직접 골라 완청한 곡'이다."))

# ---------- 2.4 분석 결과 및 시사점 ----------
fill_placeholder(find_par("분석 결과 및 시사점"), (
    f"이어 들은 정답 곡의 {pct(R['same_artist_share'])}가 시드와 같은 아티스트, {pct(R['same_album_share'])}가 같은 앨범의 곡이다. "
    f"아티스트 정보만으로 맞힐 수 있는 정답이 적지 않으므로, 모델이 아티스트 단서에 기대는지 확인하는 아티스트 필터 평가가 필요하다. "
    f"또한 좋아요가 1건 이상인 곡은 {n(R['items_with_like'])}곡(전체의 {pct(R['items_with_like'] / R['n_items'])})뿐이고, "
    f"상위 1% 곡({n(R['top1pct_items'])}곡)이 전체 좋아요의 {pct(R['top1pct_like_share'])}를 차지해 인기 편향이 크다(그림 1). "
    f"따라서 인기 곡을 제외한 롱테일 Recall과 인기도별 평가를 함께 본다. 테스트 정답 곡 중 학습 기간(최근 8주)에 한 번도 나오지 않은 "
    f"콜드 곡은 {pct(R['cold_answer_share_vs_train8w'])}로 비중은 작지만, 쌍 수로는 약 {round(cold_pairs, -3):,.0f}개라 "
    f"Cold Recall을 측정하기에 충분하다. 오디오 임베딩의 코사인 유사도는 시드와 바로 다음에 이어 들은 정답 곡 사이가 평균 "
    f"{f3ro(ac['seed_answer_k1_mean'])} 무작위 곡({ac['seed_random_mean']:.3f})보다 훨씬 높다. 그러나 바로 다음에 넘긴(재생 30% 미만) "
    f"곡도 {f3ro(ac['seed_next_skip_mean'])} 높아, 사전학습 오디오 유사도만으로는 '이어 들을 곡'과 '넘길 곡'을 잘 구분하지 못한다. "
    f"이것이 실제로 이어 들은 기록으로 오디오 공간을 다시 학습하는 Basic 모델의 동기다."))

# ---------- 2.5 세션 기준 ----------
p = find_par("청취 세션:")
old = "기준값은 EDA 결과로 확정한다."
r0 = [r for r in p.runs if old in r.text]
assert r0, "세션 문장 없음"
gp, sg = R["gap_pct"], R["sessions_by_gap_min"]
r0[0].text = r0[0].text.replace(old, (
    f"연속 청취 간격은 중앙값 {gp['p50']:.0f}초, 90%가 {gp['p90']:.0f}초 이하이고 95번째 백분위수가 {gp['p95']:,.0f}초"
    f"(약 {gp['p95'] / 60:.0f}분)여서, 그 사이에 자연스러운 경계가 있으므로 30분으로 확정한다(세션 {n(R['sessions'])}개. "
    f"15분·60분 기준이면 {n(sg['15'])}·{n(sg['60'])}개)."))

# ---------- 3.3 개선 근거 ----------
fill_placeholder(find_par("개선 근거:"), (
    f"학습 기간에서 같은 시드 곡 뒤에 이어 들은 정답 곡끼리의 오디오 유사도를 비교하였다. 같은 세션 안의 두 정답은 평균 "
    f"{ctx['within_session_answers_mean']:.3f}, 같은 사용자가 다른 세션에서 같은 시드 뒤에 들은 곡은 {cx['same_user_mean_excl']:.3f}, "
    f"다른 사용자가 같은 시드 뒤에 들은 곡은 {f3ro(cx['diff_users_mean_excl'])} 나타났다(똑같은 곡을 다시 들은 경우는 제외, 시드와 무작위 곡은 "
    f"{ac['seed_random_mean']:.3f}). 즉 시드가 같아도 세션(직전 분위기)이 바뀌면, 그리고 사용자가 바뀌면 이어 듣는 곡이 오디오 공간의 "
    f"다른 영역으로 옮겨 간다. 시드만 입력으로 받는 Basic 모델은 이 차이를 반영할 수 없으므로, 사용자 취향과 현재 분위기를 함께 담은 "
    f"직전 청취 시퀀스를 입력으로 쓰는 순차 모델이 필요하다. 또한 같은 사용자가 같은 시드 뒤에 똑같은 곡을 다시 이어 들은 경우가 "
    f"{pct(cx['same_user_identical_answer_share'], 0)}로 다른 사용자 사이({pct(cx['diff_users_identical_answer_share'], 0)})보다 "
    f"훨씬 많아, 개인의 반복 청취 습관도 반영할 필요가 있다."))

T = d.tables
# ---------- 표 2: 임베딩 필터 후 크기 ----------
emb_gb = os.path.getsize(os.path.join(ROOT, "data", "processed", "embeddings_50m.parquet")) / 1e9
cell_set(T[3].rows[5].cells[1], f"{emb_gb:.2f} GB")

# ---------- 표 3: 기초 통계 ----------
rows = T[4].rows
vals = {
    1: f"{n(10_000)}",
    2: f"{n(R['n_items'])} / 847,921 ({pct(847_921 / R['n_items'])})",
    3: f"{n(R['n_listens'])} / {n(R['n_likes'])} / {n(R['n_dislikes'])}",
    4: f"{pct(R['same_artist_share'])} / {pct(R['same_album_share'])}",
    6: f"{n(R['sessions'])} / {R['listens_per_session_mean']:.1f}곡 (중앙값 {R['listens_per_session_median']:.0f}곡)",
    7: f"{pct(R['ratio_skip'])} / {pct(R['ratio_partial'])} / {pct(R['ratio_full'])}",
    8: f"{pct(R['organic0_listen_share'])} (청취 기준)",
    9: f"{pct(R['top1pct_like_share'])} (상위 1% = {n(R['top1pct_items'])}곡)",
    10: f"{pct(R['cold_answer_share_vs_train8w'])} (학습 8주 기준, 전체 이력 기준 {pct(R['cold_answer_share_vs_all_history'])})",
}
for i, v in vals.items():
    cell_set(rows[i].cells[1], v)

# ---------- 표 6: 분할 ----------
for i, name in [(1, "train"), (2, "val"), (3, "test")]:
    cell_set(T[9].rows[i].cells[2], n(sp[name]["sessions"]))
    cell_set(T[9].rows[i].cells[3], f"{n(sp[name]['pairs'])} (시드 {n(sp[name]['seeds_with_answer'])})")

# ---------- 그림 1, 2 ----------
for ti, png in [(5, "fig1_like_longtail.png"), (6, "fig2_played_ratio.png")]:
    par = T[ti].rows[0].cells[0].paragraphs[0]
    for r in par.runs[1:]:
        r._r.getparent().remove(r._r)
    par.runs[0].text = ""
    par.runs[0].font.highlight_color = None
    par.runs[0].add_picture(os.path.join(FIG, png), width=Cm(15.5))

# 남은 placeholder 확인
left = [p.text[:50] for p in d.paragraphs if "[__" in p.text or "[EDA" in p.text or "[그림" in p.text]
for t in T:
    for row in t.rows:
        for c in row.cells:
            if "[__" in c.text or "[그림" in c.text:
                left.append(c.text[:50])
print("남은 placeholder:", left)
d.save(DOC)
print("saved:", DOC)
