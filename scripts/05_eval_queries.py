"""
05_eval_queries.py — 평가 질의 만들기: 세션마다 정답이 있는 시드 하나를 무작위로 고른다 (중간보고서 4.1절)

[왜 필요한가]
모델마다 다른 문제로 채점하면 비교할 수 없다. 문제지(질의)를 한 번 만들어 파일로 고정하고, 모든 모델이 같은 파일로 채점받는다.

[입력 → 출력]
data/processed/pairs.parquet → data/processed/eval_queries_val.parquet (33,885개), eval_queries_test.parquet (32,907개)

[확인 방법]
scripts/verify_data.py의 H(세션당 1개, 정답 누락 없음, 다시 뽑아도 같은지), K(파일 해시)

[왜 세션당 1개인가 (중간보고서 4.1)]
- 한 세션 안에서 연달아 나오는 시드들은 '다음 10곡' 정답 범위가 거의 겹친다.
  모든 시드를 질의로 쓰면 같은 정답을 여러 번 채점하게 되고, 긴 세션이 점수를 좌우한다.
- 세션 첫 시드만 쓰면 시드 앞에 같은 세션의 청취가 거의 없어, 개선 모델의 '직전 청취 흐름' 효과를 평가할 수 없다.
  그래서 위치를 무작위로 고른다.
- 선택한 질의를 파일로 저장해 모든 모델이 같은 질의로 평가받는다. 학습에는 이 파일이 아니라 학습 기간의 모든 쌍을 쓴다.

[원리]
- 04_build_pairs.py가 만든 쌍에서 기간이 'val'/'test'인 것만 쓴다(정답도 같은 주 안에 있는 쌍).
- (세션, 시드 청취 행) 목록을 행 번호 순으로 정렬하고, 고정된 랜덤 시드(42)로 섞은 뒤 세션별로 첫 번째 것만 남긴다.
  정렬한 다음 섞기 때문에 실행할 때마다 같은 질의가 뽑힌다. 중간보고서 때의 선택 코드(eda_midterm_queries.py)와 같은 방식이다.
- 정답 목록은 곡 ID 순으로 정렬해 저장한다(파일 내용이 실행마다 같도록).

실행: python scripts/05_eval_queries.py → data/processed/eval_queries_{val,test}.parquet
"""
import polars as pl

from common import PAIRS_PATH, SEED, embedding_ids, queries_path

P = pl.read_parquet(PAIRS_PATH, columns=["row", "uid", "sid", "seed", "ts", "ans", "period"])
emb = embedding_ids()
assert P["seed"].is_in(emb.implode()).all() and P["ans"].is_in(emb.implode()).all(), "임베딩 없는 곡이 쌍에 있음"

for period in ["val", "test"]:
    pp = P.filter(pl.col("period") == period)
    seeds = pp.select("row", "sid", "uid", "seed", "ts").unique("row").sort("row")  # 시드 청취 하나 = 한 행
    pick = (seeds.sample(fraction=1.0, shuffle=True, seed=SEED)   # 고정 시드로 섞기
            .unique("sid", keep="first", maintain_order=True)     # 세션마다 하나만
            .sort("sid"))
    # 고른 시드의 정답 목록을 붙여 저장 (평가 함수가 바로 쓸 수 있게)
    q = pick.join(pp.group_by("row").agg(pl.col("ans").sort().alias("answers")), on="row").sort("sid")
    q.write_parquet(queries_path(period))
    print(f"{period}: 질의 {q.height:,}개, 사용자 {q['uid'].n_unique():,}명, "
          f"질의당 정답 평균 {q['answers'].list.len().mean():.2f}곡")
