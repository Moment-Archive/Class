"""
eda_midterm_queries.py — (중간보고서 재현용) 평가 질의 만들기: 세션마다 정답이 있는 시드 하나를 무작위로 고른다 (보고서 4.1, 방식 B)

[왜 세션당 1개인가]
- 한 세션 안에서 연달아 나오는 시드들은 '다음 10곡' 정답 범위가 거의 겹친다.
  모든 시드를 질의로 쓰면 같은 정답을 여러 번 채점하게 되고, 긴 세션이 점수를 좌우한다.
- 세션 첫 시드만 쓰면 시드 앞에 같은 세션의 청취가 없어, 개선 모델의 '직전 청취 흐름' 효과를 평가할 수 없다.
  그래서 위치를 무작위로 고른다.

[원리]
- 시드와 정답은 오디오 임베딩이 있는 곡으로 제한한다(후보 집합 = 임베딩 보유 847,921곡).
- eda_midterm.py가 저장한 시드-정답 쌍에서 (세션, 시드 청취 행) 목록을 만들고,
  고정된 랜덤 시드(42)로 섞은 뒤 세션별로 첫 번째 것만 남긴다 → 세션당 시드 1개.
- 정렬 후 섞기 때문에 실행할 때마다 같은 질의가 뽑힌다(재현성). 세 모델은 이 파일을 똑같이 읽어 평가한다.
- 학습에는 이 파일이 아니라 모든 시드-정답 쌍을 사용한다.

실행: python scripts/eda_midterm_queries.py → data/processed/midterm/eval_queries_{val,test}.parquet
기말 실험용 질의는 05_eval_queries.py가 만든다(좋아요 조건 제거·중복 제거 순서 수정 후 같은 방식으로 선택).
"""
import os

import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
SEED = 42

P = pl.read_parquet(os.path.join(PROC, "midterm", "pairs_seed_answer.parquet"))
# 세 모델 모두 오디오 임베딩을 쓰므로, 후보·시드·정답을 임베딩이 있는 곡(847,921곡)으로 통일한다.
# 임베딩이 없는 시드는 Baseline이 점수를 매길 수 없고, 임베딩이 없는 정답 곡은 오디오 모델이 순위에 올릴 수 없기 때문이다.
emb = pl.read_parquet(os.path.join(PROC, "embeddings_50m.parquet"), columns=["item_id"])["item_id"]
n0 = P.height
P = P.filter(pl.col("seed").is_in(emb.implode()) & pl.col("ans").is_in(emb.implode()))
print(f"임베딩 보유 곡으로 제한: 쌍 {n0:,} → {P.height:,}")
for period in ["val", "test"]:
    pp = P.filter(pl.col("period") == period)
    seeds = pp.select("row", "sid", "uid", "seed", "ts").unique("row").sort("row")  # 시드 청취 하나 = 한 행
    pick = (seeds.sample(fraction=1.0, shuffle=True, seed=SEED)   # 고정 시드로 섞기
            .unique("sid", keep="first", maintain_order=True)     # 세션마다 하나만
            .sort("sid"))
    # 고른 시드의 정답 목록을 붙여 저장 (평가 함수가 바로 쓸 수 있게)
    q = pick.join(pp.group_by("row").agg(pl.col("ans").alias("answers")), on="row")
    q.write_parquet(os.path.join(PROC, "midterm", f"eval_queries_{period}.parquet"))
    print(f"{period}: 질의 {q.height:,}개, 사용자 {q['uid'].n_unique():,}명, "
          f"질의당 정답 평균 {q['answers'].list.len().mean():.2f}곡")
