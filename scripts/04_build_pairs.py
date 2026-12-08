"""
04_build_pairs.py — 시드-정답 쌍 만들기 (중간보고서 1.3·2.5절 정의, 정의는 common.py)

[왜 필요한가]
이 데이터에는 '정답' 열이 없다. 청취 기록에서 '시드 다음에 사용자가 직접 골라 끝까지 들은 곡'을 찾아 정답을 만든다.
모든 모델의 학습 재료이자 채점 기준이므로 중간보고서 정의와 정확히 같아야 한다.

[입력 → 출력]
data/raw/flat/50m/listens.parquet + data/processed/embeddings_50m.parquet → data/processed/pairs.parquet (60,915,087쌍)

[확인 방법]
scripts/verify_data.py의 G(다른 방식으로 다시 만들어 비교), I(기간 경계 누수), J(질의마다 원본에서 직접 판정)

[정의]
- 시드: 직접 고른(is_organic = 1) 완청(재생 비율 ≥ 80%) 곡, 오디오 임베딩 보유
- 정답: 같은 세션에서 시드 다음 10곡 안에 나온 곡 중 직접 고른 완청 곡, 오디오 임베딩 보유, 시드와 다른 곡
  · '다음 10곡'은 스킵·추천 유입 청취까지 포함한 위치로 센다 (청취 기록에서 실제로 이어진 순서)
  · 좋아요는 정답 조건에 넣지 않는다 (2.5절)
  · 같은 시드 다음에 같은 곡이 여러 번 나오면 가장 가까운 한 번만 남긴다
- 기간(4.1): 시드 시각이 속한 주로 정한다. 정답이 다른 기간(다음 주)에 들어가는 쌍은 'cross'로 표시해
  학습·평가 어디에도 쓰지 않는다. 전역 시간 분할이므로 학습 쌍이 검증 주의 청취를 정답으로 가지면 누수가 된다.

[중간보고서용 코드(eda_midterm.py)와 다른 점 — 정의는 같고 구현만 바로잡음]
1) eda_midterm.py는 민감도 분석을 위해 '70% 이상 또는 좋아요'로 넉넉히 만든 뒤 80%로 걸렀다.
   이때 좋아요만으로 정답이 된 쌍(0.15%)이 남았다 → 여기서는 처음부터 80% 기준만 쓴다.
2) 중복 제거를 기준 적용 전에 해서, 같은 곡이 더 가까운 위치에 70~79%로 먼저 나오면 뒤의 완청 정답이 사라졌다
   (40,969쌍) → 기준을 먼저 적용하고 중복을 제거한다.
3) 임베딩이 없는 곡을 쌍 단계에서 바로 뺀다 (예전에는 평가 질의 단계에서만 뺐다).
4) 기간 경계를 넘는 쌍을 'cross'로 분리한다.

[원리]
shift(-k)는 k칸 뒤 청취의 값을 같은 행으로 당겨 온다. 파일이 (사용자, 시각) 순이므로 k칸 뒤 = 그 사용자의 k번째 다음 청취이고,
세션 번호가 같을 때만 '같은 세션에서 이어 들은 곡'으로 인정한다. 메모리를 줄이려고 k마다 따로 계산해 이어 붙인다.

실행: python scripts/04_build_pairs.py → data/processed/pairs.parquet
"""
import time

import polars as pl

from common import FULL_PLAY, NEXT_K, PAIRS_PATH, embedding_ids, load_listens, period_of

t0 = time.time()
L = load_listens()
emb = embedding_ids()
# 시드·정답이 될 자격: 직접 고름 + 완청 + 임베딩 보유
L = L.with_columns(((pl.col("is_organic") == 1) & (pl.col("r") >= FULL_PLAY)
                    & pl.col("item_id").is_in(emb.implode())).alias("ok"))
base = L.lazy().select("row", "uid", "sid", "item_id", "timestamp", "r", "ok")
print(f"청취 {L.height:,}행, 세션 {L['sid'].max():,}개, 자격 있는 청취 {L['ok'].sum():,}개 ({time.time()-t0:.0f}s)")

parts = []
for k in range(1, NEXT_K + 1):
    nxt = [pl.col(c).shift(-k).alias(f"{c}_n") for c in ["sid", "item_id", "timestamp", "r", "ok"]]
    parts.append(
        base.with_columns(nxt)
        .filter(pl.col("ok") & pl.col("ok_n")                       # 시드·정답 모두 자격 있음
                & (pl.col("sid_n") == pl.col("sid"))                # 같은 세션
                & (pl.col("item_id_n") != pl.col("item_id")))       # 시드 자신의 반복 재생은 제외
        .select("row", "uid", "sid", pl.col("item_id").alias("seed"), pl.col("timestamp").alias("ts"),
                pl.col("r").alias("seed_r"), pl.col("item_id_n").alias("ans"),
                pl.col("timestamp_n").alias("ans_ts"), pl.col("r_n").alias("ans_r"),
                pl.lit(k, dtype=pl.UInt8).alias("k"))
        .collect())
P = pl.concat(parts)
del parts, L, base
n_before = P.height
# 같은 시드 다음에 같은 곡이 여러 번 → 가장 가까운(k가 가장 작은) 한 번만
P = P.filter(pl.col("k") == pl.col("k").min().over(["row", "ans"]))
# 기간: 시드와 정답이 같은 기간이면 그 기간, 다르면 'cross'
P = (P.with_columns(period_of("ts").alias("p_seed"), period_of("ans_ts").alias("p_ans"))
     .with_columns(pl.when(pl.col("p_seed") == pl.col("p_ans")).then(pl.col("p_seed"))
                   .otherwise(pl.lit("cross")).alias("period"))
     .drop("p_seed", "p_ans")
     .sort(["row", "k"]))   # 저장 순서를 고정해 실행할 때마다 같은 파일이 나오게 한다
P.write_parquet(PAIRS_PATH)

print(f"쌍 {P.height:,}개 (같은 곡 중복 {n_before - P.height:,}개 제거) → {PAIRS_PATH} ({time.time()-t0:.0f}s)")
summary = (P.group_by("period")
           .agg(pl.len().alias("pairs"), pl.col("row").n_unique().alias("seeds"),
                pl.col("sid").n_unique().alias("sessions_with_answer"))
           .sort("period"))
print(summary)
