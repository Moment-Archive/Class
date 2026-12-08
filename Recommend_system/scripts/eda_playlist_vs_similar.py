"""
eda_playlist_vs_similar.py — '플레이리스트(세션)에 함께 들어가는 곡'과 '시드와 비슷한 곡'이 얼마나 다른지 확인한다.

[왜 필요한가]
- 문제를 '시드와 비슷한 곡 찾기'가 아니라 '시드가 들어 있는 플레이리스트(청취 세션)의 나머지 곡 맞히기'로 본다.
- 두 관계가 거의 같다면 오디오 유사도만으로 충분하고, 많이 다르다면 플레이리스트 관계 자체를 학습해야 한다.
- 모델 설계를 정하기 위한 분석이므로 테스트(43주)는 쓰지 않고, 학습(34~41주)·검증(42주)만 사용한다.

[세 가지 측정]
1) 오디오 유사도 순위: 검증 질의의 정답 곡이 시드 기준 오디오 코사인 상위 몇 위 안에 드는가
   (후보 = 임베딩 보유 곡 전체에서 시드 제외. 보고서 4.3의 평가 조건과 같다)
2) 암기로 맞힐 수 있는 비율: 검증 정답 (시드, 정답) 쌍이 학습 기간 쌍에 이미 있었는가
   - 있으면 '함께 나온 횟수 세기'로도 맞힐 수 있고, 없으면 일반화가 필요하다.
3) 방향성: 학습 기간에 (A 다음 B)와 (B 다음 A)가 대칭으로 나오는가
   - 유사도는 대칭(sim(A,B) = sim(B,A))이지만, 플레이리스트의 '다음 곡' 관계는 방향이 있을 수 있다.

실행: python scripts/eda_playlist_vs_similar.py → reports/playlist_vs_similar.json
"""
import json
import os
import time

import numpy as np
import polars as pl
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "reports", "playlist_vs_similar.json")
SEED = 42
N_QUERY = 10_000          # 오디오 순위 계산에 쓸 검증 질의 수 (고정 시드로 표본 추출)
KS = [10, 50, 1000]       # 정답이 오디오 유사도 상위 K 안에 드는지 볼 K
R = {}
t0 = time.time()

# ---------------------------------------------------------------- 임베딩 로드
# normalized_embed는 L2 정규화된 128차원 벡터이므로 내적 = 코사인 유사도
tb = pq.read_table(os.path.join(PROC, "embeddings_50m.parquet"))
ids = tb.column("item_id").to_numpy()
E = (tb.column("normalized_embed").combine_chunks().flatten().to_numpy()
     .astype(np.float32).reshape(len(ids), -1))
order = np.argsort(ids)
ids, E = ids[order], E[order]          # item_id 오름차순 → searchsorted로 행 번호를 찾는다
del tb
print(f"임베딩 {E.shape} 로드 ({time.time()-t0:.0f}s)")


def idx(item_ids):
    """item_id 배열 → 임베딩 행 번호 배열 (모두 임베딩 보유 곡이라는 전제, 아니면 오류)."""
    i = np.searchsorted(ids, item_ids)
    assert np.all(ids[i] == item_ids), "임베딩이 없는 곡이 섞여 있음"
    return i


# ---------------------------------------------------------------- 1) 오디오 유사도 순위
Q = (pl.read_parquet(os.path.join(PROC, "eval_queries_val.parquet"))
     .sample(n=N_QUERY, seed=SEED, shuffle=True))
hit = {k: 0 for k in KS}
n_ans = 0
B = 256                                            # 한 번에 처리할 질의 수 (메모리: 256 × 847,921 × 4B ≈ 0.9GB)
for s in range(0, Q.height, B):
    q = Q.slice(s, B)
    si = idx(q["seed"].to_numpy())
    S = E[si] @ E.T                                # (질의, 후보) 코사인 유사도
    S[np.arange(len(si)), si] = -np.inf            # 시드 자신은 후보에서 제외 (평가 조건과 동일)
    # 각 행에서 상위 K번째 점수(경계값)를 구한다. 정답 점수가 경계값 이상이면 상위 K 안에 있다.
    part = -np.partition(-S, [k - 1 for k in KS], axis=1)
    thr = {k: part[:, k - 1] for k in KS}
    for r, ans in enumerate(q["answers"].to_list()):
        sc = S[r, idx(np.array(ans, dtype=ids.dtype))]
        n_ans += len(ans)
        for k in KS:
            hit[k] += int((sc >= thr[k][r]).sum())
R["audio_rank_val"] = {"queries": Q.height, "answers": n_ans,
                       **{f"answer_in_audio_top{k}": hit[k] / n_ans for k in KS}}
print("1) 오디오 순위:", R["audio_rank_val"], f"({time.time()-t0:.0f}s)")
del E

# ---------------------------------------------------------------- 학습·검증 쌍 (04_build_pairs.py: 보고서 정답 정의, 임베딩 보유 곡만)
P = pl.read_parquet(os.path.join(PROC, "pairs.parquet"), columns=["period", "seed", "ans"])
tr = P.filter(pl.col("period") == "train").group_by(["seed", "ans"]).agg(pl.len().alias("n"))
tr_items = pl.concat([tr.select(pl.col("seed").alias("i")), tr.select(pl.col("ans").alias("i"))]).unique()

# ---------------------------------------------------------------- 2) 암기로 맞힐 수 있는 비율 (검증 질의의 정답 기준)
qa = (pl.read_parquet(os.path.join(PROC, "eval_queries_val.parquet"))
      .explode("answers").rename({"answers": "ans"}).select("seed", "ans"))
qa = (qa.join(tr.select("seed", "ans", pl.col("n").alias("n_fwd")), on=["seed", "ans"], how="left")
        .join(tr.select(pl.col("ans").alias("seed"), pl.col("seed").alias("ans"), pl.col("n").alias("n_rev")),
              on=["seed", "ans"], how="left")
        .with_columns(pl.col("seed").is_in(tr_items["i"].implode()).alias("seed_known"),
                      pl.col("ans").is_in(tr_items["i"].implode()).alias("ans_known")))
R["memorization_val"] = {
    "answers": qa.height,
    "same_order_pair_seen_in_train": qa["n_fwd"].is_not_null().mean(),         # (시드→정답)이 학습에 있었음
    "either_order_pair_seen_in_train": (qa["n_fwd"].is_not_null() | qa["n_rev"].is_not_null()).mean(),
    "both_known_but_pair_unseen": (qa["seed_known"] & qa["ans_known"]
                                   & qa["n_fwd"].is_null() & qa["n_rev"].is_null()).mean(),  # 일반화가 필요한 부분
    "seed_or_answer_unknown": (~qa["seed_known"] | ~qa["ans_known"]).mean(),    # 곡 ID만으로는 불가능한 부분
}
print("2) 암기 가능 비율:", R["memorization_val"])

# ---------------------------------------------------------------- 3) 방향성 (학습 기간)
# 두 곡 쌍 {A, B}의 (A→B) 횟수와 (B→A) 횟수를 모아, 합이 10회 이상인 쌍에서 한쪽 방향이 80% 이상인 비율을 본다.
# 방향이 없다면(대칭) 각 횟수는 대략 반반이어야 하며, 이 경우 '80% 이상 한쪽'은 소수여야 한다.
d = (tr.with_columns(pl.min_horizontal("seed", "ans").alias("a"), pl.max_horizontal("seed", "ans").alias("b"),
                     (pl.col("seed") < pl.col("ans")).alias("fwd"))
       .group_by(["a", "b"])
       .agg(pl.col("n").filter(pl.col("fwd")).sum().alias("ab"), pl.col("n").filter(~pl.col("fwd")).sum().alias("ba"))
       .with_columns((pl.col("ab") + pl.col("ba")).alias("tot"))
       .filter(pl.col("tot") >= 10)
       .with_columns((pl.max_horizontal("ab", "ba") / pl.col("tot")).alias("major"))
       .sort(["a", "b"]))   # group_by 결과 순서는 실행마다 다를 수 있다 → 정렬해야 아래 시뮬레이션 값이 매번 같다
# 대칭 가정(각 occurrence가 1/2 확률로 한 방향)에서 같은 통계의 기대값 — 같은 tot 분포로 시뮬레이션
rng = np.random.default_rng(SEED)
tot = d["tot"].to_numpy()
sim = rng.binomial(tot, 0.5)
sim_major = np.maximum(sim, tot - sim) / tot
# 앨범 순서 재생(1번 트랙 → 2번 트랙)이 방향성을 만드는 것일 수 있으므로, 같은 앨범에 함께 실린 쌍을 뺀 값도 본다.
alb = pl.read_parquet(os.path.join(ROOT, "data", "raw", "album_item_mapping.parquet"))
same_album = (d.select("a", "b")
              .join(alb.rename({"item_id": "a"}), on="a")
              .join(alb.rename({"item_id": "b"}), on=["b", "album_id"], how="semi")
              .select("a", "b").unique())
d_na = d.join(same_album, on=["a", "b"], how="anti")
R["direction_train"] = {
    "pairs_with_10plus": d.height,
    "share_one_direction_ge80pct": float((d["major"] >= 0.8).mean()),
    "share_one_direction_ge80pct_if_symmetric": float((sim_major >= 0.8).mean()),
    "pairs_with_10plus_not_same_album": d_na.height,
    "share_one_direction_ge80pct_not_same_album": float((d_na["major"] >= 0.8).mean()),
}
print("3) 방향성:", R["direction_train"], f"({time.time()-t0:.0f}s)")

with open(OUT, "w") as f:
    json.dump(R, f, ensure_ascii=False, indent=2)
print("저장:", OUT)
