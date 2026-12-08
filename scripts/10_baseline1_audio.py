"""
10_baseline1_audio.py — Baseline 1: 시드와 오디오가 비슷한 곡 순으로 추천 (중간보고서 3.1절)

[왜 필요한가]
'사전학습 오디오 임베딩으로 비슷한 곡을 찾는' 쉬운 길이, 플레이리스트의 다음 곡을 맞히는 문제에서 몇 점인지 보여 주는 기준선이다.
학습이 없으므로, 이후 모델(학습하는 모델, 흐름을 보는 모델)이 이 점수를 넘어야 '학습으로 얻은 것이 있다'고 말할 수 있다.
분석(eda_playlist_vs_similar.py)에서 정답의 80% 이상이 오디오 유사도 상위 1000곡 밖이었으므로 점수가 낮을 것으로 예상한다.

[이 모델이 하는 일]
시드 곡 하나만 본다(흐름은 보지 않는다). 시드의 오디오 벡터와 후보 847,921곡의 오디오 벡터를 비교해
코사인 유사도가 큰 순서로 50곡을 추천한다. 학습할 것이 없다.

[코사인 유사도]
두 벡터가 가리키는 방향이 얼마나 같은지(-1 ~ 1). cos(a, b) = (a·b) / (|a| × |b|)
이 데이터의 오디오 벡터는 길이가 1로 맞춰져 있어(|a| = |b| = 1) 내적 a·b가 곧 코사인 유사도다.

[흐름] 아래 1~7단계 순서대로 실행된다 (1 후보 → 2 질의 → 3 점수 → 4 추천 → 5 채점 → 6 검산 → 7 저장). 3단계(점수 매기는 법)만 모델마다 다르고 나머지는 모든 모델이 같다.

[입력 → 출력]
data/processed/embeddings_50m.parquet(오디오 벡터), eval_queries_{split}.parquet(질의)
→ results/baseline1_audio/metrics_{split}.json, per_query_{split}.parquet, topk_{split}.parquet

[확인 방법]
- 6단계 검산: 순위·적중 수를 numpy로 다시 계산해 같은지, 점수를 numpy(float64)로 다시 계산해 같은지 본다.
- GPU와 CPU로 각각 실행하면 추천 목록과 지표가 같아야 한다 (--device cpu).

실행: python scripts/10_baseline1_audio.py              (검증 질의)
      python scripts/10_baseline1_audio.py --split test (최종 비교 때)
      python scripts/10_baseline1_audio.py --device cpu (GPU가 없을 때)
"""

import numpy as np
import torch

from evaluation import (common_args, iterate_batches, load_candidates, load_queries, pick_device, print_summary,
                        rank_top_k, save_results, score_all_queries, self_check, summarize)

MODEL_NAME = "baseline1_audio"

# ---------------------------------------------------------------- 0단계: 실행 옵션
args = common_args("Baseline 1: 시드 오디오 코사인 유사도").parse_args()
device = pick_device(args.device)
batch_size = args.batch_size or (1024 if device.type == "cuda" else 256)
# ---------------------------------------------------------------- 1단계: 후보 곡 불러오기
# cands.vectors[i] = 후보 번호 i인 곡의 오디오 벡터 (128차원, 길이 1)
cands = load_candidates(device)

# ---------------------------------------------------------------- 2단계: 질의(문제지) 불러오기
# queries.seed_idx[q] = q번째 질의의 시드 곡(후보 번호), queries.answer_idx[q] = 그 질의의 정답 곡들
queries = load_queries(args.split, cands)


# ---------------------------------------------------------------- 3단계: 점수 매기는 법 (이 모델의 전부)
def score_fn(batch):
    """
    질의 B개의 시드마다 후보 N곡 전체와의 코사인 유사도를 계산해 (B, N) 점수 행렬로 돌려준다.

      seed_vectors (B, 128) : 묶음에 든 시드들의 오디오 벡터
      all_vectors  (N, 128) : 후보 847,921곡의 오디오 벡터
      seed_vectors @ all_vectors.T  → (B, N)
          (b, j) 칸 = b번째 시드 벡터와 j번째 후보 벡터의 내적 = 코사인 유사도
    행렬 곱 한 번으로 B × N개의 유사도를 한꺼번에 계산한다 (이 서버 GPU에서 질의 1,024개 기준 약 0.01초).
    """
    seed_vectors = cands.vectors_torch[batch.seed_idx]   # (1024, 128)    묶음에 든 시드들의 벡터
    all_vectors = cands.vectors_torch                     # (847921, 128)  후보 전체의 벡터
    return seed_vectors @ all_vectors.T                   # (1024, 847921) 점수 행렬
    # 벡터 길이가 모두 1이라서 내적만 연산


# ---------------------------------------------------------------- 4단계: 모든 질의에 대해 추천 상위 50곡 만들기
# 질의를 batch_size개씩 나눠 점수를 매기고(3단계), 점수 순으로 50곡을 고른다(rank_top_k).
# top[q]    = q번째 질의의 추천 50곡 (후보 번호, 1등부터)
# top_af[q] = 시드와 같은 아티스트의 곡을 뺀 추천 50곡 (아티스트 필터 평가용)
top_list, top_af_list = [], []
for batch in iterate_batches(queries, batch_size):
    with torch.no_grad():
        scores = score_fn(batch)
    top_b, top_af_b = rank_top_k(scores, batch, cands) # 상위 50곡 → (1024, 50) 두 개
    top_list.append(top_b)
    top_af_list.append(top_af_b) # 아티스트 필터
top = np.concatenate(top_list)
top_af = np.concatenate(top_af_list)
print(f"[4단계 추천] 질의 {len(top):,}개 × 상위 {top.shape[1]}곡")

# 예시 하나: 첫 질의에서 무엇을 추천했고, 실제 정답은 몇 등이었나
q = 0
seed = queries.seed_idx[q]
similarity = cands.vectors @ cands.vectors[seed]                 # 시드와 후보 전체의 유사도 (numpy로 다시 계산)
similarity[seed] = -np.inf                                       # 시드 자신 제외
rank_of = np.empty(len(similarity), dtype=np.int64)              # 후보 번호 → 몇 등인지
rank_of[np.lexsort((np.arange(len(similarity)), -similarity))] = np.arange(1, len(similarity) + 1)
answers = set(queries.answer_idx[q].tolist())
print(f"\n[예시] 질의 {q}: 시드 곡 {cands.item_ids[seed]}")
print("  추천 상위 5곡:")

for rank, c in enumerate(top[q][:5], start=1):
    mark = "정답" if c in answers else ("같은 아티스트" if cands.same_artist(seed, c) else "")
    print(f"    {rank}등  곡 {cands.item_ids[c]:>8}  유사도 {similarity[c]:.3f}  {mark}")
print("  실제 정답 곡:")
for c in queries.answer_idx[q]:
    print(f"    곡 {cands.item_ids[c]:>8}  유사도 {similarity[c]:.3f}  → 오디오 유사도 순위 {rank_of[c]:,}등 / {len(similarity) - 1:,}곡")

# ---------------------------------------------------------------- 5단계: 채점
table = score_all_queries(queries, cands, top, top_af)          # 질의마다 Recall, NDCG 등
metrics = summarize(table)                                       # 질의 평균
print_summary(MODEL_NAME, args.split, len(queries), metrics)

# ---------------------------------------------------------------- 6단계: 검산
# (1) 순위·적중 수: evaluation.self_check가 numpy와 집합 연산으로 다시 계산해 4·5단계 결과와 비교
check_passed = self_check(score_fn, queries, cands, batch_size, top, top_af, table)
# (2) 점수: 첫 질의 5개의 점수를 numpy(float64)로 직접 계산해 3단계 결과와 비교
first5 = next(iterate_batches(queries, 5))
expected = cands.vectors[first5.seed_idx].astype(np.float64) @ cands.vectors.T.astype(np.float64)
with torch.no_grad():
    got = score_fn(first5).cpu().numpy()
max_diff = float(np.abs(expected - got).max())
print(f"[6단계 검산] 점수를 numpy(float64)로 다시 계산: 최대 차이 {max_diff:.1e} → {'일치' if max_diff < 1e-5 else '불일치'}")

# ---------------------------------------------------------------- 7단계: 저장
summary = {"model": MODEL_NAME, "split": args.split, "n_queries": len(queries), "metrics": metrics,
           "config": {"score": "cosine(seed_audio, candidate_audio)", "uses_flow": False, "trained": False},
           "checks": {"self_check_passed": check_passed, "score_max_diff": max_diff},
           "run": {"device": str(device), "batch_size": batch_size, "torch": torch.__version__}}
out = save_results(MODEL_NAME, args.split, queries, cands, top, top_af, table, summary)
print(f"[7단계 저장] {out}/ (metrics_{args.split}.json, per_query_{args.split}.parquet, topk_{args.split}.parquet)")
