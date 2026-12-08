"""
evaluation.py — 모든 모델이 같은 방식으로 추천 순위를 만들고 채점받기 위한 공통 부품 (중간보고서 4.3·4.4절)

[왜 필요한가]
모델마다 채점 코드를 따로 쓰면 지표가 조금씩 달라져 비교가 무의미해진다.
그래서 모델은 '후보 곡마다 점수를 매기는 일'만 하고, 순위 만들기·채점·저장은 모두 이 파일의 함수를 쓴다.
중간보고서의 "동일한 질의, 동일한 평가 함수"를 코드로 보장하는 장치다.

[모델 스크립트의 흐름] 모든 모델 스크립트(10_, 11_, ...)가 이 순서를 그대로 따른다.
  1단계  cands   = load_candidates(device)               후보 곡 847,921개: 곡 ID, 오디오 벡터, 아티스트, 인기곡·콜드 표시
  2단계  queries = load_queries(split, cands)            채점할 질의: 시드와 정답 목록
  3단계  def score_fn(batch): ...                        ← 모델마다 다른 유일한 부분: 질의 B개 × 후보 N개의 점수
  4단계  for batch in iterate_batches(queries, 크기):
             top, top_af = rank_top_k(score_fn(batch), batch, cands)
                                                         시드를 빼고 점수 순 상위 50곡 (+ 같은 아티스트까지 뺀 상위 50곡)
  5단계  table   = score_all_queries(queries, cands, top, top_af)   질의마다 Recall, NDCG 등 → summarize(table): 질의 평균
  6단계  self_check(...)                                 다른 방법으로 다시 계산해 같은지 검산
  7단계  save_results(...)                               결과 파일 저장

[지표] 질의 하나의 정답 곡 집합 A, 추천 상위 K곡 목록 R (K = 10: 한 화면, 50: 믹스 재생 목록 한 개)
- Recall@K   : R에 들어간 정답 수 ÷ 정답 수                         정답 중 몇 %를 담았나 (주 지표)
- NDCG@K     : 정답이 R의 위쪽에 있을수록 높은 점수 (0~1)            정답을 얼마나 위에 놓았나 (주 지표)
- 아티스트 필터 Recall·NDCG@K: 시드와 같은 아티스트의 곡을 후보와 정답에서 모두 빼고 다시 계산
  (같은 아티스트 곡이 점수를 부풀리는지 확인, Flexer & Schnitzer 2010)
- Cold Recall@K     : 정답 중 '학습 기간(34~41주)에 청취·좋아요가 한 번도 없던 곡'만으로 계산한 Recall
- long-tail Recall@K: 정답 중 '학습 기간 청취 수 상위 1% 곡(인기곡)'을 뺀 나머지만으로 계산한 Recall
- 시드 오디오 유사도@K / 다른 아티스트 비율@K: 추천 곡이 시드와 얼마나 비슷한지.
  실제 정답의 같은 값(기준값)과 비교해 추천이 '비슷한 곡'으로 쏠렸는지 본다.
지표는 질의마다 계산해 질의 수로 평균한다(모든 세션이 같은 비중). Cold·long-tail·아티스트 필터는
해당 정답이 1곡 이상 있는 질의만 평균하고, 그 질의 수를 함께 저장한다.
같은 아티스트 = 아티스트 ID를 하나라도 공유. 아티스트 정보가 없는 곡(후보의 0.4%)은 '다른 아티스트'로 센다.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # GPU 행렬곱을 결정적으로 (torch를 불러오기 전에 설정해야 함)

import argparse
import json
import math
import time
from dataclasses import dataclass

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import torch

from common import EMB_PATH, EVENTS, RAW, ROOT, TRAIN_WEEKS, WEEK, queries_path

torch.use_deterministic_algorithms(True)   # 같은 입력이면 GPU에서도 항상 같은 결과
KS = (10, 50)                              # 채점할 K
MAX_K = 50                                 # 질의마다 만들어 두는 추천 목록 길이
POPULAR_SHARE = 0.01                       # long-tail 지표에서 '인기곡'으로 볼 상위 비율
RESULTS = os.path.join(ROOT, "results")


# ======================================================================
# 1단계: 후보 곡 불러오기
# ======================================================================
@dataclass
class Candidates:
    """
    추천 후보 847,921곡. 곡마다 0부터 시작하는 '후보 번호'를 붙여 배열 위치로 다룬다.
    후보 번호 i ↔ 곡 ID item_ids[i] (곡 ID 오름차순이라 번호가 작을수록 곡 ID도 작다)
    """
    item_ids: np.ndarray                 # (N,)      후보 번호 → 곡 ID
    vectors: np.ndarray                  # (N, 128)  오디오 벡터 (길이 1), 지표 계산용 (CPU)
    vectors_torch: torch.Tensor          # (N, 128)  같은 벡터, 모델 계산용 (GPU가 있으면 GPU 메모리)
    artists_of: list                     # 후보 번호 → 그 곡의 아티스트 ID 집합 (보통 1명, 최대 2명, 없으면 빈 집합)
    songs_of_artist: dict                # 아티스트 ID → 그 아티스트의 후보 번호 배열
    is_popular: np.ndarray               # (N,) bool  학습 기간 청취 수 상위 1% (인기곡)
    is_cold: np.ndarray                  # (N,) bool  학습 기간 청취·좋아요가 한 번도 없는 곡

    def index_of(self, item_ids) -> np.ndarray:
        """곡 ID → 후보 번호. 곡 ID가 오름차순이라 이진 탐색(searchsorted)으로 찾는다."""
        item_ids = np.asarray(item_ids)
        idx = np.searchsorted(self.item_ids, item_ids)
        found = self.item_ids[np.minimum(idx, len(self.item_ids) - 1)] == item_ids
        assert found.all(), "후보에 없는 곡이 들어왔다 (질의·정답은 후보 곡으로만 만들어져 있어야 한다)"
        return idx

    def same_artist(self, a: int, b: int) -> bool:
        """두 후보 곡이 아티스트를 하나라도 공유하면 True. 아티스트 정보가 없으면 공유할 수 없으므로 False."""
        return len(self.artists_of[a] & self.artists_of[b]) > 0


def load_candidates(device: torch.device) -> Candidates:
    t0 = time.time()

    # (1) 후보 = 오디오 임베딩이 있는 847,921곡 (중간보고서 4.3). 파일은 곡 ID 오름차순으로 저장되어 있다.
    emb = pq.read_table(EMB_PATH)
    item_ids = emb.column("item_id").to_numpy()
    assert np.all(np.diff(item_ids.astype(np.int64)) > 0), "임베딩 파일이 곡 ID 오름차순이 아니다"
    n = len(item_ids)
    vectors = emb.column("normalized_embed").combine_chunks().flatten().to_numpy().reshape(n, -1).astype(np.float32)

    # (2) 아티스트: 곡 → 아티스트 집합, 아티스트 → 곡 목록 (아티스트 필터에서 한 아티스트의 곡을 한꺼번에 빼려고)
    mapping = pl.read_parquet(os.path.join(RAW, "artist_item_mapping.parquet"))
    mapping = mapping.filter(pl.col("item_id").is_in(pl.Series(item_ids).implode()))
    mapping = mapping.with_columns(pl.Series("cand", np.searchsorted(item_ids, mapping["item_id"].to_numpy())))
    artists_of = [frozenset()] * n
    for cand, artists in mapping.group_by("cand").agg(pl.col("artist_id")).iter_rows():
        artists_of[cand] = frozenset(artists)
    songs_of_artist = {artist: np.sort(np.array(cands, dtype=np.int64))
                       for artist, cands in mapping.group_by("artist_id").agg(pl.col("cand")).iter_rows()}

    # (3) 인기곡·콜드 곡: 학습 기간(34~41주) 데이터로만 계산한다 (중간보고서 4.2: 모든 특징은 학습 기간으로만)
    in_train = (pl.col("timestamp") // WEEK).is_between(*TRAIN_WEEKS)
    counts = (pl.scan_parquet(os.path.join(EVENTS, "listens.parquet")).filter(in_train)
              .group_by("item_id").len().collect()
              .filter(pl.col("item_id").is_in(pl.Series(item_ids).implode())))
    listen_count = np.zeros(n, dtype=np.int64)                       # 후보별 학습 기간 청취 수 (없으면 0)
    listen_count[np.searchsorted(item_ids, counts["item_id"].to_numpy())] = counts["len"].to_numpy()
    # 인기곡: 청취 수가 많은 순으로 줄 세워 앞 1%. 청취 수가 같으면 후보 번호가 작은 곡이 앞.
    # (np.lexsort는 마지막 키가 1순위: -청취 수 오름차순 = 청취 수 내림차순, 같으면 후보 번호 오름차순)
    n_popular = math.ceil(n * POPULAR_SHARE)
    by_popularity = np.lexsort((np.arange(n), -listen_count))
    is_popular = np.zeros(n, dtype=bool)
    is_popular[by_popularity[:n_popular]] = True
    # 콜드 곡: 학습 기간에 청취도 좋아요도 없던 곡 (중간보고서 EDA의 '콜드 곡'과 같은 정의)
    liked = (pl.scan_parquet(os.path.join(EVENTS, "likes.parquet")).filter(in_train)
             .select("item_id").unique().collect()["item_id"])
    liked = liked.filter(liked.is_in(pl.Series(item_ids).implode())).to_numpy()
    liked_in_train = np.zeros(n, dtype=bool)
    liked_in_train[np.searchsorted(item_ids, liked)] = True
    is_cold = (listen_count == 0) & ~liked_in_train

    print(f"[1단계 후보] {n:,}곡, 아티스트 {len(songs_of_artist):,}명, 인기곡(상위 1%) {n_popular:,}곡, "
          f"콜드 곡 {is_cold.sum():,}곡, 장치 {device} ({time.time() - t0:.0f}초)")
    return Candidates(item_ids, vectors, torch.from_numpy(vectors).to(device), artists_of, songs_of_artist,
                      is_popular, is_cold)


# ======================================================================
# 2단계: 질의(문제지) 불러오기
# ======================================================================
@dataclass
class Queries:
    table: pl.DataFrame          # 05_eval_queries.py가 만든 질의 (row, sid, uid, seed, ts, answers)
    seed_idx: np.ndarray         # (Q,) 질의마다 시드의 후보 번호
    answer_idx: list             # 질의마다 정답 곡들의 후보 번호 배열

    def __len__(self):
        return self.table.height


def load_queries(split: str, cands: Candidates) -> Queries:
    table = pl.read_parquet(queries_path(split))
    seed_idx = cands.index_of(table["seed"].to_numpy())
    answer_idx = [cands.index_of(np.array(a)) for a in table["answers"].to_list()]
    print(f"[2단계 질의] {split}: {table.height:,}개, 질의당 정답 평균 {np.mean([len(a) for a in answer_idx]):.2f}곡")
    return Queries(table, seed_idx, answer_idx)


@dataclass
class Batch:
    """한 번에 점수를 매길 질의 묶음. 모델의 score_fn은 이것을 받아 (B, N) 점수를 돌려준다."""
    start: int                   # 전체 질의 중 이 묶음의 첫 위치
    table: pl.DataFrame          # 묶음에 든 질의들 (row로 시드 이전 청취를 찾을 수 있다 → 흐름을 보는 모델용)
    seed_idx: np.ndarray         # (B,) 시드의 후보 번호


def iterate_batches(queries: Queries, batch_size: int):
    """질의를 batch_size개씩 나눠 차례로 돌려준다. 한꺼번에 하면 점수 행렬(질의 × 84만)이 메모리에 안 들어간다."""
    for start in range(0, len(queries), batch_size):
        yield Batch(start, queries.table.slice(start, batch_size), queries.seed_idx[start:start + batch_size])


# ======================================================================
# 4단계: 점수 → 추천 순위 (상위 50곡)
# ======================================================================
def rank_top_k(scores: torch.Tensor, batch: Batch, cands: Candidates, k: int = MAX_K):
    """
    점수 행렬 (B, N)에서 질의마다 추천 상위 k곡을 고른다. 두 가지 목록을 돌려준다.
      top    : 시드 자신만 빼고 고른 상위 k곡        → 일반 평가
      top_af : 시드와 같은 아티스트의 곡까지 빼고 고른 상위 k곡 → 아티스트 필터 평가
    '뺀다' = 점수를 -∞로 바꿔 절대 뽑히지 않게 한다.
    """
    scores = scores.float().clone()                     # 모델이 준 텐서를 건드리지 않도록 복사본에서 작업
    rows = torch.arange(len(batch.seed_idx), device=scores.device)

    # (1) 시드 자신 제외: 시드는 자기 자신과 가장 비슷하므로 빼지 않으면 늘 1등이 된다
    scores[rows, torch.as_tensor(batch.seed_idx, device=scores.device)] = -torch.inf
    top = top_k_with_ties(scores, k)

    # (2) 시드와 같은 아티스트의 곡도 제외하고 다시 상위 k곡
    mask_rows, mask_cols = [], []
    for b, seed in enumerate(batch.seed_idx):           # 묶음 안 b번째 질의의 시드
        for artist in cands.artists_of[seed]:           # 시드의 아티스트 (보통 1명)
            songs = cands.songs_of_artist[artist]       # 그 아티스트의 모든 후보 곡
            mask_rows.append(np.full(len(songs), b))
            mask_cols.append(songs)
    if mask_rows:
        scores[torch.as_tensor(np.concatenate(mask_rows), device=scores.device),
               torch.as_tensor(np.concatenate(mask_cols), device=scores.device)] = -torch.inf
    top_af = top_k_with_ties(scores, k)
    return top.cpu().numpy(), top_af.cpu().numpy()


def top_k_with_ties(scores: torch.Tensor, k: int) -> torch.Tensor:
    # 동점될 수 있기 때문에
    """
    행마다 점수가 큰 순서로 k개의 후보 번호를 고른다. 점수가 같으면 후보 번호가 작은 곡을 앞에 둔다.

    왜 필요한가: torch.topk는 점수가 같은 곡끼리의 순서를 정해 주지 않는다. 오디오 벡터가 똑같은 곡이
    후보의 1.9%라 동점이 실제로 생기고, 순서가 실행마다 바뀌면 결과를 재현할 수 없다.

    방법 (예: 점수 [곡0: 0.9, 곡1: 0.7, 곡2: 0.9, 곡3: 0.5], k = 2 → 곡0, 곡2):
      ① topk로 상위 k+64개를 넉넉히 뽑는다 (순서는 아직 불확실)
      ② 뽑은 것을 후보 번호 오름차순으로 정렬한 뒤
      ③ 점수 내림차순으로 '안정 정렬'한다. 안정 정렬은 같은 점수끼리 ②의 순서(번호 순)를 그대로 둔다.
      ④ 드물게 k번째와 같은 점수가 여유분 64개 끝까지 이어지면 여유분 밖에도 같은 점수가 있을 수 있으므로
         그 행만 후보 전체를 안정 정렬한다.
    """
    margin = 64
    n_take = min(k + margin, scores.shape[1])                                   # 후보가 k+64개보다 적을 때(위 예시처럼)도 동작하게
    values, idx = torch.topk(scores, n_take, dim=1)                             # ①
    order = torch.argsort(idx, dim=1)                                           # ②
    values, idx = values.gather(1, order), idx.gather(1, order)
    order = torch.argsort(values, dim=1, descending=True, stable=True)          # ③
    values, idx = values.gather(1, order), idx.gather(1, order)
    for r in torch.nonzero(values[:, k - 1] == values[:, -1]).flatten().tolist():   # ④
        idx[r, :k] = torch.sort(scores[r], descending=True, stable=True).indices[:k]
    return idx[:, :k]


# ======================================================================
# 5단계: 채점
# ======================================================================
def recall_and_ndcg(ranked: np.ndarray, answers: np.ndarray, k: int):
    """
    추천 목록 ranked(후보 번호, 위에서부터)의 상위 k곡을 정답 answers로 채점한다.
    돌려주는 값: (맞힌 정답 수, Recall@k, NDCG@k)

    예: 정답 2곡 {A, B}, 상위 10곡 중 3번째에 A만 있음
      Recall@10 = 1 / 2 = 0.5
      NDCG@10   = (1/log2(3+1)) ÷ (1/log2(1+1) + 1/log2(2+1)) = 0.5 ÷ 1.631 = 0.307
                  분자: 실제로 맞힌 자리의 가중치 합 / 분모: 정답 2곡을 1·2등에 놓았을 때(최선)의 합
    """
    hit = np.isin(ranked[:k], answers)                   # 상위 k곡 각각이 정답인가 (True/False)
    weight = 1 / np.log2(np.arange(1, k + 1) + 1)        # i등 자리의 가중치 1/log2(i+1): 1등 1.0, 2등 0.63, 3등 0.5, ...
    best = weight[:min(len(answers), k)].sum()           # 정답을 맨 위부터 채웠을 때의 합
    n_hit = int(hit.sum())
    return n_hit, n_hit / len(answers), float((weight * hit).sum() / best)


def score_all_queries(queries: Queries, cands: Candidates, top: np.ndarray, top_af: np.ndarray) -> pl.DataFrame:
    """질의마다 모든 지표를 계산해 표(질의 수 × 지표)로 돌려준다."""
    rows = []
    for i in range(len(queries)):
        seed = queries.seed_idx[i]
        answers = queries.answer_idx[i]
        r = {"n_ans": len(answers)}

        # (1) 일반 평가: 시드만 뺀 추천 목록으로 채점
        for k in KS:
            r[f"hits@{k}"], r[f"recall@{k}"], r[f"ndcg@{k}"] = recall_and_ndcg(top[i], answers, k)

        # (2) 아티스트 필터 평가: 시드와 다른 아티스트의 정답만 남기고, 같은 아티스트 곡을 뺀 추천 목록으로 채점
        answers_af = np.array([a for a in answers if not cands.same_artist(seed, a)], dtype=np.int64)
        r["n_ans_af"] = len(answers_af)
        for k in KS:
            if len(answers_af) > 0:
                _, r[f"af_recall@{k}"], r[f"af_ndcg@{k}"] = recall_and_ndcg(top_af[i], answers_af, k)
            else:                                           # 정답이 전부 같은 아티스트 → 이 평가에서 제외
                r[f"af_recall@{k}"], r[f"af_ndcg@{k}"] = math.nan, math.nan

        # (3) 콜드 / long-tail: 해당하는 정답만 남겨 Recall
        for tag, subset in [("cold", answers[cands.is_cold[answers]]),       # 학습 기간에 없던 정답 곡
                            ("tail", answers[~cands.is_popular[answers]])]:  # 인기곡이 아닌 정답 곡
            r[f"n_{tag}"] = len(subset)
            for k in KS:
                r[f"{tag}_recall@{k}"] = recall_and_ndcg(top[i], subset, k)[1] if len(subset) > 0 else math.nan

        # (4) 추천 곡과 실제 정답이 시드와 얼마나 비슷한가 (정답 쪽 값이 비교 기준)
        seed_vector = cands.vectors[seed]
        for k in KS:
            recommended = top[i][:k]
            r[f"audio_sim@{k}"] = float((cands.vectors[recommended] @ seed_vector).mean())   # 길이 1 벡터의 내적 = 코사인
            r[f"diff_artist@{k}"] = float(np.mean([not cands.same_artist(seed, x) for x in recommended]))
        r["ans_audio_sim"] = float((cands.vectors[answers] @ seed_vector).mean())
        r["ans_diff_artist"] = float(np.mean([not cands.same_artist(seed, a) for a in answers]))
        rows.append(r)
    return pl.concat([queries.table.select("row", "sid", "uid", "seed"), pl.DataFrame(rows)], how="horizontal")


def summarize(table: pl.DataFrame) -> dict:
    """질의별 표를 평균해 지표 요약을 만든다. NaN(해당 정답이 없는 질의)은 평균에서 뺀다."""
    def mean(col):
        return float(table[col].drop_nans().mean())

    return {
        "recall@10": mean("recall@10"), "recall@50": mean("recall@50"),
        "ndcg@10": mean("ndcg@10"), "ndcg@50": mean("ndcg@50"),
        "artist_filter": {"recall@10": mean("af_recall@10"), "recall@50": mean("af_recall@50"),
                          "ndcg@10": mean("af_ndcg@10"), "ndcg@50": mean("af_ndcg@50"),
                          "n_queries": int((table["n_ans_af"] > 0).sum())},
        "cold": {"recall@10": mean("cold_recall@10"), "recall@50": mean("cold_recall@50"),
                 "n_queries": int((table["n_cold"] > 0).sum())},
        "long_tail": {"recall@10": mean("tail_recall@10"), "recall@50": mean("tail_recall@50"),
                      "n_queries": int((table["n_tail"] > 0).sum())},
        "seed_audio_sim@10": mean("audio_sim@10"), "seed_audio_sim@50": mean("audio_sim@50"),
        "diff_artist_ratio@10": mean("diff_artist@10"), "diff_artist_ratio@50": mean("diff_artist@50"),
        "reference_from_answers": {"seed_audio_sim": mean("ans_audio_sim"), "diff_artist_ratio": mean("ans_diff_artist")},
    }


def print_summary(name: str, split: str, n_queries: int, m: dict):
    ref = m["reference_from_answers"]
    print(f"\n[{name} / {split}] 질의 {n_queries:,}개")
    print(f"  Recall@10 {m['recall@10']:.4f}  Recall@50 {m['recall@50']:.4f}  NDCG@10 {m['ndcg@10']:.4f}  NDCG@50 {m['ndcg@50']:.4f}")
    af = m["artist_filter"]
    print(f"  아티스트 필터 (질의 {af['n_queries']:,}): Recall@10 {af['recall@10']:.4f}  Recall@50 {af['recall@50']:.4f}  NDCG@10 {af['ndcg@10']:.4f}")
    print(f"  Cold Recall@50 {m['cold']['recall@50']:.4f} (질의 {m['cold']['n_queries']:,})   "
          f"long-tail Recall@50 {m['long_tail']['recall@50']:.4f} (질의 {m['long_tail']['n_queries']:,})")
    print(f"  시드 오디오 유사도@10 {m['seed_audio_sim@10']:.3f} (실제 정답 {ref['seed_audio_sim']:.3f})   "
          f"다른 아티스트 비율@10 {m['diff_artist_ratio@10']:.3f} (실제 정답 {ref['diff_artist_ratio']:.3f})")


# ======================================================================
# 6단계: 검산 — 같은 결과를 다른 방법으로 다시 계산해 비교한다
# ======================================================================
def self_check(score_fn, queries: Queries, cands: Candidates, batch_size: int,
               top: np.ndarray, top_af: np.ndarray, table: pl.DataFrame, n: int = 20) -> bool:
    """
    첫 질의 n개에 대해
      - 순위: torch 대신 numpy로, 후보 전체를 (점수 내림차순, 후보 번호 오름차순) 정렬해 상위 50곡을 다시 만든다
      - 적중 수: 곡 ID 집합의 교집합으로 다시 센다
    그리고 4·5단계 결과와 같은지 본다. 점수는 본 계산과 똑같은 묶음 크기로 다시 매긴다
    (묶음 크기가 다르면 GPU 행렬곱의 반올림이 미세하게 달라질 수 있기 때문).
    """
    first = next(iterate_batches(queries, batch_size))
    scores = score_fn(first)[:n].float().cpu().numpy().astype(np.float64)
    ok = True
    for i in range(n):
        s = scores[i].copy()
        seed = queries.seed_idx[i]
        s[seed] = -np.inf
        # np.lexsort는 마지막 키가 1순위: (-점수) 오름차순 = 점수 내림차순, 같으면 후보 번호 오름차순
        ok &= np.array_equal(np.lexsort((np.arange(len(s)), -s))[:MAX_K], top[i])
        for artist in cands.artists_of[seed]:
            s[cands.songs_of_artist[artist]] = -np.inf
        ok &= np.array_equal(np.lexsort((np.arange(len(s)), -s))[:MAX_K], top_af[i])
        answers = set(queries.table["answers"][i].to_list())                 # 곡 ID로
        for k in KS:
            recommended = set(cands.item_ids[top[i][:k]].tolist())
            ok &= len(answers & recommended) == table[f"hits@{k}"][i]
    print(f"[6단계 검산] 질의 {n}개의 순위·적중 수를 numpy·집합 연산으로 다시 계산: {'일치' if ok else '불일치'}")
    return bool(ok)


# ======================================================================
# 7단계: 저장
# ======================================================================
def save_results(name: str, split: str, queries: Queries, cands: Candidates, top: np.ndarray, top_af: np.ndarray,
                 table: pl.DataFrame, summary: dict) -> str:
    """
    results/<name>/ 에 세 파일을 저장한다.
      metrics_{split}.json     지표 요약 + 실행 정보
      per_query_{split}.parquet 질의별 지표 (인기도·흐름 길이별로 나눠 분석할 때 쓴다)
      topk_{split}.parquet      질의별 추천 50곡의 곡 ID (rec: 일반, rec_af: 아티스트 필터) → 다시 계산하지 않고 분석 가능
    """
    out = os.path.join(RESULTS, name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"metrics_{split}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    table.write_parquet(os.path.join(out, f"per_query_{split}.parquet"))
    pl.DataFrame({"row": queries.table["row"],
                  "rec": [cands.item_ids[t].tolist() for t in top],
                  "rec_af": [cands.item_ids[t].tolist() for t in top_af]},
                 schema={"row": pl.UInt32, "rec": pl.List(pl.UInt32), "rec_af": pl.List(pl.UInt32)}
                 ).write_parquet(os.path.join(out, f"topk_{split}.parquet"))
    return out


# ======================================================================
# 실행 옵션 (모든 모델 스크립트 공통)
# ======================================================================
def pick_device(name: str = "auto") -> torch.device:
    """'auto'면 GPU가 있으면 GPU, 없으면 CPU. GPU가 없는 서버에서도 그대로 실행되게 한다."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def common_args(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--split", default="val", choices=["val", "test"],
                    help="val: 설정을 정할 때 / test: 최종 비교 (마지막에 한 번)")
    ap.add_argument("--device", default="auto", help="auto(기본) / cuda / cpu")
    ap.add_argument("--batch-size", type=int, default=None, help="한 번에 채점할 질의 수 (기본: GPU 1024, CPU 256)")
    return ap
