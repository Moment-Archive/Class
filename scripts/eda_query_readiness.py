"""
eda_query_readiness.py — 평가 질의로 '맞힐 수 있는지, 모델마다 입력이 있는지, 학습 재료가 있는지'를 확인한다.

[왜 필요한가]
모델을 만들기 전에 세 가지를 확인해 두어야 결과를 해석할 수 있다.
1) 정답이 추천 후보 안에 있는가 → 없으면 어떤 모델도 맞힐 수 없다(평가가 불공정).
2) 추론할 때 모델마다 필요한 입력이 있는가 → 없으면 그 질의에서 점수가 0이 되는 이유가 모델이 아니라 데이터다.
   예: 곡 번호만 보는 모델은 학습 기간에 한 번도 안 나온 시드를 처리할 수 없다.
3) 흐름(시드 앞 청취)이 얼마나 있는가 → '여러 곡의 흐름으로 다음 곡을 맞힌다'는 개선 모델의 전제가 성립하는지,
   흐름 길이별로 성능을 나눠 볼 수 있는지 확인한다.
4) 학습 기간(34~41주)에 학습 재료(쌍, 청취, 스킵, 싫어요)가 충분한가.
5) 플레이리스트(세션) 하나에 곡이 몇 개 있고, 질의의 시드가 세션의 어디쯤(앞/가운데/뒤)에 놓이는가.
   시드는 세션마다 '정답이 있는 시드 후보' 중 무작위(고정 시드 42)로 고르므로, 후보가 몇 개였는지도 함께 본다.

[입력 → 출력]
data/processed/{pairs, eval_queries_val, eval_queries_test, embeddings_50m}.parquet, 원본 listens·dislikes
→ reports/query_readiness.json

[원리]
- 질의의 row는 원본 청취 파일의 행 번호이고 파일은 (사용자, 시각) 순이다.
  그래서 row보다 작은 행 = 시드 이전 청취(흐름)이고, row - (그 세션 첫 행) = 같은 세션에서 시드 앞에 들은 곡 수다.
- 시드 앞 20곡의 시각이 모두 시드 시각 이하인지 확인해, 흐름 입력에 미래 정보가 없음을 보인다.

[확인 방법] 출력 JSON의 answers_in_candidates가 1.0, flow_has_no_future가 true이면 정상.

실행: python scripts/eda_query_readiness.py
"""
import json
import os

import numpy as np
import polars as pl

from common import (EVENTS, FULL_PLAY, PAIRS_PATH, REPORTS, SKIP, TRAIN_WEEKS, WEEK, embedding_ids,
                    load_listens, queries_path)

R = {}
L = load_listens()
cand = embedding_ids()
P = pl.read_parquet(PAIRS_PATH, columns=["row", "sid", "seed", "ans", "period"])
tr = P.filter(pl.col("period") == "train")
tr_seeds = tr["seed"].unique()
tr_items = pl.concat([tr["seed"], tr["ans"]]).unique()
session_first = L.group_by("sid").agg(pl.col("row").min().alias("s0"))
user_first = L.group_by("uid").agg(pl.col("row").min().alias("u0"))
ts, uid = L["timestamp"].to_numpy(), L["uid"].to_numpy()

for per in ["val", "test"]:
    q = pl.read_parquet(queries_path(per)).join(session_first, on="sid").join(user_first, on="uid")
    a = q.select("seed", "answers").explode("answers")
    prev_sess = (q["row"] - q["s0"]).to_numpy()      # 같은 세션에서 시드 앞에 들은 곡 수
    prev_all = (q["row"] - q["u0"]).to_numpy()       # 이전 세션까지 포함한 시드 앞 청취 수
    # 흐름 입력에 미래 정보가 없는지: 시드 앞 20곡(같은 사용자)의 시각이 모두 시드 시각 이하
    rows = q["row"].to_numpy()
    idx = np.clip(rows[:, None] - np.arange(1, 21)[None, :], 0, None)
    same_user = (rows[:, None] - np.arange(1, 21)[None, :] >= 0) & (uid[idx] == uid[rows][:, None])
    R[per] = {
        "queries": q.height, "answers": a.height,
        # 1) 맞힐 수 있는가
        "answers_in_candidates": float(a["answers"].is_in(cand.implode()).mean()),
        "answer_equals_seed": int((a["answers"] == a["seed"]).sum()),
        "queries_without_answer": int((q["answers"].list.len() == 0).sum()),
        # 2) 모델별 입력이 있는가
        "seed_has_audio": float(q["seed"].is_in(cand.implode()).mean()),                 # Baseline 1
        "seed_seen_as_train_seed": float(q["seed"].is_in(tr_seeds.implode()).mean()),    # Baseline 2
        "seed_seen_in_train_pairs": float(q["seed"].is_in(tr_items.implode()).mean()),   # Basic
        "answer_seen_in_train_pairs": float(a["answers"].is_in(tr_items.implode()).mean()),
        # 3) 흐름이 얼마나 있는가                                                          # Improved
        "flow_any_prior_listen": float((prev_all >= 1).mean()),
        "flow_in_session": {"0": float((prev_sess == 0).mean()), "1-4": float(((prev_sess >= 1) & (prev_sess <= 4)).mean()),
                            "5-19": float(((prev_sess >= 5) & (prev_sess <= 19)).mean()), "20+": float((prev_sess >= 20).mean()),
                            "median": float(np.median(prev_sess))},
        "flow_has_no_future": bool(((ts[idx] <= ts[rows][:, None]) | ~same_user).all()),
    }

# 4) 학습 재료 (학습 기간 34~41주만)
wk = pl.col("timestamp") // WEEK
train_listens = L.filter(wk.is_between(*TRAIN_WEEKS))
dislikes = pl.read_parquet(os.path.join(EVENTS, "dislikes.parquet")).filter(wk.is_between(*TRAIN_WEEKS))
R["train_material"] = {
    "pairs": tr.height, "seeds": tr["row"].n_unique(), "items_in_pairs": tr_items.len(),
    "listens": train_listens.height, "skips_under_30pct": int((train_listens["r"] < SKIP).sum()),
    "dislikes": dislikes.height,
}

# 5) 플레이리스트(세션) 길이와 시드 위치
def dist(x):
    """분포 요약: 평균, 사분위수, 상위 10%·1% 경계, 최댓값."""
    x = np.asarray(x)
    return {"mean": float(x.mean()), "p25": float(np.percentile(x, 25)), "median": float(np.median(x)),
            "p75": float(np.percentile(x, 75)), "p90": float(np.percentile(x, 90)),
            "p99": float(np.percentile(x, 99)), "max": int(x.max())}


sess = L.group_by("sid").agg(pl.len().alias("n"),   # 세션 안 청취 수 (넘긴 곡·추천 곡 포함)
                             ((pl.col("is_organic") == 1) & (pl.col("r") >= FULL_PLAY)).sum().alias("n_full"))
R["session_length"] = {"all_sessions": {"sessions": sess.height, "listens": dist(sess["n"]),
                                        "organic_full_plays": dist(sess["n_full"]),
                                        "single_listen_share": float((sess["n"] == 1).mean())}}
for per in ["val", "test"]:
    q = pl.read_parquet(queries_path(per)).join(session_first, on="sid").join(sess, on="sid")
    prev = (q["row"] - q["s0"]).to_numpy()                   # 시드 앞 같은 세션 곡 수
    n = q["n"].to_numpy()
    rel = prev[n > 1] / (n[n > 1] - 1)                       # 0 = 세션 첫 곡, 1 = 세션 마지막 곡
    n_cand = P.filter(pl.col("period") == per).group_by("sid").agg(pl.col("row").n_unique().alias("c"))["c"]
    R["session_length"][per] = {
        "query_session_listens": dist(n), "query_session_organic_full_plays": dist(q["n_full"]),
        "seed_position": {"first_third": float((rel < 1 / 3).mean()), "middle_third": float(((rel >= 1 / 3) & (rel < 2 / 3)).mean()),
                          "last_third": float((rel >= 2 / 3).mean())},
        "seed_candidates_per_session": dist(n_cand),         # 무작위로 고를 때 후보가 몇 개였나
    }

out = os.path.join(REPORTS, "query_readiness.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2)
print(json.dumps(R, ensure_ascii=False, indent=1))
