"""
eda_midterm_preproc.py — (중간보고서 재현용) 전처리·분할 기준을 '감'이 아니라 데이터로 정하기 위한 민감도 분석

[확인하는 것]
1) 스킵 기준(10/30/50%)을 바꾸면 스킵으로 분류되는 청취가 얼마나 달라지는가
2) '상호작용 5회 미만 곡 제외'가 곡 수와 테스트 정답을 얼마나 잘라내는가 (1/3/5/10회 비교)
3) 학습 기간 길이(4/8/16주/전체)에 따라 청취 수, 학습 쌍 수, 테스트 콜드 곡 비율이 어떻게 바뀌는가

[원리]
- 기준값을 하나만 정해 놓고 쓰면 주관적이라는 지적을 받는다. 후보 값을 여러 개 넣어 결과가 얼마나 바뀌는지
  (민감도)를 보여 주면, '어떤 값을 골라도 결론이 같다' 또는 '이 값에서 비용과 이득이 균형'이라는 근거가 된다.
- eda_midterm.py가 저장한 중간보고서용 시드-정답 쌍(data/processed/midterm/)을 다시 읽어 쓴다.

실행: python scripts/eda_midterm_preproc.py  → reports/preproc_check.json
"""
import json
import os

import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(ROOT, "data", "raw", "flat", "50m")
WEEK = 604_800
TEST_W = 42  # 0부터 센 주 번호 (보고서 표기 43주)
R = {}

L = pl.read_parquet(os.path.join(EV, "listens.parquet"),
                    columns=["uid", "item_id", "timestamp", "is_organic", "played_ratio_pct"])
L = L.with_columns(pl.col("played_ratio_pct").clip(upper_bound=100).alias("r"),
                   (pl.col("timestamp") // WEEK).alias("w"))
P = pl.read_parquet(os.path.join(ROOT, "data", "processed", "midterm", "pairs_seed_answer.parquet"))
test_ans = P.filter(pl.col("period") == "test").select(pl.col("ans").alias("item_id"))

# ---------- 1) 스킵 기준 민감도 ----------
R["skip_share"] = {t: float((L["r"] < t).mean()) for t in (10, 20, 30, 40, 50)}

# ---------- 2) 곡 최소 상호작용 수 기준 ----------
#   학습 기간(34~41주) 청취 수를 곡별로 센다
train = L.filter(pl.col("w").is_between(33, 40))
cnt = train.group_by("item_id").len()
emb_ids = pl.read_parquet(os.path.join(ROOT, "data", "processed", "embeddings_50m.parquet"), columns=["item_id"])
ta = test_ans.join(cnt, on="item_id", how="left").with_columns(pl.col("len").fill_null(0))
R["min_count"] = {}
for m in (1, 3, 5, 10):
    kept = cnt.filter(pl.col("len") >= m)
    R["min_count"][m] = {
        "items_kept": kept.height,                                   # 기준을 넘는 곡 수
        "items_kept_with_emb": kept.join(emb_ids, on="item_id", how="semi").height,
        "test_answer_share_below": float((ta["len"] < m).mean()),    # 테스트 정답 중 기준 미달 곡 비율
    }
R["train_items_any"] = cnt.height

# ---------- 3) 학습 기간 길이 ----------
R["train_window"] = {}
for weeks in (4, 8, 16, 41):
    lo, hi = 41 - weeks, 40  # 0부터 센 주 번호: 검증 주(41) 직전까지
    tr = L.filter(pl.col("w").is_between(lo, hi))
    items = tr.select("item_id").unique()
    pp = P.filter(((pl.col("ts") // WEEK).is_between(lo, hi)))
    R["train_window"][weeks] = {
        "listens": tr.height,
        "train_pairs": pp.height,
        "test_answer_cold_share": float(1 - test_ans.join(items, on="item_id", how="semi").height / test_ans.height),
    }

with open(os.path.join(ROOT, "reports", "preproc_check.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2)
print(json.dumps(R, ensure_ascii=False, indent=2))
