"""
common.py — 모든 스크립트가 함께 쓰는 정의(중간보고서 기준)와 경로를 한 곳에 모은 모듈.

정의를 스크립트마다 따로 적으면 한쪽만 바뀌어 보고서와 코드가 어긋날 수 있으므로,
기준값은 여기서만 바꾼다. 괄호 안은 중간보고서의 해당 절이다.

- 세션(2.5): 같은 사용자의 연속 청취 간격이 30분(1,800초) 이상이면 새 세션
- 재생 비율(2.3, 2.5): played_ratio_pct를 100에서 자른다. 80% 이상 = 완청
- 시드(1.3, 2.5): 사용자가 직접 고른(is_organic = 1) 완청 곡
- 정답(1.3, 2.5): 같은 세션에서 시드 다음 10곡 안에 나온, 직접 고른 완청 곡. 좋아요는 조건에 넣지 않는다.
                  같은 아티스트·앨범 곡도 포함하고, 시드와 같은 곡(반복 재생)은 제외한다.
- 오디오 임베딩이 없는 곡(2.5): 시드·정답·후보에서 제외 (임베딩 보유 847,921곡만 사용)
- 분할(4.1): 전역 시간 분할. 학습 = 34~41주, 검증 = 42주, 테스트 = 43주 (1주 = 604,800초)
- 랜덤 시드(4.1): 42로 고정

주 번호: timestamp // 604,800은 0부터 시작하므로 보고서의 'n주'는 코드에서 n-1이다.
"""
import os

import polars as pl

# ---------------------------------------------------------------- 경로 (프로젝트 루트 기준, 어디서 실행해도 같다)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
EVENTS = os.path.join(RAW, "flat", "50m")
PROC = os.path.join(ROOT, "data", "processed")
REPORTS = os.path.join(ROOT, "reports")
EMB_PATH = os.path.join(PROC, "embeddings_50m.parquet")
PAIRS_PATH = os.path.join(PROC, "pairs.parquet")


def queries_path(period: str) -> str:
    """평가 질의 파일 경로 (period = 'val' 또는 'test')."""
    return os.path.join(PROC, f"eval_queries_{period}.parquet")


# ---------------------------------------------------------------- 정의 (중간보고서)
WEEK = 604_800            # 1주 = 7 × 86,400초
SESSION_GAP = 1_800       # 30분 이상 공백이면 새 세션
NEXT_K = 10               # 시드 다음 몇 곡까지 정답 범위로 볼지
RATIO_CLIP = 100          # 재생 비율 상한 (되감기·반복으로 100을 넘는 값)
FULL_PLAY = 80            # 완청 기준(%)
SKIP = 30                 # 스킵 기준(%): 정답·평가에는 쓰지 않고, 개선 모델의 특징·부정 샘플에만 사용
TRAIN_WEEKS = (33, 40)    # 보고서 표기 34~41주 (최근 8주)
VAL_WEEK = 41             # 보고서 표기 42주
TEST_WEEK = 42            # 보고서 표기 43주
SEED = 42                 # 모든 무작위 선택에 쓰는 고정 시드


def period_of(ts_col: str) -> pl.Expr:
    """timestamp 열을 'train' / 'val' / 'test' / 'other' 기간 이름으로 바꾸는 식."""
    w = pl.col(ts_col) // WEEK
    return (pl.when(w == TEST_WEEK).then(pl.lit("test"))
            .when(w == VAL_WEEK).then(pl.lit("val"))
            .when(w.is_between(*TRAIN_WEEKS)).then(pl.lit("train"))
            .otherwise(pl.lit("other")))


def embedding_ids() -> pl.Series:
    """오디오 임베딩이 있는 곡 ID (847,921개)."""
    return pl.read_parquet(EMB_PATH, columns=["item_id"])["item_id"]


def load_listens(columns=("uid", "item_id", "timestamp", "is_organic", "played_ratio_pct")) -> pl.DataFrame:
    """
    청취 로그를 파일 순서 그대로 읽고, 행 번호(row)·재생 비율(r)·세션 번호(sid)를 붙인다.

    [왜 다시 정렬하지 않는가]
    timestamp가 5초 단위로 반올림되어 있어 같은 사용자·같은 시각의 청취가 전체의 28%이다.
    이 청취들의 순서는 정렬 방법에 따라 바뀔 수 있으므로, 이미 (uid, timestamp) 순으로 저장된
    원본 파일의 순서를 그대로 쓴다. row = 원본 파일의 행 번호이고, 모든 산출물이 이 번호로 청취를 가리킨다.
    """
    cols = list(dict.fromkeys(["uid", "timestamp", *columns]))
    L = pl.read_parquet(os.path.join(EVENTS, "listens.parquet"), columns=cols)
    ok = L.select(((pl.col("uid").diff() > 0) |
                   ((pl.col("uid").diff() == 0) & (pl.col("timestamp").diff() >= 0))).alias("ok"))["ok"][1:].all()
    assert ok, "listens.parquet이 (uid, timestamp) 순이 아니다: 원본 파일이 바뀌었는지 확인"
    gap = pl.col("timestamp").diff().over("uid")              # 같은 사용자의 직전 청취와의 간격(초)
    new_session = gap.is_null() | (gap >= SESSION_GAP)        # 사용자의 첫 청취 또는 30분 이상 공백
    L = L.with_row_index("row").with_columns(new_session.cast(pl.UInt32).cum_sum().alias("sid"))
    if "played_ratio_pct" in L.columns:
        L = L.with_columns(pl.col("played_ratio_pct").clip(upper_bound=RATIO_CLIP).alias("r"))
    return L
