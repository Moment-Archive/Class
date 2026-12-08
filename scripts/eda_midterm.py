"""
eda_midterm.py — 중간 보고서용 탐색적 데이터 분석(EDA)

보고서(중간보고서_*.docx)의 정의를 그대로 코드로 옮겨, 표 3(기초 통계)·표 6(데이터 분할)·
그림 1·2와 '개선 근거' 수치를 계산한다. 모델 구현은 하지 않는다.

[보고서 정의 → 코드]
- 세션: 같은 사용자의 연속 청취 간격이 30분(1,800초) 이상이면 새 세션.
- 재생 비율: played_ratio_pct를 100으로 자름(clip). 30% 미만 = 스킵, 80% 이상 = 완청.
- 시드: 사용자가 직접 고른(is_organic = 1) 완청 곡.
- 정답: 같은 세션에서 시드 다음 10곡 안에 나온 곡 중, 직접 고르고(is_organic = 1)
        완청했거나 좋아요한 곡. 시드와 같은 곡(반복 재생)은 제외.
- '좋아요한 청취': 좋아요 이벤트마다, 같은 사용자·같은 곡에서 시간상 가장 가까운 청취(앞뒤 10분 이내)를
        찾아 그 청취에 좋아요 표시를 붙인다 (polars join_asof, strategy="nearest").
        [정정] 처음에는 '좋아요 이전의 청취'만 찾았는데(매칭률 34%), 진단해 보니 좋아요의 40%가
        가장 가까운 청취 기록보다 0~10분 '앞'에 있었다. 청취 기록이 재생이 끝난 시점에 남는 것으로 보여
        앞뒤 양쪽을 보도록 바꿨다.
- 주(week): timestamp // 604,800 (0부터 시작). 보고서 표기는 1부터이므로 +1 해서 출력.
  분할: 테스트 = 43주, 검증 = 42주, 학습 = 34~41주 (시드의 timestamp 기준).

실행: python scripts/eda_midterm.py   → reports/eda_results.json, reports/EDA_results.md, reports/figures/*.png
"""
import json
import os

import matplotlib

matplotlib.use("Agg")  # 화면 없이 파일로만 그림 저장
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(ROOT, "data", "raw", "flat", "50m")
RAW = os.path.join(ROOT, "data", "raw")
EMB = os.path.join(ROOT, "data", "processed", "embeddings_50m.parquet")
OUT = os.path.join(ROOT, "reports")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams["font.family"] = "Noto Sans CJK KR"  # 그림의 한글 라벨용 폰트
plt.rcParams["axes.unicode_minus"] = False

WEEK = 604_800          # 1주 = 7 × 86,400초
GAP = 1_800             # 세션 분리 기준 30분
NEXT_K = 10             # 시드 다음 몇 곡까지 정답 후보로 볼지
TEST_W, VAL_W = 42, 41  # 0부터 센 주 번호 (보고서 표기 43주, 42주)
TRAIN_W = (33, 40)      # 보고서 표기 34~41주 (최근 8주)
SEED = 42
rng = np.random.default_rng(SEED)

R = {}  # 결과를 모아 JSON으로 저장


def period_expr(ts_col: str) -> pl.Expr:
    """timestamp를 학습/검증/테스트/그 외 구간 이름으로 바꾸는 식."""
    w = pl.col(ts_col) // WEEK
    return (pl.when(w == TEST_W).then(pl.lit("test"))
            .when(w == VAL_W).then(pl.lit("val"))
            .when(w.is_between(*TRAIN_W)).then(pl.lit("train"))
            .otherwise(pl.lit("other")))


# ======================================================================
# 1. 청취 로그 읽기 + 재생 비율 자르기 + 좋아요 표시
# ======================================================================
print("[1] 청취 로그 로드")
L = pl.read_parquet(os.path.join(EV, "listens.parquet"))
L = L.with_columns(pl.col("played_ratio_pct").clip(upper_bound=100).alias("r"))  # 100 초과 → 100
likes = pl.read_parquet(os.path.join(EV, "likes.parquet"))

# 좋아요 이벤트 → 직전 청취 매칭. join_asof는 'on' 기준으로 정렬되어 있어야 한다.
lk = (likes.select("uid", "item_id", pl.col("timestamp").alias("like_ts")).sort("like_ts")
      .join_asof(L.select("uid", "item_id", pl.col("timestamp").alias("lts")).sort("lts"),
                 left_on="like_ts", right_on="lts", by=["uid", "item_id"],
                 strategy="nearest", tolerance=600))
R["likes_matched_to_listen"] = float(lk["lts"].is_not_null().mean())
liked_listens = (lk.drop_nulls("lts").select("uid", "item_id", pl.col("lts").alias("timestamp"))
                 .unique().with_columns(pl.lit(True).alias("liked")))
L = (L.join(liked_listens, on=["uid", "item_id", "timestamp"], how="left")
     .with_columns(pl.col("liked").fill_null(False)))

# ======================================================================
# 2. 세션 나누기
# ======================================================================
print("[2] 세션 분할")
L = L.sort(["uid", "timestamp"]).with_row_index("row")
gap = pl.col("timestamp").diff().over("uid")  # 같은 사용자 안에서 직전 청취와의 간격(초)
L = L.with_columns(gap.alias("gap"))
# 간격 분포와, 기준을 15/30/60분으로 바꿨을 때의 세션 수 (기준 확정 근거)
g = L["gap"].drop_nulls()
R["gap_pct"] = {f"p{q}": float(g.quantile(q / 100)) for q in (50, 75, 90, 95, 99)}
R["sessions_by_gap_min"] = {m: int((g >= m * 60).sum() + L["uid"].n_unique()) for m in (15, 30, 60)}
new_sess = pl.col("gap").is_null() | (pl.col("gap") >= GAP)  # 사용자 첫 청취 또는 30분 이상 공백
L = L.with_columns(new_sess.cast(pl.UInt32).cum_sum().alias("sid"))
n_sess = int(L["sid"].max())
R["sessions"] = n_sess
R["listens_per_session_mean"] = len(L) / n_sess
R["listens_per_session_median"] = float(L.group_by("sid").len()["len"].median())

# ======================================================================
# 3. 표 3 기초 통계
# ======================================================================
print("[3] 기초 통계")
R["n_listens"] = len(L)
R["n_likes"] = len(likes)
R["n_dislikes"] = pl.scan_parquet(os.path.join(EV, "dislikes.parquet")).select(pl.len()).collect().item()
R["ratio_skip"] = float((L["r"] < 30).mean())
R["ratio_partial"] = float(((L["r"] >= 30) & (L["r"] < 80)).mean())
R["ratio_full"] = float((L["r"] >= 80).mean())
R["organic0_listen_share"] = float((L["is_organic"] == 0).mean())

# 상위 1% 곡의 좋아요 점유율: 50M 전체 곡(934,057) 중 좋아요 수 상위 1% 곡
item_ids = pl.concat([pl.scan_parquet(os.path.join(EV, f"{n}.parquet")).select("item_id")
                      for n in ["listens", "likes", "dislikes", "unlikes", "undislikes"]]).unique().collect()
n_items = item_ids.height
like_cnt = likes.group_by("item_id").len().sort("len", descending=True)
top = int(np.ceil(n_items * 0.01))
R["n_items"] = n_items
R["top1pct_items"] = top
R["top1pct_like_share"] = float(like_cnt["len"][:top].sum() / len(likes))
R["items_with_like"] = like_cnt.height

# ======================================================================
# 4. 시드-정답 쌍 만들기
#    shift(-k): k칸 뒤(시드 다음 k번째 청취)의 값을 같은 행으로 당겨 온다.
#    다음 청취의 세션 번호가 같을 때만 '같은 세션에서 이어 들은 곡'으로 인정한다.
#    민감도 분석(70/80/90%)을 위해 일단 70% 기준으로 넉넉하게 만들고, 나중에 기준별로 거른다.
# ======================================================================
print("[4] 시드-정답 쌍 생성")
base = L.lazy().select("row", "uid", "sid", "item_id", "timestamp", "is_organic", "r", "liked")
parts = []
for k in range(1, NEXT_K + 1):
    nxt = [pl.col(c).shift(-k).alias(f"{c}_n") for c in ["sid", "item_id", "is_organic", "r", "liked"]]
    p = (base.with_columns(nxt)
         .filter((pl.col("is_organic") == 1) & (pl.col("r") >= 70)        # 시드 후보 (70%로 넉넉하게)
                 & (pl.col("sid_n") == pl.col("sid"))                      # 같은 세션
                 & (pl.col("is_organic_n") == 1)                           # 정답은 직접 고른 곡
                 & ((pl.col("r_n") >= 70) | pl.col("liked_n"))             # 완청 또는 좋아요
                 & (pl.col("item_id_n") != pl.col("item_id")))             # 시드 자신 반복은 제외
         .select("row", "uid", "sid", pl.col("item_id").alias("seed"), pl.col("timestamp").alias("ts"),
                 pl.col("r").alias("seed_r"), pl.col("item_id_n").alias("ans"),
                 pl.col("r_n").alias("ans_r"), pl.col("liked_n").alias("ans_liked"), pl.lit(k).alias("k")))
    parts.append(p)
P70 = (pl.concat(parts).collect()
       .sort("k").unique(["row", "ans"], keep="first")   # 같은 시드에서 같은 곡이 두 번 나오면 가까운 쪽만
       .with_columns(period_expr("ts").alias("period")))


def at_threshold(P: pl.DataFrame, t: int) -> pl.DataFrame:
    """완청 기준 t%로 시드·정답을 다시 거른다 (좋아요한 곡은 재생 비율과 상관없이 정답)."""
    return P.filter((pl.col("seed_r") >= t) & ((pl.col("ans_r") >= t) | pl.col("ans_liked")))


P = at_threshold(P70, 80)  # 본 분석 기준
R["pairs_by_threshold"] = {}
for t in (70, 80, 90):
    pt = at_threshold(P70, t).filter(pl.col("period") == "test")
    R["pairs_by_threshold"][t] = {"test_pairs": pt.height, "test_seeds_with_answer": pt["row"].n_unique()}
R["answers_liked_only_share"] = float((P["ans_liked"] & (P["ans_r"] < 80)).mean())  # 좋아요 덕분에 정답이 된 비율
R["answer_k_dist"] = {int(k): int(n) for k, n in P.group_by("k").len().sort("k").iter_rows()}

# ======================================================================
# 5. 표 6 데이터 분할 (세션은 시작 시각 기준, 쌍은 시드 시각 기준)
# ======================================================================
print("[5] 분할 통계")
sess_start = L.group_by("sid").agg(pl.col("timestamp").min().alias("ts"), pl.col("uid").first())
sess_period = sess_start.with_columns(period_expr("ts").alias("period"))
split = {}
for name in ["train", "val", "test"]:
    pp = P.filter(pl.col("period") == name)
    sp = sess_period.filter(pl.col("period") == name)
    split[name] = {
        "sessions": sp.height,
        "listens": int(L.filter(period_expr("timestamp") == name).height),
        "pairs": pp.height,
        "seeds_with_answer": pp["row"].n_unique(),
        "sessions_with_answer": pp["sid"].n_unique(),
        "users_with_answer": pp["uid"].n_unique(),
        "unique_seed_items": pp["seed"].n_unique(),
    }
R["split"] = split
# 중간보고서 수치 재현용 시드-정답 쌍 (기말 실험용 쌍은 04_build_pairs.py가 만든다)
os.makedirs(os.path.join(ROOT, "data", "processed", "midterm"), exist_ok=True)
P.write_parquet(os.path.join(ROOT, "data", "processed", "midterm", "pairs_seed_answer.parquet"))
# 정답이 있는 시드당 정답 수
R["answers_per_seed_test_mean"] = split["test"]["pairs"] / max(split["test"]["seeds_with_answer"], 1)

# 콜드 곡: 테스트 정답 곡 중 학습 기간(34~41주)의 청취·좋아요에 한 번도 없던 곡
train_items = pl.concat([
    L.filter(period_expr("timestamp") == "train").select("item_id"),
    likes.filter(period_expr("timestamp") == "train").select("item_id")]).unique()
before_test = L.filter((pl.col("timestamp") // WEEK) < TEST_W).select("item_id").unique()
test_ans = P.filter(pl.col("period") == "test").select(pl.col("ans").alias("item_id"))
R["cold_answer_share_vs_train8w"] = float(1 - test_ans.join(train_items, on="item_id", how="semi").height / test_ans.height)
R["cold_answer_share_vs_all_history"] = float(1 - test_ans.join(before_test, on="item_id", how="semi").height / test_ans.height)
test_seed = P.filter(pl.col("period") == "test").select(pl.col("seed").alias("item_id"))
R["cold_seed_share_vs_train8w"] = float(1 - test_seed.join(train_items, on="item_id", how="semi").height / test_seed.height)

# ======================================================================
# 6. 이어 들은 곡 중 시드와 같은 아티스트 / 같은 앨범 비율
#    곡 하나에 아티스트가 여럿일 수 있으므로 '하나라도 겹치면 같음'으로 본다.
# ======================================================================
print("[6] 같은 아티스트/앨범 비율")
pair_items = P.group_by(["seed", "ans"]).len()  # 같은 (시드, 정답) 조합은 묶어서 개수(len)로 가중
for name in ["artist", "album"]:
    m = pl.read_parquet(os.path.join(RAW, f"{name}_item_mapping.parquet"))
    col = f"{name}_id"
    same = (pair_items.join(m.rename({"item_id": "seed"}), on="seed")
            .join(m.rename({"item_id": "ans"}), on=["ans", col])   # 시드와 정답이 같은 아티스트(앨범) id를 공유
            .unique(["seed", "ans"]))
    R[f"same_{name}_share"] = float(same["len"].sum() / pair_items["len"].sum())
    R[f"{name}_mapping_item_coverage"] = float(item_ids.join(m, on="item_id", how="semi").height / n_items)
    # 테스트 구간만 따로
    pt = P.filter(pl.col("period") == "test").group_by(["seed", "ans"]).len()
    st = (pt.join(m.rename({"item_id": "seed"}), on="seed")
          .join(m.rename({"item_id": "ans"}), on=["ans", col]).unique(["seed", "ans"]))
    R[f"same_{name}_share_test"] = float(st["len"].sum() / pt["len"].sum())

# ======================================================================
# 7. 오디오 임베딩 분석 (Baseline 동기 / 개선 모델 근거)
# ======================================================================
print("[7] 오디오 임베딩 분석")
E = pl.read_parquet(EMB)
ids = E["item_id"].to_numpy()
X = np.asarray(E["normalized_embed"].to_list(), dtype=np.float32)  # (곡 수, 128), 각 행 길이 1
del E
idx = np.full(int(ids.max()) + 1, -1, dtype=np.int64)  # item_id → 행 번호 조회표
idx[ids] = np.arange(len(ids))


def lookup(a):
    a = np.asarray(a, dtype=np.int64)
    out = np.full(len(a), -1, dtype=np.int64)
    ok = a < len(idx)
    out[ok] = idx[a[ok]]
    return out


def cos(a_rows, b_rows):
    """정규화된 벡터라 내적 = 코사인 유사도."""
    return np.einsum("ij,ij->i", X[a_rows], X[b_rows])


# (a) 시드-정답 vs 시드-무작위 곡 vs 시드-스킵 곡 코사인 유사도 (학습 구간에서 표본 50만)
Ptr = P.filter(pl.col("period") == "train").sort(["row", "ans"])  # 정렬을 고정해 표본 추출 결과가 실행마다 같게 한다
s = Ptr.sample(n=min(500_000, Ptr.height), seed=SEED)
a, b = lookup(s["seed"]), lookup(s["ans"])
ok = (a >= 0) & (b >= 0)
cs_ans = cos(a[ok], b[ok])
rand = rng.integers(0, len(ids), ok.sum())
cs_rand = cos(a[ok], rand)
# 같은 세션에서 시드 바로 다음에 '직접 고른 곡을 30% 미만에서 넘긴' 경우 (스킵)
skip = (L.lazy().select("sid", "item_id", "timestamp", "is_organic", "r",
                        pl.col("sid").shift(-1).alias("sid_n"), pl.col("item_id").shift(-1).alias("it_n"),
                        pl.col("r").shift(-1).alias("r_n"))
        .filter((pl.col("is_organic") == 1) & (pl.col("r") >= 80) & (pl.col("sid_n") == pl.col("sid"))
                & (pl.col("r_n") < 30) & (pl.col("it_n") != pl.col("item_id")))
        .filter(period_expr("timestamp") == "train").collect())
skip = skip.sort(["sid", "timestamp"]).sample(n=min(500_000, skip.height), seed=SEED)
a2, b2 = lookup(skip["item_id"]), lookup(skip["it_n"])
ok2 = (a2 >= 0) & (b2 >= 0)
cs_skip = cos(a2[ok2], b2[ok2])
# 공정한 비교: 스킵은 '바로 다음 곡'이므로 정답도 바로 다음 곡(k = 1)만 따로 계산
k1 = s["k"].to_numpy()[ok] == 1
R["audio_cos"] = {"seed_answer_mean": float(cs_ans.mean()), "seed_answer_k1_mean": float(cs_ans[k1].mean()), "seed_next_skip_mean": float(cs_skip.mean()),
                  "seed_random_mean": float(cs_rand.mean()), "n": int(ok.sum())}

# (b) 같은 시드 곡이라도 세션(맥락)에 따라 이어 듣는 곡이 다른가?
#     같은 세션 안의 두 정답끼리 유사도 vs 같은 시드 곡을 다른 사용자가 들었을 때의 정답끼리 유사도
first2 = (Ptr.sort("k").group_by("row", maintain_order=True)
          .agg(pl.col("seed").first(), pl.col("uid").first(), pl.col("ans").head(2).alias("a2")))
within = first2.filter(pl.col("a2").list.len() == 2)
w_a, w_b = lookup(within["a2"].list.get(0)), lookup(within["a2"].list.get(1))
okw = (w_a >= 0) & (w_b >= 0)
cs_within = cos(w_a[okw], w_b[okw])
# 시드 곡별로 서로 다른 사용자 두 명의 첫 정답을 뽑아 비교
per_user = first2.with_columns(pl.col("a2").list.get(0).alias("a0")).unique(["seed", "uid"], keep="first")
multi = per_user.filter(pl.len().over("seed") >= 2).sort(["seed", "uid"])
pairs_x = multi.group_by("seed", maintain_order=True).agg(pl.col("a0").head(2))
x_a, x_b = lookup(pairs_x["a0"].list.get(0)), lookup(pairs_x["a0"].list.get(1))
okx = (x_a >= 0) & (x_b >= 0)
cs_across = cos(x_a[okx], x_b[okx])
# 같은 사용자가 같은 시드 곡을 서로 다른 세션에서 들었을 때의 첫 정답끼리 유사도.
# '다른 사용자' 비교는 맥락 차이와 사람(취향) 차이가 섞이므로, 사람을 고정하고 맥락만 바꾼 비교를 추가한다.
per_sess = (first2.join(Ptr.select("row", "sid").unique("row"), on="row")
            .with_columns(pl.col("a2").list.get(0).alias("a0")).unique(["seed", "uid", "sid"], keep="first"))
ms = per_sess.filter(pl.len().over(["seed", "uid"]) >= 2).sort(["seed", "uid", "sid"])
pairs_s = ms.group_by(["seed", "uid"], maintain_order=True).agg(pl.col("a0").head(2))
s_a, s_b = lookup(pairs_s["a0"].list.get(0)), lookup(pairs_s["a0"].list.get(1))
oks = (s_a >= 0) & (s_b >= 0)
cs_same_user = cos(s_a[oks], s_b[oks])
# 같은 곡을 습관적으로 이어 듣는 경우(두 정답이 같은 곡 → 유사도 1)를 빼고도 비교
same_item_u = (s_a[oks] == s_b[oks]); same_item_x = (x_a[okx] == x_b[okx])
R["audio_context_excl_identical"] = {
    "same_user_identical_answer_share": float(same_item_u.mean()),
    "same_user_mean_excl": float(cs_same_user[~same_item_u].mean()),
    "diff_users_identical_answer_share": float(same_item_x.mean()),
    "diff_users_mean_excl": float(cs_across[~same_item_x].mean())}
R["audio_context"] = {"same_seed_same_user_diff_session_mean": float(cs_same_user.mean()), "n_same_user": int(oks.sum()),"within_session_answers_mean": float(cs_within.mean()), "n_within": int(okw.sum()),
                      "same_seed_diff_users_answers_mean": float(cs_across.mean()), "n_across": int(okx.sum())}

# ======================================================================
# 8. 그림
# ======================================================================
print("[8] 그림 저장")
# 그림 1: 곡별 좋아요 수 분포 (로그-로그). 좋아요 0인 곡은 로그 축에 못 그리므로 따로 표기.
c = like_cnt["len"].to_numpy()
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
# 로그 간격 구간을 정수 경계(x.5)에 맞춰, 좋아요 1·2·3건처럼 작은 값에서 빈 구간이 생기지 않게 한다
bins = np.unique(np.round(np.logspace(0, np.log10(c.max() + 1), 40))) - 0.5
bins = np.append(bins, c.max() + 0.5)
ax[0].hist(c, bins=bins, color="#3b6ea5")
ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].set_xlabel("곡별 좋아요 수"); ax[0].set_ylabel("곡 수")
ax[0].set_title(f"좋아요 1건 이상 곡 {len(c):,}개 (전체 {n_items:,}곡 중)")
ax[1].plot(np.arange(1, len(c) + 1), c, color="#3b6ea5")
ax[1].set_xscale("log"); ax[1].set_yscale("log")
ax[1].axvline(top, color="#c0392b", ls="--")
ax[1].text(top * 1.3, c.max() / 3, f"상위 1% ({top:,}곡)\n좋아요의 {R['top1pct_like_share']:.1%}", color="#c0392b")
ax[1].set_xlabel("인기 순위"); ax[1].set_ylabel("좋아요 수")
ax[1].set_title("순위-빈도 (long-tail)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_like_longtail.png"), dpi=200); plt.close(fig)

# 그림 2: 재생 비율 분포 + 구간별 좋아요 전환율 (5% 구간)
# 100%(자른 값)는 95~100% 구간에 합친다
rb = (L.select((pl.col("r") // 5 * 5).clip(upper_bound=95).alias("bin"), "liked").group_by("bin")
      .agg(pl.len().alias("n"), pl.col("liked").mean().alias("like_rate")).sort("bin"))
R["like_rate_by_ratio_bin"] = {int(b): float(v) for b, v in rb.select("bin", "like_rate").iter_rows()}
fig, ax1 = plt.subplots(figsize=(9, 4))
ax1.bar(rb["bin"], rb["n"] / len(L) * 100, width=4.5, align="edge", color="#9db4cf")
ax1.set_xlim(-2, 102)
ax1.set_xlabel("재생 비율 (%, 100에서 자름, 5% 구간)"); ax1.set_ylabel("청취 비중 (%)")
for x in (30, 80):
    ax1.axvline(x, color="gray", ls=":")
ax2 = ax1.twinx()
ax2.plot(rb["bin"] + 2.5, rb["like_rate"] * 100, color="#c0392b", marker="o", ms=3)
ax2.set_ylabel("좋아요 전환율 (%)", color="#c0392b")
ax1.set_title(f"스킵(<30%) {R['ratio_skip']:.1%} · 부분 {R['ratio_partial']:.1%} · 완청(≥80%) {R['ratio_full']:.1%}")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_played_ratio.png"), dpi=200); plt.close(fig)

# 그림 3(보조): 시드-정답 / 시드-스킵 / 시드-무작위 오디오 유사도 분포
fig, ax = plt.subplots(figsize=(7, 3.6))
# 스킵 곡이 '바로 다음 곡'이므로 정답도 바로 다음 곡(k = 1)만 그려 같은 조건으로 비교한다
for v, lab, col in [(cs_ans[k1], "시드→바로 다음에 이어 들은 정답", "#2e86c1"), (cs_skip, "시드→바로 넘긴 곡", "#e67e22"),
                    (cs_rand, "시드→무작위 곡", "#7f8c8d")]:
    ax.hist(v, bins=80, range=(-0.5, 1), density=True, histtype="step", lw=1.6, label=f"{lab} (평균 {v.mean():.3f})", color=col)
ax.set_xlabel("오디오 임베딩 코사인 유사도"); ax.set_ylabel("밀도"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_audio_cos.png"), dpi=200); plt.close(fig)

with open(os.path.join(OUT, "eda_results.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2)
print(json.dumps(R, ensure_ascii=False, indent=2))
