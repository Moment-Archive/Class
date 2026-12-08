"""
verify_data.py — 실험 전에 데이터와 가공 파일이 제대로 준비되었는지 처음부터 다시 검증한다.

[왜 필요한가]
AI가 작성한 코드의 결과를 그대로 믿지 않고, 같은 정의를 다른 방식으로 다시 계산해 맞는지 확인한다.
교수님이 파이프라인을 실행한 뒤 이 스크립트를 돌리면, 결과가 이 프로젝트와 같은지 K 항목으로 바로 확인할 수 있다.

[검증 항목]
A. 원본 무결성: 원본 파일의 SHA-256이 Hugging Face 기록(커밋 4dcfdd37)과 같은가
B. 규모: 사용자·곡·이벤트 수가 공식 통계와 같은가
C. 스키마·결측·값 범위: 결측값, is_organic ∈ {0,1}, timestamp 범위·5초 단위, 재생 비율, 완전 중복 행
D. 정렬·동점: 파일이 (uid, timestamp) 순인지, 같은 시각(5초 단위)에 기록된 청취가 얼마나 되는지
E. 오디오 임베딩: 행 수·중복·차원·NaN·L2 노름(전체 행), 원본에서 정확히 50M 곡만 골랐는지, 벡터 값이 원본과 같은지
   (13.8GB 원본 embeddings.parquet이 없으면 원본 대조는 건너뛴다)
F. 아티스트·앨범 매핑: 임베딩 보유 곡을 얼마나 덮는지
G. 시드-정답 쌍: 04_build_pairs.py와 '다른 방식(세션 내 위치로 join)'으로 다시 만들어 pairs.parquet과 비교
H. 평가 질의: 세션당 1개, 정답 목록이 쌍 파일과 일치, 같은 방식으로 다시 뽑아도 같은지
I. 기간 경계 누수: 학습 쌍의 정답이 검증·테스트 주에 있지 않은지
J. 질의 정답 직접 판정: 질의마다 원본에서 시드 다음 10곡을 하나씩 보고(단순 반복문) 정답을 다시 판정해 저장된 정답과 비교
K. 산출물 해시: 가공 파일의 SHA-256이 이 프로젝트에서 만든 파일과 같은지 (같으면 바이트 단위로 같은 데이터)

[독립성] 정의(세션 30분, 다음 10곡, 완청 80%, 기간)를 common.py에서 가져오지 않고 중간보고서 값으로 여기 다시 적는다.
common.py의 값이 실수로 바뀌면 이 검증에서 불일치로 드러난다.

실행: python scripts/verify_data.py → reports/data_verification.json (콘솔에 요약 출력)
"""
import hashlib
import json
import os
import time

import numpy as np
import polars as pl
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
EV = os.path.join(RAW, "flat", "50m")
PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "reports", "data_verification.json")

WEEK, GAP, NEXT_K = 604_800, 1_800, 10
TEST_W, VAL_W, TRAIN_W = 42, 41, (33, 40)   # 0부터 센 주 번호 (보고서 표기 43, 42, 34~41주)
SEED = 42
R = {}
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


def week_period(col: str) -> pl.Expr:
    w = pl.col(col) // WEEK
    return (pl.when(w == TEST_W).then(pl.lit("test")).when(w == VAL_W).then(pl.lit("val"))
            .when(w.is_between(*TRAIN_W)).then(pl.lit("train")).otherwise(pl.lit("other")))


# ====================================================================== A. 원본 무결성
# 기대 해시 = Hugging Face의 LFS etag(SHA-256), 커밋 4dcfdd370180347ac75f6ece07d76cac196e3da4.
# 코드에 고정해 두어, 원본을 HF가 아닌 경로(예: 구글 드라이브)로 받아도 같은 파일인지 확인할 수 있다.
EXPECTED_SHA256 = {
    "flat/50m/listens.parquet": "eed9cbd094af1e189507d2f8132a0dc9653b90e65480125c7cdccd601e0592d1",
    "flat/50m/likes.parquet": "694087077dbacfcc1d22a5ca85cc6bd8ab182361933406e60500624c6a422bc4",
    "flat/50m/dislikes.parquet": "64f240a6d62b8acdfa6efae660a54d10ebc64f9f2f0aeeef8e6bb0dbe7dc2802",
    "flat/50m/unlikes.parquet": "532213992934de765874691ac145324078e61987df26c88e1d671d23f8853180",
    "flat/50m/undislikes.parquet": "8cdbcf6e7e79491d560637057ba8ac078dd1610a3fab15442b6f12e45069ef85",
    "artist_item_mapping.parquet": "cf1110aa2413ed70008ec9232d395660b2181ffda731002fb74da54e87b6f25d",
    "album_item_mapping.parquet": "559b6576063d96280414574b32292eee7b47ee0b9f2952cb3ae670a5d19125e4",
    "embeddings.parquet": "c8959a584257473ab9f5dab7e88b05ea3d03b4daf7c16e9a617e8e216d811c83",
}
log("A. SHA-256 확인")
A = {}
for rel, expected_hash in EXPECTED_SHA256.items():
    path = os.path.join(RAW, rel)
    if not os.path.exists(path):          # 13.8GB 원본 임베딩은 필터 후 지웠을 수 있다
        A[rel] = {"match": None, "note": "파일 없음 (건너뜀)"}
        continue
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):   # 16MB씩 읽어 메모리 사용을 줄인다
            h.update(chunk)
    A[rel] = {"match": h.hexdigest() == expected_hash}
R["A_sha256"] = A
log(f"   일치 {sum(v['match'] is True for v in A.values())}개, 불일치 {sum(v['match'] is False for v in A.values())}개, "
    f"없음 {sum(v['match'] is None for v in A.values())}개")

# ====================================================================== B·C. 규모, 스키마, 값 범위
log("B·C. 규모·결측·값 범위")
ev = {n: pl.read_parquet(os.path.join(EV, f"{n}.parquet")) for n in ["listens", "likes", "dislikes", "unlikes", "undislikes"]}
L = ev["listens"]
items_all = pl.concat([d.select("item_id") for d in ev.values()]).unique()
official = {"users": 10_000, "items": 934_057, "listens": 46_467_212, "likes": 881_456, "dislikes": 107_776}
measured = {"users": pl.concat([d.select("uid") for d in ev.values()]).n_unique(), "items": items_all.height,
            "listens": L.height, "likes": ev["likes"].height, "dislikes": ev["dislikes"].height}
R["B_counts"] = {k: {"measured": measured[k], "official": official[k], "match": measured[k] == official[k]} for k in official}
C = {}
for n, d in ev.items():
    C[n] = {"nulls": int(sum(d.null_count().row(0))),
            "exact_duplicate_rows": d.height - d.unique().height,
            "is_organic_values": sorted(d["is_organic"].unique().to_list()),
            "ts_min": int(d["timestamp"].min()), "ts_max": int(d["timestamp"].max()),
            "ts_all_multiple_of_5": bool((d["timestamp"] % 5 == 0).all())}
C["listens"].update({"played_ratio_min": int(L["played_ratio_pct"].min()), "played_ratio_max": int(L["played_ratio_pct"].max()),
                     "played_ratio_over_100": int((L["played_ratio_pct"] > 100).sum()),
                     "track_length_zero": int((L["track_length_seconds"] == 0).sum())})
R["C_values"] = C

# ====================================================================== D. 정렬·동점
log("D. 정렬·동점")
srt = L.select(((pl.col("uid").diff() > 0) | ((pl.col("uid").diff() == 0) & (pl.col("timestamp").diff() >= 0))).alias("ok"))
ties = L.group_by(["uid", "timestamp"]).agg(pl.len().alias("n"), (pl.col("played_ratio_pct") >= 80).sum().alias("n80")).filter(pl.col("n") > 1)
R["D_order"] = {"file_sorted_by_uid_ts": bool(srt["ok"][1:].all()),
                "listens_in_same_ts_groups": int(ties["n"].sum()), "share": float(ties["n"].sum() / L.height),
                "same_ts_groups_with_2plus_full_plays": int((ties["n80"] >= 2).sum())}

# ====================================================================== E. 오디오 임베딩
log("E. 임베딩 (원본 13.8GB와 대조)")
tb = pq.read_table(os.path.join(PROC, "embeddings_50m.parquet"))
pid = tb.column("item_id").to_numpy()
pv = tb.column("normalized_embed").combine_chunks().flatten().to_numpy().reshape(len(pid), -1)
norms = np.linalg.norm(pv, axis=1)
R["E_embeddings"] = {
    "rows": int(len(pid)), "unique_ids": int(len(np.unique(pid))), "dim": int(pv.shape[1]),
    "nan": int(np.isnan(pv).sum()), "norm_min": float(norms.min()), "norm_max": float(norms.max()),
    "coverage_of_50m_items": float(len(pid) / items_all.height),
}
RAW_EMB = os.path.join(RAW, "embeddings.parquet")
if os.path.exists(RAW_EMB):
    # 원본에서 item_id만 읽어, '원본에 있으면서 50M에 등장하는 곡'을 직접 계산
    raw_pf = pq.ParquetFile(RAW_EMB)
    raw_ids = pq.read_table(RAW_EMB, columns=["item_id"]).column("item_id").to_numpy()
    expected = np.intersect1d(np.unique(raw_ids), items_all["item_id"].to_numpy().astype(raw_ids.dtype))
    # 벡터 값 비교: 원본을 row group 단위로 읽어 50M 곡만 골라 정렬한 뒤 저장 파일과 원소 단위로 비교
    keep = pc.cast(items_all["item_id"].to_arrow(), raw_pf.schema_arrow.field("item_id").type)
    ri, rv = [], []
    for g in range(raw_pf.num_row_groups):
        t = raw_pf.read_row_group(g, columns=["item_id", "normalized_embed"])
        t = t.filter(pc.is_in(t["item_id"], value_set=keep))
        ri.append(t.column("item_id").to_numpy())
        rv.append(t.column("normalized_embed").combine_chunks().flatten().to_numpy().reshape(t.num_rows, -1))
    ri, rv = np.concatenate(ri), np.concatenate(rv)
    o1, o2 = np.argsort(pid), np.argsort(ri)
    R["E_embeddings"].update({
        "raw_rows": int(len(raw_ids)), "raw_unique_ids": int(len(np.unique(raw_ids))),
        "ids_equal_expected_intersection": bool(np.array_equal(np.sort(pid), expected)),
        "vectors_identical_to_raw": bool(np.array_equal(pid[o1], ri[o2]) and np.array_equal(pv[o1], rv[o2]))})
    del rv, raw_ids
else:
    R["E_embeddings"]["raw_check"] = "원본 embeddings.parquet 없음 (건너뜀)"
emb_ids = pl.Series("item_id", pid)
del tb, pv

# ====================================================================== F. 매핑
log("F. 아티스트·앨범 매핑")
F = {}
for name in ["artist", "album"]:
    m = pl.read_parquet(os.path.join(RAW, f"{name}_item_mapping.parquet"))
    per_item = m.filter(pl.col("item_id").is_in(emb_ids.implode())).group_by("item_id").len()
    F[name] = {"emb_items_covered": float(per_item.height / len(emb_ids)),
               "emb_items_with_multiple": float((per_item["len"] > 1).mean())}
R["F_mapping"] = F

# ====================================================================== G. 시드-정답 쌍 재계산
# 04_build_pairs.py는 shift(-k)로 만든다. 여기서는 세션 번호·세션 내 위치를 따로 계산하고 (세션, 위치+k)로 join해 만든다.
log("G. 쌍 재계산")
X = (L.with_row_index("row")   # 파일이 (uid, timestamp) 순이므로 행 번호 = 모든 산출물의 row
     .with_columns(pl.col("played_ratio_pct").clip(upper_bound=100).alias("r"),
                   ((pl.col("uid") != pl.col("uid").shift(1)) | (pl.col("timestamp") - pl.col("timestamp").shift(1) >= GAP))
                   .fill_null(True).cum_sum().alias("sid2")))
X = X.with_columns((pl.col("row") - pl.col("row").min().over("sid2")).alias("pos"))
good = (X.filter((pl.col("is_organic") == 1) & (pl.col("r") >= 80) & pl.col("item_id").is_in(emb_ids.implode()))
        .select("row", "sid2", "pos", "item_id", "timestamp"))
parts = []
for k in range(1, NEXT_K + 1):
    parts.append(good.with_columns((pl.col("pos") + k).alias("pos"))
                 .join(good.select("sid2", "pos", pl.col("item_id").alias("ans"), pl.col("timestamp").alias("ans_ts")), on=["sid2", "pos"])
                 .filter(pl.col("ans") != pl.col("item_id"))
                 .select("row", "ans", "ans_ts", pl.col("timestamp").alias("ts"), pl.lit(k).cast(pl.UInt8).alias("k")))
G2 = pl.concat(parts)
G2 = (G2.group_by(["row", "ans"]).agg(pl.all().sort_by("k").first())          # 같은 곡은 가장 가까운 위치 하나만
      .with_columns(pl.when(week_period("ts") == week_period("ans_ts")).then(week_period("ts"))
                    .otherwise(pl.lit("cross")).alias("period")))
P = pl.read_parquet(os.path.join(PROC, "pairs.parquet"))
key = ["row", "ans", "k", "ans_ts", "period"]
seed_chk = P.select("row", "seed", "ts").join(X.select("row", pl.col("item_id").alias("i"), pl.col("timestamp").alias("t")), on="row")
sess = X.group_by("sid2").agg(pl.col("timestamp").min().alias("ts")).with_columns(week_period("ts").alias("period"))
R["G_pairs"] = {
    "file_pairs": P.height, "recomputed_pairs": G2.height,
    "file_not_in_recompute": P.select(key).join(G2.select(key), on=key, how="anti").height,
    "recompute_not_in_file": G2.select(key).join(P.select(key), on=key, how="anti").height,
    "seed_matches_listen_row": bool(((seed_chk["seed"] == seed_chk["i"]) & (seed_chk["ts"] == seed_chk["t"])).all()),
    "full_play_only": bool(((P["seed_r"] >= 80) & (P["ans_r"] >= 80)).all()),
    "all_items_have_embedding": bool(P["seed"].is_in(emb_ids.implode()).all() and P["ans"].is_in(emb_ids.implode()).all()),
    "sessions_total": int(sess.height),
    "by_period": {p: {"sessions_started": int(sess.filter(pl.col("period") == p).height),
                      "pairs": int(P.filter(pl.col("period") == p).height),
                      "seeds": int(P.filter(pl.col("period") == p)["row"].n_unique())} for p in ["train", "val", "test", "cross"]},
}
# 중간보고서용 쌍(eda_midterm.py가 만든 파일)이 있으면 무엇이 달라졌는지 나눠 센다
MID = os.path.join(PROC, "midterm", "pairs_seed_answer.parquet")
if os.path.exists(MID):
    M = pl.read_parquet(MID, columns=["row", "seed", "ans", "ans_r", "ans_liked"])
    emb_ok = pl.col("seed").is_in(emb_ids.implode()) & pl.col("ans").is_in(emb_ids.implode())
    R["G_pairs"]["vs_midterm"] = {
        "midterm_pairs": M.height,
        "removed_no_embedding": M.filter(~emb_ok).height,
        "removed_liked_only": M.filter(emb_ok & (pl.col("ans_r") < 80)).height,
        "added_dedup_order_fix": P.join(M, on=["row", "ans"], how="anti").height,
        "now_cross_period": P.filter(pl.col("period") == "cross").height,
    }

# ====================================================================== H. 평가 질의
log("H. 평가 질의")
H = {}
for per in ["val", "test"]:
    q = pl.read_parquet(os.path.join(PROC, f"eval_queries_{per}.parquet"))
    pp = P.filter(pl.col("period") == per)
    # 05_eval_queries.py와 같은 방식으로 다시 뽑아 비교 (실행할 때마다 같은 질의가 나오는지)
    seeds = pp.select("row", "sid", "uid", "seed", "ts").unique("row").sort("row")
    pick = seeds.sample(fraction=1.0, shuffle=True, seed=SEED).unique("sid", keep="first", maintain_order=True).sort("sid")
    q2 = pick.join(pp.group_by("row").agg(pl.col("ans").sort().alias("answers")), on="row").sort("sid")
    rowchk = q.join(X.select("row", pl.col("uid").alias("u"), pl.col("item_id").alias("i"), pl.col("timestamp").alias("t")), on="row")
    H[per] = {"queries": q.height, "users": q["uid"].n_unique(),
              "one_per_session": q["sid"].n_unique() == q.height,
              "every_session_with_answer_has_query": q.height == pp["sid"].n_unique(),
              "row_points_to_seed_listen": bool(((rowchk["u"] == rowchk["uid"]) & (rowchk["i"] == rowchk["seed"]) & (rowchk["t"] == rowchk["ts"])).all()),
              "seed_week_correct": bool((q.select(week_period("ts").alias("p"))["p"] == per).all()),
              "answers_equal_all_pairs_of_seed": q.select("row", "answers").equals(
                  q.select("row").join(pp.group_by("row").agg(pl.col("ans").sort().alias("answers")), on="row", how="left")),
              "answers_mean": float(q["answers"].list.len().mean()),
              "reselection_identical": q.equals(q2.select(q.columns))}
    MQ = os.path.join(PROC, "midterm", f"eval_queries_{per}.parquet")
    if os.path.exists(MQ):
        mq = pl.read_parquet(MQ, columns=["row"])
        H[per]["midterm_queries"] = mq.height
        H[per]["same_seed_as_midterm"] = q.join(mq, on="row", how="semi").height
R["H_queries"] = H

# ====================================================================== I. 기간 경계
log("I. 기간 경계")
wk = pl.col("ans_ts") // WEEK
R["I_boundary"] = {
    "train_pairs_answer_outside_train_weeks": P.filter((pl.col("period") == "train") & ~wk.is_between(*TRAIN_W)).height,
    "val_pairs_answer_outside_val_week": P.filter((pl.col("period") == "val") & (wk != VAL_W)).height,
    "test_pairs_answer_outside_test_week": P.filter((pl.col("period") == "test") & (wk != TEST_W)).height,
    "same_ts_pair_share": float((P["ans_ts"] == P["ts"]).mean()),
}

# ====================================================================== J. 질의 정답 직접 판정
# G는 쌍 파일 전체를 다른 방식으로 다시 만든 것이고, 여기서는 질의 하나하나를 사람이 판정하듯 반복문으로 확인한다.
log("J. 질의 정답 직접 판정")
it_a, org_a = X["item_id"].to_numpy(), X["is_organic"].to_numpy()
r_a, sid_a, ts_a = X["r"].to_numpy(), X["sid2"].to_numpy(), X["timestamp"].to_numpy()
has_emb = np.zeros(int(it_a.max()) + 1, dtype=bool)
e = emb_ids.to_numpy(); has_emb[e[e <= it_a.max()]] = True
first_row = X.group_by("sid2").agg(pl.col("row").min().alias("s0")).sort("sid2")["s0"].to_numpy()  # sid2는 1부터 연속
J = {}
for per in ["val", "test"]:
    q = pl.read_parquet(os.path.join(PROC, f"eval_queries_{per}.parquet"))
    match, n_ans, heard_before = 0, 0, 0
    for row, answers in zip(q["row"].to_list(), q["answers"].to_list()):
        found = set()
        for k in range(1, NEXT_K + 1):
            j = row + k
            if j >= len(it_a) or sid_a[j] != sid_a[row]:
                break                                            # 세션이 끝났으면 멈춘다
            if (org_a[j] == 1 and r_a[j] >= 80 and it_a[j] != it_a[row] and has_emb[it_a[j]]
                    and ts_a[j] // WEEK == ts_a[row] // WEEK):   # 직접 고름, 완청, 시드와 다른 곡, 임베딩 보유, 같은 주
                found.add(int(it_a[j]))
        match += found == set(answers)
        n_ans += len(found)
        heard_before += len(found & set(it_a[first_row[sid_a[row] - 1]:row].tolist()))
    J[per] = {"queries": q.height, "answers_match": match, "all_match": match == q.height,
              "answers_heard_earlier_in_session": heard_before / max(n_ans, 1)}
R["J_answers_direct"] = J

# ====================================================================== K. 산출물 해시
# 같은 원본·같은 라이브러리 버전이면 04·05 스크립트는 바이트 단위로 같은 파일을 만든다(클린룸에서 확인).
# 기대값은 2026-12-07 이 프로젝트에서 만든 파일의 해시다. 다르면 내용 비교가 필요하다.
log("K. 산출물 해시")
EXPECTED_OUTPUT_SHA256 = {
    "embeddings_50m.parquet": "70bcf1610d91b19c3edba6f25e97d46bca7310b61ccf2cb47b00f67eb924b9c7",
    "pairs.parquet": "fe4d6341deedd654cffceefac57fcc0b052ec2ab5efe7de431d1e4a4c29a18fb",
    "eval_queries_val.parquet": "1a2875ffb0afaff47daa22e8533a28afc0e175ab520d0de2e8eac3123894bdc2",
    "eval_queries_test.parquet": "f14c7b6aa0dcecbbe526470a2f49e125f667837252e3e47bf6665135272e4f2e",
}
K = {}
for name, expected_hash in EXPECTED_OUTPUT_SHA256.items():
    h = hashlib.sha256()
    with open(os.path.join(PROC, name), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    K[name] = h.hexdigest() == expected_hash
R["K_output_sha256"] = K

with open(OUT, "w") as f:
    json.dump(R, f, ensure_ascii=False, indent=2, default=str)
log(f"저장: {OUT}")
print(json.dumps(R, ensure_ascii=False, indent=1, default=str))
