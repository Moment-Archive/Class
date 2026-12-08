"""
03_check.py — 받은 데이터가 공식 통계와 맞는지 검증하고 data/README_data.md 로 기록

[왜 필요한가]
받은 데이터가 공식 통계와 다르면 이후 모든 수치가 틀린다. 첫 단계에서 바로 확인한다.

[입력 → 출력]
data/raw/, data/processed/embeddings_50m.parquet → data/README_data.md

[확인 방법]
data/README_data.md의 '일치' 열이 모두 ✅

[검증 항목] (계획서 '검증 항목' 기준)
1) 행 수가 공식 통계와 같은지 (사용자 10,000 · 곡 934,057 · 청취 46,467,212 · 좋아요 881,456 · 싫어요 107,776)
2) 각 파일의 컬럼과 타입
3) 오디오 임베딩 커버리지 (전체 곡 기준 / 좋아요 곡 기준), 임베딩 차원, 정규화 여부
4) is_organic 0/1 비율 (0/1의 의미는 문서마다 엇갈리므로 값 분포만 기록)
5) timestamp 최소·최대 및 전체 기간 (5초 단위 상대 시간이라는 설명을 그대로 확인)

[원리]
- 46.5M행 청취 로그는 polars의 lazy 스캔(scan_parquet)으로 읽는다.
  필요한 컬럼과 집계만 계산하도록 실행 계획을 최적화해 메모리를 아낀다.
- 커버리지는 '상호작용에 나온 곡 ID 집합'과 '임베딩이 있는 곡 ID 집합'의 교집합 크기 / 전자 크기 로 계산한다
  (polars의 semi join = 오른쪽 표에 키가 있는 왼쪽 행만 남김).

실행: python scripts/03_check.py
"""
import os
from datetime import datetime

import numpy as np
import polars as pl
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
EV = os.path.join(RAW, "flat", "50m")
EMB = os.path.join(ROOT, "data", "processed", "embeddings_50m.parquet")
README = os.path.join(ROOT, "data", "README_data.md")

EVENTS = ["listens", "likes", "dislikes", "unlikes", "undislikes"]
# Yambda 논문/데이터 카드의 50M 공식 통계
OFFICIAL = {"users": 10_000, "items": 934_057, "listens": 46_467_212,
            "likes": 881_456, "dislikes": 107_776}

lines = []  # README에 쓸 마크다운 줄들을 모아둔다


def out(s=""):
    """화면 출력과 README 기록을 동시에 한다."""
    print(s)
    lines.append(s)


def ok(a, b):
    return "✅" if a == b else "❌"


def main():
    # lazy 프레임: 아직 읽지 않고 '읽을 계획'만 만들어 둔다
    lf = {n: pl.scan_parquet(os.path.join(EV, f"{n}.parquet")) for n in EVENTS}

    out("# Yambda-50M 데이터 검증 결과")
    out()
    out(f"생성: `scripts/03_check.py` · {datetime.now():%Y-%m-%d %H:%M}")
    out()

    # ---------- 1) 행 수 / 사용자 수 / 곡 수 ----------
    out("## 1. 규모 (공식 통계 비교)")
    out()
    out("| 항목 | 측정값 | 공식값 | 일치 |")
    out("| --- | ---: | ---: | :---: |")
    counts = {n: pq.read_metadata(os.path.join(EV, f"{n}.parquet")).num_rows for n in EVENTS}
    # 모든 이벤트 파일의 uid, item_id를 합쳐 고유 개수를 센다
    all_ev = pl.concat([lf[n].select("uid", "item_id") for n in EVENTS])
    n_users = all_ev.select(pl.col("uid").n_unique()).collect().item()
    item_ids = all_ev.select("item_id").unique().collect()
    n_items = item_ids.height
    out(f"| 사용자 | {n_users:,} | {OFFICIAL['users']:,} | {ok(n_users, OFFICIAL['users'])} |")
    out(f"| 곡 | {n_items:,} | {OFFICIAL['items']:,} | {ok(n_items, OFFICIAL['items'])} |")
    for n in EVENTS:
        off = OFFICIAL.get(n)
        out(f"| {n} | {counts[n]:,} | {f'{off:,}' if off else '-'} | {ok(counts[n], off) if off else '-'} |")
    out()

    # 행렬 밀도(희소성): 상호작용한 (사용자, 곡) 쌍 수 / (사용자 수 × 곡 수)
    for n in ["listens", "likes"]:
        pairs = lf[n].select("uid", "item_id").unique().select(pl.len()).collect().item()
        out(f"- {n} 사용자-곡 고유 쌍 {pairs:,} → 밀도 {pairs / (n_users * n_items):.6%}")
    out()

    # ---------- 2) 컬럼과 타입 ----------
    out("## 2. 컬럼과 타입")
    out()
    for n in EVENTS:
        sch = pq.read_schema(os.path.join(EV, f"{n}.parquet"))
        out(f"- `{n}`: " + ", ".join(f"`{f.name}:{f.type}`" for f in sch))
    for n in ["artist_item_mapping", "album_item_mapping"]:
        p = os.path.join(RAW, f"{n}.parquet")
        sch = pq.read_schema(p)
        out(f"- `{n}` ({pq.read_metadata(p).num_rows:,}행): " + ", ".join(f"`{f.name}:{f.type}`" for f in sch))
    expected = ["uid", "item_id", "timestamp", "is_organic", "played_ratio_pct", "track_length_seconds"]
    got = pq.read_schema(os.path.join(EV, "listens.parquet")).names
    out(f"- listens 컬럼이 계획서와 같은 집합인지: {ok(sorted(got), sorted(expected))}")
    out()

    # ---------- 3) 오디오 임베딩 ----------
    out("## 3. 오디오 임베딩 (`data/processed/embeddings_50m.parquet`)")
    out()
    emb = pl.scan_parquet(EMB)
    emb_ids = emb.select("item_id").collect()
    n_emb = emb_ids.height
    n_emb_unique = emb_ids["item_id"].n_unique()
    # 임베딩 차원: 첫 행의 벡터 길이 + 모든 행의 길이가 같은지 확인
    lens = emb.select(pl.col("normalized_embed").list.len().alias("d")).collect()["d"]
    dim_min, dim_max = lens.min(), lens.max()
    # 정규화 확인: 앞 10,000행의 L2 노름이 1에 가까운지
    sample = np.array(emb.head(10_000).collect()["normalized_embed"].to_list(), dtype=np.float32)
    norms = np.linalg.norm(sample, axis=1)
    out(f"- 행 수 {n_emb:,} (고유 item_id {n_emb_unique:,}), 차원 {dim_min}" +
        ("" if dim_min == dim_max else f"~{dim_max} (행마다 다름!)"))
    out(f"- L2 노름(앞 1만 행): 평균 {norms.mean():.4f}, 최소 {norms.min():.4f}, 최대 {norms.max():.4f}")
    out(f"- 파일 크기 {os.path.getsize(EMB) / 1024**2:.1f} MiB")
    out()

    emb_set = emb_ids.unique()
    cov_all = item_ids.join(emb_set, on="item_id", how="semi").height  # 임베딩이 있는 50M 곡 수
    liked = lf["likes"].select("item_id").unique().collect()
    cov_like_items = liked.join(emb_set, on="item_id", how="semi").height
    # 이벤트 단위 커버리지: 좋아요 이벤트 중 해당 곡의 임베딩이 있는 비율
    like_ev = lf["likes"].select("item_id").collect()
    cov_like_ev = like_ev.join(emb_set, on="item_id", how="semi").height
    listen_ev_cov = (lf["listens"].select("item_id").join(emb_set.lazy(), on="item_id", how="semi")
                     .select(pl.len()).collect().item())
    out("| 기준 | 임베딩 있음 / 전체 | 비율 |")
    out("| --- | ---: | ---: |")
    out(f"| 50M 전체 곡 | {cov_all:,} / {n_items:,} | {cov_all / n_items:.2%} |")
    out(f"| 좋아요된 고유 곡 | {cov_like_items:,} / {liked.height:,} | {cov_like_items / liked.height:.2%} |")
    out(f"| 좋아요 이벤트 | {cov_like_ev:,} / {like_ev.height:,} | {cov_like_ev / like_ev.height:.2%} |")
    out(f"| 청취 이벤트 | {listen_ev_cov:,} / {counts['listens']:,} | {listen_ev_cov / counts['listens']:.2%} |")
    out()

    # ---------- 4) is_organic 분포 ----------
    out("## 4. `is_organic` 값 분포")
    out()
    out("0/1의 의미는 문서 설명이 엇갈리므로 값 분포만 기록한다 (EDA에서 의미 확인).")
    out()
    out("| 파일 | 0 | 1 | 1의 비율 |")
    out("| --- | ---: | ---: | ---: |")
    for n in EVENTS:
        vc = lf[n].group_by("is_organic").len().collect()
        d = dict(zip(vc["is_organic"].to_list(), vc["len"].to_list()))
        tot = sum(d.values())
        other = {k: v for k, v in d.items() if k not in (0, 1)}
        out(f"| {n} | {d.get(0, 0):,} | {d.get(1, 0):,} | {d.get(1, 0) / tot:.2%} |"
            + (f" 기타값 {other}" if other else ""))
    out()

    # ---------- 5) timestamp 범위 ----------
    out("## 5. `timestamp` 범위")
    out()
    out("timestamp는 실제 날짜가 아닌 상대 시간이다. 단위를 판별하려고 '5의 배수 비율'을 함께 센다:")
    out("값이 모두 5의 배수이면 '초 단위 값을 5초로 반올림'한 것이고, 계획서의 '1 단위 = 5초'가 아니다.")
    out()
    out("| 파일 | 최소 | 최대 | 기간(주, 초 단위) | 5의 배수 비율 |")
    out("| --- | ---: | ---: | ---: | ---: |")
    gmin, gmax = None, None
    for n in EVENTS:
        r = lf[n].select(
            pl.col("timestamp").min().alias("mn"),
            pl.col("timestamp").max().alias("mx"),
            ((pl.col("timestamp") % 5) == 0).mean().alias("m5"),  # 값 자체가 '초'라면 거의 100%가 5의 배수일 것
        ).collect().row(0)
        mn, mx, m5 = r
        gmin = mn if gmin is None else min(gmin, mn)
        gmax = mx if gmax is None else max(gmax, mx)
        all5 = m5 if n == EVENTS[0] else min(all5, m5)
        out(f"| {n} | {mn:,} | {mx:,} | {(mx - mn) / 604800:.1f} | {m5:.1%} |")
    out()
    # 604800 = 7일 × 86400초 (1주의 초 수)
    out(f"- 전체: {gmin:,} ~ {gmax:,} → 초 단위로 보면 {(gmax - gmin) / 604800:.1f}주 "
        f"({(gmax - gmin) / 86400:.0f}일). (×5초로 해석하면 {(gmax - gmin) * 5 / 604800:.0f}주가 되어 비현실적)")
    if all5 == 1.0:
        out("- 결론: 모든 값이 5의 배수 → **초 단위(5초 해상도)**. 분할 시 1주 = 604,800으로 계산한다.")
    out()

    # ---------- 부가: 청취 로그 기본 통계 ----------
    out("## 6. 청취 로그 부가 통계")
    out()
    r = lf["listens"].select(
        (pl.col("played_ratio_pct") < 30).mean().alias("skip"),
        (pl.col("played_ratio_pct") >= 80).mean().alias("full"),
        pl.col("played_ratio_pct").max().alias("pmax"),
        pl.col("track_length_seconds").median().alias("len_med"),
    ).collect().row(0)
    out(f"- 재생 비율 <30% (스킵) {r[0]:.1%}, ≥80% (완청) {r[1]:.1%}, 최대값 {r[2]}"
        + (" (100 초과 값 존재 → 되감기·반복 재생 추정, EDA에서 처리 결정)" if r[2] > 100 else ""))
    out(f"- 곡 길이 중앙값 {r[3]:.0f}초")
    per_user = lf["likes"].group_by("uid").len().collect()["len"]
    out(f"- 사용자당 좋아요 수: 중앙값 {per_user.median():.0f}, 평균 {per_user.mean():.1f}, "
        f"좋아요 있는 사용자 {per_user.len():,}명")
    out()

    with open(README, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n→ {README} 에 기록함")


if __name__ == "__main__":
    main()
