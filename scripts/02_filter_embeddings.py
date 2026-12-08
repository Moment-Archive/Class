"""
02_filter_embeddings.py — 오디오 임베딩을 50M 데이터에 등장하는 곡만 남겨 저장

[왜 필요한가]
13.8GB 원본에는 772만 곡의 오디오 벡터가 있지만, 50M 데이터에 나오는 곡은 93만 곡이다.
필요한 곡만 남겨 이후 단계가 가볍게 돌게 한다. 임베딩이 없는 곡은 시드·정답·후보에서 빠진다(중간보고서 2.5).

[입력 → 출력]
data/raw/embeddings.parquet + 50M 이벤트 파일 → data/processed/embeddings_50m.parquet (847,921곡)

[확인 방법]
scripts/verify_data.py의 E 항목: 원본에서 정확히 50M 곡만 골랐는지, 벡터 값이 원본과 같은지

[무엇을 하는가]
1) 50M 상호작용 파일들에서 등장하는 곡 ID(item_id) 집합을 만든다.
2) Yambda 전체(약 7.72M곡)의 오디오 임베딩 embeddings.parquet(13.8GB)를 받는다.
3) 파일을 row group 단위로 조금씩 읽으면서, 1)의 곡 ID에 속하는 행만 골라
   data/processed/embeddings_50m.parquet 로 저장한다.
4) 원본 13.8GB 파일은 결과를 확인한 뒤 `--delete-raw` 옵션을 줄 때만 지운다.

[원리]
- Parquet 파일은 내부가 여러 개의 row group(행 묶음)으로 나뉘어 있다.
  ParquetFile.read_row_group(i)로 한 묶음씩만 메모리에 올리면,
  13.8GB 전체를 한꺼번에 읽지 않아도 되어 메모리 초과(OOM)를 막을 수 있다.
- columns=[...]로 필요한 컬럼만 읽는다(컬럼 단위 저장 형식이라 나머지 컬럼은 디스크에서 읽지도 않음).
  normalized_embed는 L2 정규화된 임베딩이라 내적 = 코사인 유사도가 되어 1단계 베이스라인에 바로 쓸 수 있다.
- pyarrow.compute.is_in(열, value_set=집합)은 각 행의 item_id가 집합에 있는지를
  True/False 배열로 돌려주고(내부적으로 해시 조회), filter()가 True인 행만 남긴다.
- ParquetWriter는 걸러낸 조각을 같은 파일에 차례로 이어 쓴다(결과도 한 번에 메모리에 두지 않음).

실행:
  python scripts/02_filter_embeddings.py              # 다운로드 + 필터링
  python scripts/02_filter_embeddings.py --delete-raw # 필터 결과가 있으면 원본 삭제만 수행
"""
import argparse
import os
import time

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_PATH = os.path.join(PROC_DIR, "embeddings_50m.parquet")
RAW_EMB = os.path.join(RAW_DIR, "embeddings.parquet")

# 곡 ID를 모을 상호작용 파일들. 취소 이벤트(unlikes/undislikes)도 넣어 빠지는 곡이 없게 한다.
EVENT_FILES = ["listens", "likes", "dislikes", "unlikes", "undislikes"]


def collect_item_ids() -> pa.Array:
    """50M 데이터의 모든 이벤트 파일에서 item_id만 읽어 중복을 제거한 배열을 돌려준다."""
    src = [os.path.join(RAW_DIR, "flat", "50m", f"{n}.parquet") for n in EVENT_FILES]
    # columns=["item_id"]: 46.5M행 청취 로그라도 ID 컬럼 하나만 읽으므로 가볍다.
    keep = pl.concat([pl.read_parquet(p, columns=["item_id"]) for p in src]).unique()
    return keep["item_id"].to_arrow()


def filter_embeddings(keep_ids: pa.Array) -> None:
    pf = pq.ParquetFile(RAW_EMB)
    print("원본 임베딩 스키마:\n", pf.schema_arrow)
    print(f"원본 행 수: {pf.metadata.num_rows:,} / row group 수: {pf.num_row_groups}")

    # 임베딩 파일의 item_id 타입과 맞춰야 is_in이 동작하므로 타입을 통일한다.
    id_type = pf.schema_arrow.field("item_id").type
    keep_ids = keep_ids.cast(id_type)

    os.makedirs(PROC_DIR, exist_ok=True)
    tmp_path = OUT_PATH + ".tmp"  # 중간에 실패해도 불완전한 결과가 정식 파일명으로 남지 않게 임시 파일에 쓴다
    writer = None
    kept = 0
    t0 = time.time()
    for i in range(pf.num_row_groups):
        # 한 row group만 메모리에 올림 + 필요한 두 컬럼만 읽음
        t = pf.read_row_group(i, columns=["item_id", "normalized_embed"])
        mask = pc.is_in(t["item_id"], value_set=keep_ids)  # 50M에 등장하는 곡이면 True
        t = t.filter(mask)
        if writer is None:
            writer = pq.ParquetWriter(tmp_path, t.schema, compression="zstd")
        writer.write_table(t)
        kept += t.num_rows
        if (i + 1) % 20 == 0 or i + 1 == pf.num_row_groups:
            print(f"  row group {i + 1}/{pf.num_row_groups}  누적 보존 {kept:,}행  ({time.time() - t0:.0f}s)")
    writer.close()
    os.replace(tmp_path, OUT_PATH)  # 모든 row group 처리가 끝난 뒤에만 정식 파일명으로 바꾼다


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete-raw", action="store_true",
                    help="필터 결과 파일이 있으면 13.8GB 원본 임베딩을 삭제 (사용자 확인 후 실행)")
    args = ap.parse_args()

    if args.delete_raw:
        # 결과 파일이 정상적으로 존재할 때만 원본을 지운다 (안전장치)
        n = pq.read_metadata(OUT_PATH).num_rows
        assert n > 0, "필터 결과가 비어 있어 원본을 지우지 않습니다."
        os.remove(RAW_EMB)
        print(f"원본 삭제 완료: {RAW_EMB} (필터 결과 {n:,}행 유지)")
        return

    # 1) 50M 데이터에 등장하는 곡 ID
    keep_ids = collect_item_ids()
    print(f"50M 곡 수: {len(keep_ids):,}")

    # 2) 13.8GB 임베딩 다운로드 (이미 받았으면 건너뜀)
    t0 = time.time()
    hf_hub_download("yandex/yambda", "embeddings.parquet", repo_type="dataset",
                    revision="4dcfdd370180347ac75f6ece07d76cac196e3da4",  # 01_download.py와 같은 커밋으로 고정
                    local_dir=RAW_DIR)
    print(f"임베딩 다운로드 완료 ({os.path.getsize(RAW_EMB) / 1024**3:.2f} GiB, {time.time() - t0:.0f}s)")

    # 3) row group 단위 필터링
    filter_embeddings(keep_ids)

    # 4) 결과 확인. 원본 삭제는 사용자 확인 후 --delete-raw 로 따로 실행한다.
    n = pq.read_metadata(OUT_PATH).num_rows
    print(f"{n:,} rows kept -> {OUT_PATH} ({os.path.getsize(OUT_PATH) / 1024**2:.1f} MiB)")
    print(f"50M 곡 중 임베딩 보유 비율: {n / len(keep_ids):.4f}")
    print("원본 삭제: 확인 후 `python scripts/02_filter_embeddings.py --delete-raw`")


if __name__ == "__main__":
    main()
