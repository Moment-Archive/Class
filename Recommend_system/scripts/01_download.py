"""
01_download.py — Yambda-50M 상호작용·매핑 파일 다운로드

[왜 필요한가]
누가 실행하든 같은 원본에서 시작해야 같은 결과가 나온다. 그래서 받는 데이터 버전(저장소 커밋)을 고정한다.

[입력 → 출력]
Hugging Face yandex/yambda (커밋 4dcfdd37) → data/raw/flat/50m/*.parquet, data/raw/{artist,album}_item_mapping.parquet

[확인 방법]
scripts/verify_data.py의 A 항목: 받은 파일의 SHA-256이 Hugging Face 기록과 같은지

[무엇을 하는가]
Hugging Face Hub의 `yandex/yambda` 데이터셋 저장소에서
50M 규모의 상호작용 로그(청취/좋아요/싫어요/취소 이벤트)와
곡→아티스트, 곡→앨범 매핑 파일을 `data/raw/` 아래로 내려받는다.

[원리]
- hf_hub_download()는 저장소의 파일 하나를 HTTP로 받아 local_dir에 같은 경로 구조로 저장한다.
  이미 받은 파일이면 해시(etag)를 비교해 다시 받지 않으므로, 중간에 끊겨도 재실행하면 된다.
- multi_event.parquet은 아래 개별 파일들을 합친 것이라 중복이므로 받지 않는다.
- 13.8GB 오디오 임베딩은 크기가 커서 02_filter_embeddings.py에서 따로 처리한다.

실행: python scripts/01_download.py   (프로젝트 루트에서)
"""
import os
import time

from huggingface_hub import hf_hub_download

# 스크립트 위치 기준으로 프로젝트 루트를 잡아, 어디서 실행해도 같은 폴더에 저장되게 한다.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")

REPO = "yandex/yambda"  # Hugging Face 데이터셋 저장소 이름
# 저장소가 나중에 갱신되어도 같은 데이터를 받도록 커밋을 고정한다 (2026-11-24 다운로드 시점의 커밋).
# 받은 파일의 SHA-256은 scripts/verify_data.py가 Hugging Face 기록과 대조한다.
REVISION = "4dcfdd370180347ac75f6ece07d76cac196e3da4"

# 받을 파일 목록 (저장소 안의 경로). 계획서의 '데이터 다운로드' 표 기준.
FILES = [
    "flat/50m/listens.parquet",     # 청취 로그: 재생 비율(played_ratio_pct), organic 여부 포함 (~369MB)
    "flat/50m/likes.parquet",       # 좋아요 → 추천의 타깃(정답)
    "flat/50m/dislikes.parquet",    # 싫어요 → 실제 부정 샘플 (Ablation A3)
    "flat/50m/unlikes.parquet",     # 좋아요 취소 → 정답에서 제외하기 위해 필요
    "flat/50m/undislikes.parquet",  # 싫어요 취소 → 부정 샘플에서 제외하기 위해 필요
    "artist_item_mapping.parquet",  # 곡 → 아티스트 (분석용: 같은 아티스트 쏠림 확인)
    "album_item_mapping.parquet",   # 곡 → 앨범 (선택, 분석용)
]


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    for f in FILES:
        t0 = time.time()
        # repo_type="dataset": 모델 저장소가 아니라 데이터셋 저장소에서 받는다는 뜻
        path = hf_hub_download(REPO, f, repo_type="dataset", revision=REVISION, local_dir=RAW_DIR)
        size_mb = os.path.getsize(path) / 1024**2
        print(f"saved: {path}  ({size_mb:.1f} MB, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
