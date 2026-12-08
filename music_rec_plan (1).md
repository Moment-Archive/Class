# 음악 추천 미니 프로젝트 — 중간 보고서 작성 계획

> **Claude Code에게 (이번 작업 범위)**
> 1. 아래 "데이터 다운로드" 섹션의 `scripts/01_download.py`, `02_filter_embeddings.py`, `03_check.py`를 만들고 실행한다.
> 2. 모든 스크립트에 한국어 주석을 단다 (과제 필수: 코드 원리를 이해했음을 보여야 함).
> 3. 13.8GB 원본 임베딩은 필터 결과를 확인한 뒤 **사용자에게 물어보고** 삭제한다.
> 4. `03_check.py` 결과(행 수, 임베딩 차원·커버리지, timestamp 범위 등)를 `data/README_data.md`에 기록하고 요약해 보고한다.
> 5. 작업 로그를 남긴다 (기말 제출물에 LLM 작업 로그 원본이 필수).
> 6. 모델 구현은 아직 하지 않는다. 나머지 섹션은 프로젝트 맥락 설명이다.

작성일: 2026-11-21

## 요약

주제는 **스포티파이처럼 곡의 분위기(사운드)를 반영하는 음악 추천**이고, 데이터셋은 **Yambda-50M**(Yandex Music, 2025 공개)을 사용한다. Yambda는 청취·좋아요 기록과 함께 곡별 오디오 임베딩(스펙트로그램 CNN)을 제공해, 협업 필터링에 사운드 정보를 더하는 실험을 바로 할 수 있다.

- **출발점:** 스포티파이는 분위기를 잘 이어주는데 애플뮤직은 아티스트 위주라 아쉽다는 체감 → 청취 이력(협업 필터링)에 오디오 특징을 더해 분위기까지 맞추는 추천
- **추천 문제:** 다음 기간에 좋아요를 누를 곡 Top-K 추천
- **3단계 모델:** 오디오 코사인 유사도 → 오디오 입력 NCF(BPR 학습) → 최근 분위기 흐름을 보는 Transformer
- **주요 지표:** Recall@K, NDCG@K + 콜드 곡 적중률, 추천 곡의 오디오 유사도(분위기가 맞는지)
- **마감:** 중간 보고서 11월 24일 23:59 · 기말 보고서·코드 12월 22일 23:59 (공식 PDF 기준, 학번_이름.zip 안에 Word/한글 파일. 정리 파일의 12/21 12:00과 다르니 LMS에서 확인)
- **주의:** 중간 보고서 뒤에는 데이터셋·추천 대상·평가 방법을 바꿀 수 없다.

사용자가 아티스트·분위기 비중을 고르는 제어형 추천은 이번 과제 범위에서 빼고 후속 과제로 둔다.

## 데이터셋 선정

Yambda-50M을 주 데이터셋으로, Last.fm-1K를 대체안으로 둔다. 선정 기준: (1) 바로 다운로드 가능, (2) 학생 PC·Colab에서 돌아가는 규모, (3) 개선 모델의 근거가 될 부가 정보(콘텐츠·행동 신호), (4) 타임스탬프(시간 기반 분할).

| 데이터셋 | 규모 | 주요 정보 | 장점 | 단점 |
| --- | --- | --- | --- | --- |
| [Yambda-50M](https://huggingface.co/datasets/yandex/yambda) (선정) | 사용자 10,000 · 곡 934,057 · 청취 46.5M · 좋아요 881K · 싫어요 108K | 타임스탬프, `is_organic`, `played_ratio_pct`, 곡 길이, 오디오 임베딩(7.72M곡), 아티스트·앨범 매핑 | 최신(2025), Hugging Face에서 바로 다운로드, Apache 2.0(연구용), 멀티 행동 + 콘텐츠 | 곡·사용자가 익명 ID라 장르·곡명 해석 불가, 곡 수가 많아 필터링 필수 |
| [Last.fm-1K](https://zenodo.org/records/6090214) (대체안) | 사용자 약 1,000 · 청취 로그 약 19M | 사용자, 타임스탬프, 아티스트, 곡명(2009년까지) | 단순, 곡명으로 사례 해석 가능 | 청취만 있어 개선 근거가 적음, 오래된 데이터 |
| [Music4All-Onion](https://zenodo.org/record/6609677) | 곡 109,269 · 사용자 119,140 · 청취 253M | 오디오·가사·비디오 특징 26종, Last.fm 청취 | 콘텐츠 특징이 풍부 | 서브샘플링 부담, 원본 메타데이터는 별도 신청 |

**선정 이유**

1. 멀티 행동(청취/좋아요/싫어요)이 있어 과제가 명시한 데이터 누수 문제를 직접 다룰 수 있다.
2. 오디오 임베딩이 있어, 학습에 없던 곡(콜드 곡)을 오디오로 보완하는 개선 동기가 자연스럽다.
3. `played_ratio_pct`·`is_organic`으로 스킵/완청 등 새로운 특징을 추가할 수 있다.
4. 사용자 1만 명이라 필터링 후 노트북·Colab에서 학습 가능하고 재현 부담이 적다.

**분위기 중심 추천과의 연결:** 오디오 임베딩은 스포티파이가 쓰는 것과 같은 계열(스펙트로그램 CNN)의 사운드 표현이다. 단, "밝다/어둡다" 같은 이름 붙은 분위기 값이 아니라 사운드 유사도이므로, 보고서에서는 '분위기 = 오디오 임베딩 공간에서의 가까움'으로 정의하고 한계로 적는다. `artist_item_mapping`은 분석용(예: 추천이 같은 아티스트에 몰리는지)으로만 쓴다.

**쓰지 않는 다른 경로**

- Spotify Web API (Audio Features, 30초 미리듣기 → CLAP 추출): 2024-11-27부터 신규 앱은 해당 엔드포인트와 미리듣기 URL을 쓸 수 없다 ([Spotify 공지](https://developer.spotify.com/blog/2024-11-27-changes-to-the-web-api)).
- TalkPlayData (RecSys Challenge 2026): 대화형 추천용이라 과제 설정과 어긋난다.
- KKBOX (Kaggle): 재청취 이진 분류이고 오디오 임베딩이 없다.
- Music4All: 해석 가능한 분위기 특징이 있으나 사용 신청이 필요해 일정상 불확실하다.

참고: timestamp는 실제 날짜가 아니라 5초 단위 상대 시간이고, `is_organic`의 0/1 의미는 문서 내 설명이 엇갈리므로 EDA에서 직접 확인한다. ([논문](https://arxiv.org/abs/2505.22238))

## 데이터 다운로드 (Claude Code 작업 지시)

필요한 파일은 상호작용 약 0.42GB + 오디오 임베딩 13.8GB. 임베딩은 Yambda 전체 7.72M곡 기준이므로, 받은 뒤 50M에 등장하는 곡(934,057곡)만 걸러 저장하고 원본은 삭제한다. 작업 중 디스크는 최소 20GB 비워 둔다.

| 파일 (Hugging Face `yandex/yambda`) | 크기 | 받을지 | 용도 |
| --- | --- | --- | --- |
| `flat/50m/listens.parquet` | 369.1 MB | 필수 | 청취 (재생 비율, organic 여부) |
| `flat/50m/likes.parquet` | 7.2 MB | 필수 | 타깃(좋아요) |
| `flat/50m/dislikes.parquet` | 1.0 MB | 필수 | 부정 샘플 (Ablation A3) |
| `flat/50m/unlikes.parquet` | 2.2 MB | 필수 | 취소된 좋아요 제거 |
| `flat/50m/undislikes.parquet` | 0.2 MB | 필수 | 취소된 싫어요 제거 |
| `artist_item_mapping.parquet` | 38.3 MB | 필수 | 분석용 |
| `album_item_mapping.parquet` | 54.5 MB | 선택 | 분석용 |
| `embeddings.parquet` | 13,814 MB | 필수 → 필터 후 삭제 | 오디오 임베딩 |
| `flat/50m/multi_event.parquet` | 384.5 MB | **받지 않음** | 위 파일들의 합본이라 중복 |

크기는 Hugging Face API 기준 ([flat/50m](https://huggingface.co/api/datasets/yandex/yambda/tree/main/flat/50m), [최상위](https://huggingface.co/api/datasets/yandex/yambda/tree/main)).

**작업 순서**

1. 환경: Python 3.10+, `pip install huggingface_hub pyarrow polars`. 다운로드가 401/403이면 `huggingface-cli login` 후 재시도.
2. `scripts/01_download.py`: 상호작용·매핑 파일을 `data/raw/`로 받기.
3. `scripts/02_filter_embeddings.py`: 임베딩을 받아 50M 곡만 남기고 `data/processed/embeddings_50m.parquet`로 저장 → 원본 삭제(사용자 확인 후). 메모리 초과를 막기 위해 row group 단위로 읽고, 컬럼은 `item_id`, `normalized_embed`만 쓴다.
4. `scripts/03_check.py`: 아래 검증 항목을 출력하고 결과를 `data/README_data.md`에 기록.

```python
# scripts/01_download.py
from huggingface_hub import hf_hub_download

REPO = "yandex/yambda"
FILES = [
    "flat/50m/listens.parquet",
    "flat/50m/likes.parquet",
    "flat/50m/dislikes.parquet",
    "flat/50m/unlikes.parquet",
    "flat/50m/undislikes.parquet",
    "artist_item_mapping.parquet",
    "album_item_mapping.parquet",  # 선택
]
for f in FILES:
    path = hf_hub_download(REPO, f, repo_type="dataset", local_dir="data/raw")
    print("saved:", path)
```

```python
# scripts/02_filter_embeddings.py
import os
import polars as pl
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

# 1) 50M 데이터에 등장하는 곡 ID 모음
src = [f"data/raw/flat/50m/{n}.parquet" for n in ["listens", "likes", "dislikes"]]
keep = pl.concat([pl.read_parquet(p, columns=["item_id"]) for p in src]).unique()
keep_ids = keep["item_id"].to_arrow()
print("50M 곡 수:", len(keep_ids))

# 2) 13.8GB 임베딩 다운로드 (시간이 걸림)
raw = hf_hub_download("yandex/yambda", "embeddings.parquet",
                      repo_type="dataset", local_dir="data/raw")

# 3) row group 단위로 읽어 필요한 곡만 저장
os.makedirs("data/processed", exist_ok=True)
pf = pq.ParquetFile(raw)
writer = None
for i in range(pf.num_row_groups):
    t = pf.read_row_group(i, columns=["item_id", "normalized_embed"])
    t = t.filter(pc.is_in(t["item_id"], value_set=keep_ids))
    if writer is None:
        writer = pq.ParquetWriter("data/processed/embeddings_50m.parquet", t.schema)
    writer.write_table(t)
writer.close()

# 4) 결과 확인 후 원본 삭제 (삭제 전 사용자에게 확인)
print(pq.read_metadata("data/processed/embeddings_50m.parquet").num_rows, "rows kept")
```

**검증 항목 (03_check.py)**

- 행 수가 공식 통계와 같은지: 사용자 10,000 · 곡 934,057 · 청취 46,467,212 · 좋아요 881,456 · 싫어요 107,776
- 컬럼과 타입: listens = `uid, item_id, timestamp, is_organic, played_ratio_pct, track_length_seconds`
- 임베딩 커버리지: 50M 곡 중 임베딩이 있는 비율, 좋아요 기준 커버리지, 임베딩 차원
- `is_organic` 0/1 비율 (문서의 0/1 의미가 엇갈리므로 값 분포만 기록)
- `timestamp` 최소·최대값 (5초 단위 상대 시간 → 주 단위로 환산해 전체 기간 확인)

**폴더 구조**

```
project/
  data/raw/          # 원본 (git 제외)
  data/processed/    # embeddings_50m.parquet, 이후 분할 파일
  scripts/           # 01_download, 02_filter_embeddings, 03_check
  requirements.txt
```

## 문제 정의 및 추천 시나리오

과거 청취·좋아요 기록을 보고, 다음 기간에 사용자가 좋아요를 누를 곡 K개를 추천하는 Top-K 랭킹.

- **시나리오:** 스트리밍 앱의 "나를 위한 추천" 화면. 지금까지의 기록을 바탕으로 10~20곡을 보여준다.
- **타깃(정답):** 테스트 기간의 `like` 이벤트. 반복 재생이 많은 음악 청취보다 "진짜 좋아하는 곡"에 가깝다.
- **입력(특징):** 학습 기간의 청취(재생 비율, organic 여부 포함), 좋아요, 싫어요, 곡의 오디오 임베딩.
- **왜 이 문제인가:** 청취를 타깃으로 하면 "이미 들은 곡 다시 맞히기"가 되기 쉽다. 좋아요를 타깃으로 하면 선호 예측에 집중할 수 있다.

**분위기 중심이라는 말의 의미**

- 협업 필터링만 쓰면 "비슷한 사람이 들은 곡"을 추천하므로 인기 곡·같은 아티스트 곡으로 쏠리기 쉽다.
- 좋아요한 곡들의 오디오 임베딩을 함께 쓰면, 아티스트나 인지도가 달라도 사운드가 비슷한 곡을 끌어올 수 있다.
- 청취 기록이 없는 신곡(콜드 곡)은 오디오로만 추천할 수 있다 (van den Oord et al., NeurIPS 2013).
- 가설: 오디오를 더하면 (1) 콜드 곡 적중률이 오르고, (2) 추천 목록이 사용자 취향과 사운드 면에서 더 가까워지며, (3) 전체 NDCG는 유지되거나 오른다.

**결정해야 할 것 (중간 보고서 전)**

- [ ] 타깃을 "좋아요"로 할지, "새로운 곡을 80% 이상 재생(완청)"으로 할지. 테스트 기간 사용자당 좋아요 수가 너무 적으면(예: 중앙값 3건 미만) 완청으로 바꾼다.
- [ ] 학습 기간에 이미 좋아요한 곡을 후보에서 뺄지 (기본안: 빼기)

## 데이터 분석 계획

**EDA 항목**

1. 규모와 희소성: 사용자·곡·이벤트 수, 사용자-곡 행렬 밀도(listen / like 각각)
2. 긴 꼬리: 곡별 청취·좋아요 수 분포(로그 스케일), 상위 1% 곡이 차지하는 비율
3. 사용자 활동량 분포: 사용자당 청취·좋아요 수
4. `played_ratio_pct` 분포: 스킵(<30%) / 부분 / 완청(≥80%) 비율, 완청과 좋아요의 상관
5. `is_organic` 비율, organic/추천 유입별 좋아요 전환율 차이
6. 반복 소비: 사용자당 고유 곡 수 대비 전체 청취 수
7. 콜드 곡: 테스트 기간 좋아요 곡 중 학습 기간에 한 번도 나오지 않은 곡의 비율
8. 오디오 임베딩 커버리지
9. (3단계 동기) 한 사용자의 청취 곡들이 세션·시간대별로 오디오 공간의 다른 군집에 분포하는지

**전처리**

- 곡 필터링: 학습 기간 상호작용 5회 미만 곡 제거(수치는 EDA 후 확정). 단, 콜드 곡 실험용으로 임베딩이 있는 곡은 후보에 남길지 결정
- 사용자 필터링: 학습 기간 좋아요 5개 미만 사용자 제외
- 청취 46.5M 행은 polars 사용 권장, 부담되면 마지막 N주 구간만 사용

**분할: 전역 시간 기준(Global temporal split)**

- 타임스탬프 기준 Train / Validation(마지막 직전 1주) / Test(마지막 1주). 랜덤 분할은 미래 정보가 섞여 성능을 부풀리므로 쓰지 않는다.
- 3개 모델 모두 같은 분할 파일과 같은 평가 함수를 쓴다(시드 고정).

**데이터 누수 방지**

- 테스트 기간의 청취는 입력으로 쓰지 않는다. 좋아요 직전에는 보통 그 곡을 듣기 때문에 정답이 노출된다.
- 모든 특징은 학습 기간 데이터로만 계산한다.
- `unlike`로 취소된 좋아요는 정답에서 제외한다.
- 검증: "테스트 기간 청취를 넣은 경우" 성능을 한 번 측정해 누수가 성능을 얼마나 부풀리는지 보고서에 제시한다.

## 3단계 모델 계획 및 Ablation

세 단계 모두 오디오 임베딩을 중심에 두고, 단계마다 "오디오 임베딩 간의 관계를 어떻게 다루는가"를 바꾼다. 2단계는 공식 과제 안내의 수업 모델 목록(CF, MF, BPR, NCF, FM, 그룹 추천, 순차 추천)에서 NCF와 BPR을 고른다.

| 단계 | 모델 | 내용 | 예상 한계 (다음 단계의 동기) |
| --- | --- | --- | --- |
| 1. 베이스라인 | 오디오 코사인 유사도 | 사용자 프로필 = 좋아요(또는 완청)한 곡들의 오디오 임베딩 평균. 모든 후보 곡과 코사인 유사도로 정렬. 학습 없음 | 사전학습 CNN의 "소리 유사도"를 그대로 써서 어떤 오디오 차원이 취향과 관련 있는지 모름. 다른 사용자 정보 없음 |
| 2. 기존 모델 | 오디오 입력 NCF (NeuMF) + BPR 학습 | 곡 표현 = ID 임베딩 + MLP(오디오 임베딩). GMF(내적) + MLP 경로로 점수 계산. BPR 손실. 오디오 공간을 사용자 선호에 맞게 재배치. 참고 수치로 오디오 없는 BPR-MF도 측정 | 사용자 취향을 벡터 하나로 표현 → 상황별 분위기가 평균으로 뭉개짐. 무작위 부정 샘플은 "몰라서 안 들은 곡"을 싫은 곡으로 취급 |
| 3. 개선 모델 | 분위기 흐름을 보는 순차 추천 (Transformer, SASRec 구조 + 오디오 입력) | 최근 N곡의 오디오 임베딩 시퀀스로 "지금의 분위기"를 표현하고 다음 좋아요 곡 예측. 재생 비율(스킵/완청) 입력 추가, 실제 싫어요·스킵 곡을 부정 샘플로 사용 | 기말에 분석 |

1단계는 오디오 관계를 그대로 쓰고, 2단계는 사용자 선호로 다듬으며, 3단계는 최근 흐름에 맞춘다.

**Ablation (최소 2개 필수, 3개 계획)**

| 실험 | 바꾸는 것 | 확인하려는 것 |
| --- | --- | --- |
| A1 | 입력에서 오디오 임베딩 제거 (곡 ID만) | 오디오가 전체 NDCG와 콜드 곡 적중률에 주는 기여 |
| A2 | 시퀀스 길이 N = 5, 20, 50 | "최근 분위기"를 보는 것이 효과가 있는지 |
| A3 | 부정 샘플: 무작위 vs 실제 싫어요·스킵 곡 | BPR의 "안 들은 곡 = 싫은 곡" 가정을 실제 부정 신호로 바꾸면 나아지는가 |

구현은 PyTorch로 직접 한다(코드-보고서 일치·주석 작성에 유리).

## 평가 지표 계획

주 지표는 Recall@K, NDCG@K(K = 10, 50), 전체 곡 대상 순위(샘플링 평가 아님). 평점 예측이 아니므로 RMSE는 쓰지 않는다.

| 지표 | 역할 | 왜 필요한가 |
| --- | --- | --- |
| Recall@K | 주 지표 | 테스트 기간 좋아요 곡 중 몇 %를 Top-K에 담았는가 |
| NDCG@K | 주 지표 | 정답을 얼마나 위쪽에 배치했는가 |
| 콜드 곡 Recall@K | 분위기 효과 검증 | 학습에 없던 곡을 맞힌 비율 |
| 오디오 유사도@K | 분위기 효과 검증 | 추천 곡과 사용자가 좋아요한 곡들의 오디오 임베딩 코사인 유사도 평균 |
| Coverage@K | 보조 | 전체 곡 중 추천에 한 번이라도 나온 비율 |
| 사용자 그룹별 NDCG | 분석용 | 활동량 적은/많은 사용자에서 모델별 차이 |

평가는 테스트 기간에 좋아요가 1개 이상인 사용자만 대상으로, 학습 기간에 이미 좋아요한 곡은 후보에서 제외한다.

## 11월 24일까지 일정 및 중간 보고서 목차

**11/21 (토)**
- [ ] Yambda-50M 다운로드 및 임베딩 필터링
- [ ] 기본 통계·희소성·long-tail 그래프 (EDA 1~3)

**11/22 (일)**
- [ ] 재생 비율, organic, 반복 소비, 임베딩 커버리지 분석 (EDA 4~6, 8)
- [ ] 시간 분할 지점 확정, 테스트 기간 사용자당 좋아요 수·콜드 곡 비율 측정 (EDA 7) → 타깃 최종 결정

**11/23 (월)**
- [ ] (선택) 1단계 오디오 코사인 베이스라인 예비 수치 측정
- [ ] 보고서 초안 작성

**11/24 (화)**
- [ ] 최종 점검 후 LMS 업로드 (23:59까지, 보고서 .docx/.hwp를 학번_이름.zip으로)
- [ ] LLM 대화 로그 저장 (Gemini·Claude 대화 모두 내보내기)

**중간 보고서 목차 (안)**
1. 문제 정의 및 추천 시나리오
2. 데이터셋 (출처·수집 방법·라이선스 / 규모와 주요 변수 / 탐색적 분석 결과 / 전처리·분할·누수 방지)
3. 모델 계획 (베이스라인 · 기존 모델 · 개선 방향과 근거)
4. 평가 지표 및 평가 프로토콜
5. 향후 일정 (~12/22)
