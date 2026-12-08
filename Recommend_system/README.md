# 청취 흐름으로 플레이리스트의 다음 곡 맞히기 (Yambda-50M)

추천시스템 기말 프로젝트 · 202103005 이재웅

> 현재 상태 (2026-12-08): 데이터 준비·검증, 공통 평가 모듈, Baseline 1 완료. Baseline 2, Basic, Improved는 구현 예정이다.

## 1. 무엇을 하는가

사용자가 직접 고른 곡을 끝까지 들었을 때(**시드**), 같은 세션에서 바로 이어서 **직접 골라 끝까지 들을 곡**을
847,921곡 중에서 순위로 추천한다. 세션(30분 이상 쉬지 않고 이어 들은 묶음)을 사용자의 플레이리스트로 보고,
그 플레이리스트의 이어지는 부분을 맞히는 문제다.

| 구분 | 내용 |
|---|---|
| 입력 | 시드 곡 (개선 모델은 시드 이전 청취 흐름까지) |
| 출력 | 후보 847,921곡의 순위, 상위 K곡 (K = 10, 50) |
| 정답 | 같은 세션에서 시드 다음 10곡 안에 나온 곡 중, 직접 고르고(is_organic = 1) 80% 이상 재생한 곡 |
| 평가 | Recall@K, NDCG@K 등 (중간보고서 4.3). 학습 34~41주 / 검증 42주 / 테스트 43주 |

데이터셋·추천 대상·정답 정의·평가 방법은 중간보고서와 같다. 중간보고서 이후 바뀐 것은 모델 방향이며,
이유와 근거는 [docs/DECISIONS.md](docs/DECISIONS.md)에 있다.

## 2. 실행 환경

| 항목 | 테스트한 환경 | 필요 조건 |
|---|---|---|
| OS | Linux (커널 6.8) | Linux |
| Python | 3.13.13 | 3.12 이상 (numpy 2.5.5) |
| RAM | 125GB | 32GB 이상 (데이터 단계 최대 25.8GB) |
| GPU | RTX PRO 6000 (96GB), 드라이버 580 | 선택. 없으면 CPU로 평가 가능 |
| 디스크 | — | 약 23GB (원본 14GB, 가공 데이터 2.4GB, 가상환경 6GB) |

```bash
python3.13 -m venv .venv && source .venv/bin/activate
# PyTorch: GPU 드라이버에 맞는 빌드를 먼저 설치 (requirements.txt 주석 참고)
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # 드라이버 580 이상
# pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126 # 드라이버 525 이상
# pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu   # GPU 없음
pip install -r requirements.txt
```

## 3. 실행 순서

프로젝트 루트에서 차례로 실행한다. 시간·메모리는 테스트 환경(48코어)에서 빈 폴더부터 실행해 잰 값이다.

| 순서 | 실행 | 왜 필요한가 | 입력 → 출력 | 시간 / 최대 메모리 |
|---|---|---|---|---|
| 1 | `python scripts/01_download.py` | 같은 원본에서 시작하도록 데이터 버전(커밋)을 고정해 받는다 | Hugging Face → `data/raw/` | 2분 / 0.4GB |
| 2 | `python scripts/02_filter_embeddings.py` | 772만 곡 오디오 벡터 중 이 데이터에 나오는 곡만 남긴다 | 13.8GB 원본 → `embeddings_50m.parquet` | 13초 + 다운로드 / 1.8GB |
| 3 | `python scripts/03_check.py` | 받은 데이터가 공식 통계와 같은지 확인한다 | → `data/README_data.md` | 2초 / 3.0GB |
| 4 | `python scripts/04_build_pairs.py` | 데이터에 없는 '정답'을 청취 기록에서 정의대로 만든다 | 청취 기록 → `pairs.parquet` | 14초 / 13.4GB |
| 5 | `python scripts/05_eval_queries.py` | 모든 모델이 같은 문제지로 채점받도록 질의를 고정한다 | `pairs.parquet` → `eval_queries_{val,test}.parquet` | 1초 / 3.0GB |
| 검증 | `python scripts/verify_data.py` | 같은 정의를 다른 방식으로 다시 계산해 위 결과가 맞는지 확인한다 | → `reports/data_verification.json` | 67초 / 25.8GB |
| 10 | `python scripts/10_baseline1_audio.py` | '오디오가 비슷한 곡 찾기'(쉬운 길)가 몇 점인지 보여 주는 기준선 | 임베딩·검증 질의 → `results/baseline1_audio/` | GPU 18초 · CPU 75초 / 6.8GB |
| — | Baseline 2, Basic, Improved | (구현 예정) | | |

**재현 확인:** `verify_data.py` 결과의 `K_output_sha256`이 모두 `true`이면, 만든 데이터가 이 프로젝트의 데이터와 바이트 단위로 같다.
질의 하나를 눈으로 확인하려면 `python scripts/show_query.py --i 0`을 실행한다.
모델 스크립트는 `--split val`(기본, 설정을 정할 때)과 `--split test`(최종 비교), `--device cpu`(GPU 없을 때)를 받는다. Baseline 1은 GPU와 CPU 결과가 질의 33,885개 모두에서 같았다.

## 4. 폴더 구조

```
scripts/          실험 코드. 번호 있음 = 실행 순서, 번호 없음 = 분석·검증·확인 도구
  common.py       중간보고서의 정의(세션, 정답, 기간, 시드)를 한 곳에 모은 모듈
tools/            보고서 편집·LLM 로그 변환 도구 (실험과 무관)
data/raw/         원본 (01·02가 받음)
data/processed/   가공 데이터 (02·04·05가 만듦). midterm/ = 중간보고서 당시 파일 (재현용)
reports/          분석·검증 결과 JSON, 그림
results/          모델별 평가 결과 (metrics = 지표 요약, per_query = 질의별 지표, topk = 질의별 추천 50곡)
docs/             결정 기록(DECISIONS.md), 이해 노트(이해노트.md), Baseline 1 코드 흐름 슬라이드(baseline1_코드흐름.pptx)
logs/             작업 로그(WORKLOG.md), LLM 대화 원본(llm_raw/)
report/           중간·기말 보고서
```

## 5. 보고서 ↔ 코드 대응

| 보고서 내용 | 코드 | 결과 파일 |
|---|---|---|
| 중간보고서 2.3~2.5 기초 통계·그림, 전처리 근거 | `scripts/eda_midterm.py`, `scripts/eda_midterm_preproc.py` | `reports/eda_results.json`, `reports/preproc_check.json`, `reports/figures/` |
| 중간보고서 4.1 평가 질의 (중간보고서 당시 수치) | `scripts/eda_midterm_queries.py` | `data/processed/midterm/` |
| 정답 정의 (1.3, 2.5) | `scripts/common.py`, `scripts/04_build_pairs.py` | `data/processed/pairs.parquet` |
| 평가 질의 (4.1) | `scripts/05_eval_queries.py` | `data/processed/eval_queries_{val,test}.parquet` |
| 플레이리스트의 다음 곡은 '비슷한 곡'이 아니다 | `scripts/eda_playlist_vs_similar.py` | `reports/playlist_vs_similar.json` |
| 정답 도달 가능성, 모델별 입력, 흐름 길이 | `scripts/eda_query_readiness.py` | `reports/query_readiness.json` |
| 데이터 검증 | `scripts/verify_data.py` | `reports/data_verification.json` |
| 평가 지표와 채점 방식 (4.3) | `scripts/evaluation.py` | `results/<모델>/metrics_{split}.json` |
| Baseline 1: 시드 오디오 코사인 유사도 (3.1) | `scripts/10_baseline1_audio.py` | `results/baseline1_audio/` |
| Baseline 2·Basic·Improved, 추가 실험 | (구현 예정) | |

## 6. 생성형 AI 활용과 검증 기록

코드 작성에는 Claude Code를 사용했다. 무엇을 왜 했는지와 그 결과를 어떻게 확인했는지는 다음에 남겨 두었다.

| 파일 | 내용 |
|---|---|
| [docs/DECISIONS.md](docs/DECISIONS.md) | 결정마다: 본인 판단(대화 원문), AI가 한 일, 데이터 근거, 검증 방법 |
| [logs/WORKLOG.md](logs/WORKLOG.md) | 작업 순서대로 남긴 실행·수정 기록 |
| `logs/llm_raw/` | LLM 대화 원본(.jsonl)과 읽기용 변환본(.log, `tools/export_llm_log.py`로 변환). 계정 정보가 들어 있어 공개 저장소에는 올리지 않고 제출본에만 넣는다 |

모든 스크립트의 머리말에 [왜 필요한가], [입력 → 출력], [원리], [확인 방법]을 적었다.
