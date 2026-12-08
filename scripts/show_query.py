"""
show_query.py — 평가 질의 하나를 사람이 읽을 수 있게 보여 준다 (흐름 → 시드 → 다음 10곡과 정답 판정 이유).

[왜 필요한가]
'정답이 제대로 만들어졌는가'를 숫자 요약이 아니라 눈으로 확인하기 위한 도구다.
질의 하나를 골라 원본 청취 기록을 그대로 펼쳐 보이고, 다음 10곡 각각이 왜 정답인지/아닌지를 규칙대로 적는다.
마지막 줄에서 이 판정 결과가 저장된 정답(eval_queries_*.parquet의 answers)과 같은지 확인한다.

[입력 → 출력]
data/processed/eval_queries_{val,test}.parquet + 원본 listens.parquet → 화면 출력 (파일은 만들지 않음)

[정답 규칙] (common.py, 중간보고서 1.3·2.5)
같은 세션에서 시드 다음 10곡 안 + 직접 고름(is_organic = 1) + 80% 이상 재생 + 시드와 다른 곡 + 오디오 임베딩 있음 + 시드와 같은 주

실행 예:
  python scripts/show_query.py                 # 검증 질의 중 무작위 1개
  python scripts/show_query.py --i 123         # 검증 질의 파일의 124번째 질의
  python scripts/show_query.py --period test --i 0 --flow 10
"""
import argparse

import numpy as np
import polars as pl

from common import FULL_PLAY, NEXT_K, WEEK, embedding_ids, load_listens, queries_path

ap = argparse.ArgumentParser()
ap.add_argument("--period", default="val", choices=["val", "test"])
ap.add_argument("--i", type=int, default=None, help="질의 파일에서 몇 번째 질의인지 (0부터). 생략하면 무작위")
ap.add_argument("--flow", type=int, default=5, help="시드 앞 흐름을 몇 곡까지 보여 줄지")
args = ap.parse_args()

Q = pl.read_parquet(queries_path(args.period))
i = args.i if args.i is not None else int(np.random.default_rng().integers(Q.height))
q = Q.row(i, named=True)
L = load_listens()
emb = set(embedding_ids().to_list())
row = q["row"]
win = L.slice(max(0, row - args.flow), args.flow + NEXT_K + 1).filter(pl.col("uid") == q["uid"])
seed_ts = q["ts"]


def fmt_time(dt):
    return f"{'+' if dt >= 0 else '-'}{abs(dt) // 60}분 {abs(dt) % 60:02d}초"


print(f"\n[{args.period} 질의 {i}]  사용자 {q['uid']}  세션 {q['sid']}  시드 곡 {q['seed']}  (원본 행 번호 {row})")
print(f"{'위치':>5}  {'곡':>8}  {'고른 방식':^8}  {'재생':>5}  {'시드 기준 시각':>12}  판정")
found = set()
for x in win.iter_rows(named=True):
    k = x["row"] - row
    if k < 0 and x["sid"] != q["sid"]:
        label = "이전 세션 (흐름 입력 가능)"
    elif k < 0:
        label = "흐름 (모델 입력)"
    elif k == 0:
        label = "◀ 시드 (모델 입력의 마지막 곡)"
    elif k > NEXT_K:
        continue
    elif x["sid"] != q["sid"]:
        label = "세션이 끝남 → 정답 범위 밖"
    elif x["is_organic"] == 0:
        label = "✗ 추천이 틀어 준 곡"
    elif x["r"] < FULL_PLAY:
        label = f"✗ {FULL_PLAY}% 미만 재생"
    elif x["item_id"] == q["seed"]:
        label = "✗ 시드와 같은 곡 (반복 재생)"
    elif x["item_id"] not in emb:
        label = "✗ 오디오 임베딩 없음"
    elif x["timestamp"] // WEEK != seed_ts // WEEK:
        label = "✗ 다음 주 (기간 경계)"
    else:
        label = "✓ 정답"
        found.add(x["item_id"])
    print(f"{k:>+5}  {x['item_id']:>8}  {'직접' if x['is_organic'] else '추천':^8}  {x['r']:>4}%  "
          f"{fmt_time(x['timestamp'] - seed_ts):>12}  {label}")

print(f"\n규칙대로 판정한 정답: {sorted(found)}")
print(f"파일에 저장된 정답:   {sorted(q['answers'])}")
print("→ 일치" if found == set(q["answers"]) else "→ 불일치 (확인 필요)")
