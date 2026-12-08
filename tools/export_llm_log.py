"""
export_llm_log.py — Claude Code 세션 원본(jsonl)을 사람이 읽을 수 있는 .log 텍스트로 변환

[원리]
- jsonl은 한 줄에 이벤트 하나(JSON)가 들어 있는 형식이다. type이 user/assistant인 줄만 골라
  시간 순서대로 '사용자 질문 → AI 답변 → AI가 실행한 도구(명령)와 그 결과'를 텍스트로 적는다.
- 도구 실행 결과는 길어서 앞부분만 남긴다(원본 전체는 jsonl에 그대로 있음).

실행: python tools/export_llm_log.py <입력.jsonl> <출력.log>
"""
import json
import sys

src, dst = sys.argv[1], sys.argv[2]
LIMIT = 1500  # 도구 결과는 앞 1,500자만


def clip(s, n=LIMIT):
    s = str(s)
    return s if len(s) <= n else s[:n] + f"\n... (생략, 전체 {len(s):,}자)"


out = []
with open(src, encoding="utf-8") as f:
    for line in f:
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") not in ("user", "assistant"):
            continue
        ts = e.get("timestamp", "")[:19].replace("T", " ")
        content = e.get("message", {}).get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else (content or [])
        for b in blocks:
            t = b.get("type")
            if t == "text" and b.get("text", "").strip():
                who = "사용자" if e["type"] == "user" else "Claude"
                out.append(f"\n===== [{ts}] {who} =====\n{b['text'].strip()}")
            elif t == "tool_use":
                out.append(f"\n----- [{ts}] Claude 도구 실행: {b.get('name')} -----\n"
                           + clip(json.dumps(b.get("input", {}), ensure_ascii=False, indent=1), 3000))
            elif t == "tool_result":
                c = b.get("content")
                if isinstance(c, list):
                    c = "\n".join(x.get("text", "[이미지]") for x in c if isinstance(x, dict))
                out.append(f"----- 도구 결과 -----\n{clip(c)}")

with open(dst, "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
print(f"{len(out):,}개 항목 → {dst}")
