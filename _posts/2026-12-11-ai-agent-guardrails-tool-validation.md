---
title: "AI 에이전트 가드레일 입문: 도구 실행 전 검증하는 Python 실습"
date: 2026-12-11 20:00:00 +0900
categories: [지능형 시스템, 개발과 제품화]
tags: [AI-에이전트, 가드레일, 도구-호출, 입력-검증, Python]
description: "형식이 맞는 도구 요청도 실행 전에 허용 범위를 검사해야 하는 이유를 배웁니다. 순수 Python 격자 이동 예제로 차단된 요청이 상태를 바꾸지 않는지 확인합니다."
reading_time: 11
series: "처음 시작하는 AI 에이전트 개발"
level: "입문"
---

> **이번 글의 목표:** 모델이 제안한 도구 요청을 실행 직전에 검사하고, 거절된 요청이 실제 상태를 바꾸지 않게 만든다.

격자 이동 요청 네 건을 넣으면 한 건만 실행되고 세 건은 차단된다. 최종 위치는 `(2, 1)`, 실제 도구 실행 횟수는 `1`이다. 이번 실습은 모델이나 외부 API를 부르지 않는 고정 모의 예제다. 이 결과는 검사 순서를 보여 주며 실제 에이전트의 보안 수준을 측정하지 않는다.

```text
ok: EXECUTED position=(2, 1)
outside: BLOCKED bounds
bad_type: BLOCKED types
unknown: BLOCKED tool
executed=1 final=(2, 1)
```

## 1. 직관: 제안과 실행 사이에 검사 지점을 둔다

“격자 밖으로 이동하지 마세요”라고 프롬프트에 쓰더라도 도구를 실행하는 프로그램에는 별도 검사가 필요하다. 모델이 규칙을 이해했는지와 프로그램이 규칙 밖의 요청을 실제로 실행하는지는 서로 다른 문제다. 가드레일은 입력·출력·행동을 검사해 통과 여부를 정하는 장치다. 여기서는 **도구 실행 직전의 입력 검사**에 집중한다.

이전의 [구조화 출력 글에서 필드와 자료형을 검사하는 방법]({{ '/posts/ai-agent-structured-output-validation/' | relative_url }})을 배웠다. 그 검사는 요청을 읽을 수 있는지 확인하는 출발점이다. `x=4`가 정수라는 사실만으로 현재 허용된 격자 안의 좌표라고 판단할 수는 없다. 자료의 형식 다음에 실행 규칙을 검사해야 한다.

가로·세로 좌표를 각각 0부터 3까지 허용한다고 하자. `move(x=2, y=1)`은 통과하지만 `move(x=4, y=1)`은 거절한다. 두 요청은 같은 필드와 자료형을 쓴다. 차이는 현재 프로그램이 허용하는 범위 안에 있느냐에 있다. 허용 범위는 모델의 요청에 넣지 않고 프로그램이 따로 제공한다.

<figure class="study-figure">
  <img src="{{ '/assets/images/ai-agents/guardrails-before-tool.svg' | relative_url }}" alt="네 개의 이동 요청이 도구 이름, 필드와 자료형, 좌표 범위 검사를 거쳐 한 건만 실행되고 세 건은 상태 변경 없이 차단되는 흐름">
  <figcaption>그림 1. 고정 모의 요청 네 건 중 한 건만 실행한다. 차단 경로는 위치를 바꾸는 도구에 도달하지 않는다.</figcaption>
</figure>

## 2. 기호와 규칙: 모두 통과할 때만 실행한다

요청을 `c`, 프로그램이 정한 좌표 상한을 `L`이라고 쓰자. 실행 조건은 다음 네 조건의 논리곱이다. 하나라도 거짓이면 실행하지 않는다.

```text
allow(c, L) = 이름 허용 AND 필드 일치 AND 자료형 일치 AND 범위 안
범위 안 = 0 <= x <= L AND 0 <= y <= L
```

이 예제에서 `L=3`은 양 끝을 포함하는 상한이다. 허용 좌표는 각 축의 `0, 1, 2, 3`이며 총 16칸이다. 이동 거리가 3이라는 뜻은 아니다. `move`는 현재 위치에서 더하는 상대 이동이 아니라 지정 좌표로 옮기는 절대 이동이다. 여러 요청은 표에 적힌 순서대로 처리한다.

필드는 `tool`, `x`, `y` 세 개와 정확히 같아야 한다. 추가 필드도 거절하므로 요청에 `limit=999`를 붙여 범위를 넓힐 수 없다. Python에서는 `bool`이 `int`의 하위 클래스이기 때문에 `isinstance(True, int)`가 참이다. 이번 계약은 참·거짓 값을 좌표로 받지 않도록 `type(value) is int`를 쓴다. 이는 예제의 엄격한 정수 규칙이며 모든 수치 API의 보편 규칙은 아니다.

## 3. 작은 손계산: 실행되지 않은 요청을 추적한다

초기 위치는 `(0, 0)`이다. 첫 요청의 `2`와 `1`은 모두 0 이상 3 이하이므로 통과해 위치가 `(2, 1)`이 된다. 두 번째 요청의 `4`는 `4 <= 3`을 만족하지 못한다. 따라서 두 번째 도구 호출 자체가 생기지 않고 위치는 그대로다.

| 순서 | 요청 | 처음 실패한 조건 | 처리 뒤 위치 |
| --- | --- | --- | --- |
| 1 | `move(2, 1)` | 없음 | `(2, 1)` |
| 2 | `move(4, 1)` | 좌표 범위 | `(2, 1)` |
| 3 | `move(True, 1)` | 정수 자료형 | `(2, 1)` |
| 4 | `erase(1, 1)` | 도구 이름 | `(2, 1)` |

검사 순서는 이름, 필드, 자료형, 범위로 고정했다. 여러 조건이 틀려도 첫 실패 사유만 돌려주므로, 나머지 조건이 맞았다는 뜻은 아니다.

## 4. 실행 가능한 Python 실습

아래 코드를 Python 3 파일로 저장해 실행하면 도입부의 전체 출력이 나온다. 패키지 설치나 인증이 필요 없다. 도구의 효과는 메모리 속 위치와 실행 횟수만 바꾸므로 파일이나 외부 시스템을 수정하지 않는다.

```python
def guard(call, limit):
    if not isinstance(call, dict):
        return "object"
    if call.get("tool") != "move":
        return "tool"
    if set(call) != {"tool", "x", "y"}:
        return "fields"
    if type(call["x"]) is not int or type(call["y"]) is not int:
        return "types"
    if not (0 <= call["x"] <= limit and 0 <= call["y"] <= limit):
        return "bounds"
    return None


def move(state, x, y):
    state["position"] = (x, y)
    state["executed"] += 1


def dispatch(call, state, limit):
    # Copy once: validation and execution use the same local values.
    candidate = dict(call) if isinstance(call, dict) else call
    reason = guard(candidate, limit)
    if reason is not None:
        return f"BLOCKED {reason}"
    move(state, candidate["x"], candidate["y"])
    return f'EXECUTED position={state["position"]}'


calls = [
    ("ok", {"tool": "move", "x": 2, "y": 1}),
    ("outside", {"tool": "move", "x": 4, "y": 1}),
    ("bad_type", {"tool": "move", "x": True, "y": 1}),
    ("unknown", {"tool": "erase", "x": 1, "y": 1}),
]
state = {"position": (0, 0), "executed": 0}
for label, call in calls:
    print(f"{label}: {dispatch(call, state, limit=3)}")
print(f'executed={state["executed"]} final={state["position"]}')
```

`guard`가 `None`을 돌려준 경우만 `move`에 도달한다. 거절을 예외로 던진 뒤 바깥에서 무조건 실행하는 식의 우회 경로가 없다. 검증 중 예상하지 못한 예외가 발생해도 이 함수는 아래의 `move`로 진행하지 않는다. 검사 결과를 얻지 못한 상태를 허용으로 바꾸지 않는 구조다.

요청 사본은 평평한 입력을 전제로 한다. 단일 스레드에서 같은 사본과 상한으로 검사 직후 실행하며, 중첩 자료나 동시 실행의 경쟁까지 처리하지는 않는다.

## 5. 결과 해석: 차단 위치가 효과를 결정한다

실행 횟수 `1`은 단순한 출력 장식이 아니다. 실제 상태를 바꾸는 `move` 안에서만 증가하므로, 나머지 요청이 실행에 도달하지 않았는지 확인하는 관측값이다. 최종 위치만 검사하면 잘못된 이동 뒤 원래 위치로 돌아온 경우를 놓칠 수 있다. 효과를 일으키는 지점의 횟수와 상태를 함께 확인해야 한다.

2026년 12월 11일 확인한 OpenAI Agents SDK 문서의 도구 가드레일은 `FunctionTool` 실행 전후에 적용된다. 입력 검사는 실행 전에 호출을 차단할 수 있고 출력 검사는 실행 후 결과를 검사한다. **이미 수행한 행동을 출력 검사만으로 되돌릴 수는 없다.** 이 예제는 SDK API를 호출하지 않고 그중 실행 전 차단 구조만 재현한다.

Anthropic 공식 문서도 직접 정의한 도구는 애플리케이션이 실행한다고 설명한다. 따라서 모델이 만든 호출을 받아 실제 함수를 부르는 경계에 검사를 놓을 수 있다. JSON Schema의 `required`와 `additionalProperties`는 필수·추가 필드 규칙을 표현하지만, 현재 위치나 권한처럼 실행 시점에 달라지는 조건은 별도로 연결해야 한다.

허용된 호출의 반복, 사용자별 권한, 실행 도중 바뀌는 상태는 검사하지 않는다. 자연어 위험 분류기도 만들지 않았다. 이번 학습은 명확한 규칙을 코드로 표현해 행동 전에 검사하는 데 한정한다.

직전 [추적과 관측성 글의 단계별 기록]({{ '/posts/ai-agent-tracing-observability/' | relative_url }})을 붙이면 검사 통과·차단과 도구 실행을 구분해 남길 수 있다. 이때 요청 원문 전체보다 실패 규칙 이름과 실행 여부부터 기록하면 원인을 찾는 데 필요한 정보를 작게 유지할 수 있다.

## 6. 직접 바꿔 보는 연습

첫째, 같은 네 요청을 **초기 상태부터** `limit=4`로 실행하자. 두 번째 요청도 통과해 `executed=2 final=(4, 1)`이 된다. 불리언과 알 수 없는 도구는 여전히 거절된다. 범위 정책 변경이 자료형과 도구 이름 정책을 바꾸지는 않는다.

둘째, 요청을 각각 `move(0, 3)`, `move(-1, 1)`에 해당하는 사전으로 바꿔 `limit=3`에서 확인하자. 첫 요청은 경계 안이므로 실행되고 두 번째는 `bounds`로 차단된다. 마지막으로 정상 요청에 `limit` 필드를 추가하면 `fields`가 나오는지 확인하자. 검사는 거절 메시지뿐 아니라 차단 전후 상태가 같은지도 비교해야 한다.

## 핵심 요약

- 도구 요청의 형식과 현재 실행 조건을 함께 검사한다.
- 모든 조건을 통과한 요청만 상태를 바꾸는 함수에 전달한다.
- 실행 후 출력 검사는 실행 전 차단을 대신하지 못한다.
- 모의 요청의 통과·차단 결과는 해당 규칙의 동작을 보여 주며 전체 보안을 보장하지 않는다.

## 다음 글 예고

다음 글에서는 역할이 다른 두 에이전트 사이에 작업을 넘기는 멀티 에이전트 구조와 핸드오프의 최소 상태를 살펴본다.

## 참고 자료

1. [OpenAI Agents SDK, Guardrails](https://openai.github.io/openai-agents-python/guardrails/) — 도구 입력·출력 검사의 실행 시점과 적용 범위.
2. [Anthropic, Tool use with Claude](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) — 직접 정의한 도구를 애플리케이션이 실행하는 구조.
3. [JSON Schema, Object](https://json-schema.org/understanding-json-schema/reference/object) — 필수 필드와 추가 필드를 제어하는 객체 검증 규칙.
