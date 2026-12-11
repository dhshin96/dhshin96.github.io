---
title: "AI 에이전트 추적과 관측성 입문: span으로 오류와 지연 찾기"
date: 2026-12-04 20:00:00 +0900
categories: [지능형 시스템, 개발과 제품화]
tags: [AI-에이전트, 추적, 관측성, trace, span, Python]
description: "AI 에이전트의 한 실행을 trace와 span으로 기록하는 최소 구조를 배웁니다. 오류가 난 도구 호출과 가장 느린 단계를 찾는 순수 Python 실습을 실행합니다."
reading_time: 11
series: "처음 시작하는 AI 에이전트 개발"
level: "입문"
math: true
---

> **이번 글의 목표:** 한 번의 에이전트 실행을 공통 `trace_id`와 부모·자식 `span`으로 연결하고, 각 단계의 지연 시간과 오류 상태에서 문제 지점을 찾는다.

먼저 실행 결과를 보자. 전체 실행은 `320ms` 만에 성공했지만, 첫 날씨 도구 호출은 `120ms` 뒤 오류가 났다. 최종 답만 저장했다면 보이지 않았을 실패가 한 줄의 span으로 남는다.

```text
trace=trace-demo-001 total=320ms errors=1
agent.run 320ms OK
  model.plan 80ms OK
  tool.get_weather 120ms ERROR
  tool.get_weather.retry 80ms OK
  model.answer 40ms OK
slowest=tool.get_weather 120ms
```

앞 글에서 [같은 입력의 여러 실행을 최종 결과와 실행 경로로 나눠 평가하는 방법]({{ '/posts/ai-agent-evaluation-task-trace/' | relative_url }})을 배웠다. 평가는 실패가 반복되는지를 수치로 알려 준다. 추적은 그중 한 실행 안으로 들어가 **어느 단계가, 누구의 호출 때문에, 얼마나 늦거나 실패했는지**를 다시 찾게 해 준다.

## 1. 직관: trace는 한 실행, span은 그 안의 한 단계다

사용자가 “서울 날씨를 확인해 우산 여부를 알려 줘”라고 요청했다고 하자. 에이전트는 계획을 만들고, 날씨 도구를 호출하고, 결과를 읽어 답한다. 이 전체 여정이 trace다. 모델 계획, 첫 도구 호출, 재시도, 최종 답변처럼 시작과 끝이 있는 개별 작업은 span이다.

모든 span에 같은 `trace_id`를 넣으면 서로 다른 단계가 한 요청에서 나왔음을 알 수 있다. 각 span에는 고유한 `span_id`를 주고, 자식 span의 `parent_id`에 직접 원인이 된 부모의 `span_id`를 기록한다. 시간순 목록만으로는 동시에 실행된 단계나 재시도의 원인을 구분하기 어렵지만, 부모·자식 관계가 있으면 실행 구조를 복원할 수 있다.

<figure class="study-figure">
  <img src="{{ '/assets/images/ai-agents/agent-trace-span-waterfall.svg' | relative_url }}" alt="trace-demo-001 실행 안에서 320밀리초의 agent.run 부모 span 아래 모델 계획 80밀리초, 오류가 난 날씨 도구 120밀리초, 성공한 재시도 80밀리초, 최종 답변 40밀리초가 시간순으로 연결된 폭포도">
  <figcaption>그림 1. 같은 trace ID와 부모 span을 기록하면 최종 성공 뒤에 숨은 도구 오류와 재시도를 한 실행 안에서 찾을 수 있다.</figcaption>
</figure>

[에이전트 루프가 판단·행동·관찰을 상태에 쌓는 구조]({{ '/posts/ai-agent-loop-state-python/' | relative_url }})와 비교하면 역할이 선명하다. 루프는 다음 행동을 결정하는 실행 구조이고, 추적은 그 구조를 바꾸지 않고 관찰한 사실을 남긴다. 기록기가 실패해도 에이전트의 판단 규칙이 달라져서는 안 된다.

관측성은 trace 파일을 많이 모으는 일과 같지 않다. 관측성은 남긴 신호를 이용해 “어디서 실패했는가?”, “어느 단계가 느린가?” 같은 질문에 답할 수 있는 성질이다. 이 글에서는 로그·메트릭·trace 전체를 넓게 다루지 않고, 에이전트 실행을 재구성하는 trace와 span의 최소 필드에 집중한다.

## 2. 기호와 수식: 시간과 관계를 함께 기록한다

span $s$의 시작 시각을 $t_s^{start}$, 종료 시각을 $t_s^{end}$라고 하면 지연 시간은 다음과 같다.

$$
d_s=t_s^{end}-t_s^{start}
$$

예제의 첫 도구 span은 `80ms`에 시작해 `200ms`에 끝나므로 $200-80=120ms$다. 전체 실행 span은 `0ms`부터 `320ms`까지이므로 `320ms`다.

여기서 부모와 자식의 시간을 모두 더해 전체 지연이라고 부르면 안 된다. `agent.run`의 320ms 안에 네 자식의 시간이 이미 포함되어 있다. 자식 span이 겹칠 수도 있으므로 합계는 실제 경과 시간보다 더 커질 수 있다. 전체 체감 시간은 루트 span의 끝과 시작 차이로 보고, 단계별 병목은 자식 span의 길이와 겹침을 함께 본다.

오류 개수는 상태가 `ERROR`인 span의 지시 함수로 셀 수 있다.

$$
E=\sum_{s \in S}\mathbf{1}(status_s=\text{ERROR})
$$

이 예제에서는 첫 도구 호출 하나만 오류이므로 $E=1$이다. 루트는 재시도 뒤 최종 답을 냈으므로 `OK`다. 따라서 “최종 성공”과 “중간 오류 없음”은 서로 다른 관측값이다.

## 3. 작은 손계산: 성공한 320ms 안을 나눈다

루트 span 아래 단계는 계획 `80ms`, 첫 도구 호출 `120ms`, 재시도 `80ms`, 답변 `40ms`다. 이 예제는 순차 실행이라 네 값의 합도 `320ms`지만, 이는 우연히 루트 시간과 같은 것이다. 병렬 단계가 생기면 단순 합은 달라진다.

| span | 부모 | 구간 | 지연 | 상태 |
| --- | --- | ---: | ---: | --- |
| `agent.run` | 없음 | 0–320ms | 320ms | OK |
| `model.plan` | `agent.run` | 0–80ms | 80ms | OK |
| `tool.get_weather` | `agent.run` | 80–200ms | 120ms | ERROR |
| `tool.get_weather.retry` | `agent.run` | 200–280ms | 80ms | OK |
| `model.answer` | `agent.run` | 280–320ms | 40ms | OK |

가장 느린 자식은 `120ms`인 첫 도구 호출이다. 동시에 유일한 오류 span이므로, 이 실행에서 먼저 볼 곳은 최종 답변 문장이 아니라 날씨 도구의 첫 호출과 재시도 조건이다.

## 4. 실행 가능한 Python 실습

아래 코드는 외부 API나 패키지를 사용하지 않는다. 비밀키, 사용자 입력, 도구의 원문 응답도 저장하지 않는다. 고정한 span 다섯 개에서 트리를 출력하고 오류 수와 가장 느린 자식을 계산하므로 매번 같은 결과가 나온다.

```python
spans = [
    {"trace_id": "trace-demo-001", "span_id": "root", "parent_id": None,
     "name": "agent.run", "start_ms": 0, "end_ms": 320, "status": "OK"},
    {"trace_id": "trace-demo-001", "span_id": "plan", "parent_id": "root",
     "name": "model.plan", "start_ms": 0, "end_ms": 80, "status": "OK"},
    {"trace_id": "trace-demo-001", "span_id": "tool-1", "parent_id": "root",
     "name": "tool.get_weather", "start_ms": 80, "end_ms": 200,
     "status": "ERROR"},
    {"trace_id": "trace-demo-001", "span_id": "tool-2", "parent_id": "root",
     "name": "tool.get_weather.retry", "start_ms": 200, "end_ms": 280,
     "status": "OK"},
    {"trace_id": "trace-demo-001", "span_id": "answer", "parent_id": "root",
     "name": "model.answer", "start_ms": 280, "end_ms": 320, "status": "OK"},
]

by_parent = {}
for span in spans:
    span["duration_ms"] = span["end_ms"] - span["start_ms"]
    by_parent.setdefault(span["parent_id"], []).append(span)

def show(parent_id, depth=0):
    for span in by_parent.get(parent_id, []):
        print(f'{"  " * depth}{span["name"]} '
              f'{span["duration_ms"]}ms {span["status"]}')
        show(span["span_id"], depth + 1)

root = by_parent[None][0]
errors = sum(span["status"] == "ERROR" for span in spans)
children = [span for span in spans if span["parent_id"] == root["span_id"]]
slowest = max(children, key=lambda span: span["duration_ms"])

print(f'trace={root["trace_id"]} total={root["duration_ms"]}ms errors={errors}')
show(None)
print(f'slowest={slowest["name"]} {slowest["duration_ms"]}ms')
```

## 5. 결과 해석: 무엇을 기록하지 않을지도 설계다

출력은 최종 실행이 성공했어도 중간에 오류와 재시도가 있었음을 보여 준다. 다음 실행에서 도구가 계속 느리다면 `tool.get_weather` span들의 지연 분포를 비교할 수 있고, 오류가 특정 인수에서만 발생한다면 허용한 속성으로 원인을 좁힐 수 있다. 한 실행을 설명하는 trace와 여러 실행을 요약하는 평가는 경쟁 관계가 아니다. 앞 글의 성공률이 이상해졌을 때 이번 글의 span을 열어 실패 위치를 찾는 식으로 이어진다.

2026년 12월 4일 현재 OpenTelemetry trace 데이터 모델은 같은 `TraceId`를 공유하는 span과 `ParentSpanId` 관계로 하나의 실행 경로를 구성하며, span 지연을 종료 시각과 시작 시각의 차이로 정의한다. OpenAI Agents SDK의 공식 문서도 한 워크플로를 trace로, 모델 생성·도구 호출·가드레일·핸드오프 같은 작업을 span으로 기록한다고 설명한다. 특정 SDK를 쓰지 않은 이 예제도 그 공통 구조만 재현한다.

관찰 데이터에는 원래 요청, 모델 출력, 도구 인수와 반환값이 들어가기 쉽다. 그러나 디버깅에 편하다는 이유로 개인정보나 비밀키를 그대로 저장하면 안 된다. 먼저 `trace_id`, 단계 이름, 시간, 상태처럼 질문에 필요한 최소 필드를 정하고, 입력·출력 본문은 기본 제외하거나 명시적 삭제 규칙을 거친다. 공식 Agents SDK 문서도 생성과 함수 호출 span이 민감한 입력·출력을 담을 수 있음을 경고하고 별도 설정을 제공한다.

`trace_id`도 사람의 이메일이나 주문 번호를 그대로 쓰지 않는다. 추적용 무작위 식별자와 업무 식별자를 분리하고, 둘을 연결해야 한다면 접근 권한과 보존 기간을 따로 관리한다. 또한 trace가 없다는 사실을 실행이 없었다는 뜻으로 해석하면 안 된다. 샘플링, 전송 지연, 내보내기 실패로 일부 span이 빠질 수 있으므로 관찰 데이터 자체의 누락 가능성도 함께 본다.

## 6. 직접 바꿔 보는 연습

먼저 `model.plan`과 첫 도구 호출의 시간 구간을 일부 겹쳐 보자. 자식 지연의 합과 루트 지연이 달라지는지 확인하면 병렬 실행에서 단순 합이 왜 위험한지 알 수 있다.

다음에는 `parent_id`가 존재하지 않는 span을 하나 추가하고, 출력 전에 잘못된 부모 참조를 검사하자. 마지막으로 span마다 `attempt` 속성을 넣어 첫 호출과 재시도를 묶고, 오류가 난 뒤 재시도가 없었던 trace만 찾는 조건을 작성해 보자.

## 핵심 요약

- trace는 한 번의 전체 실행이고, span은 그 안에서 시작과 끝을 가진 한 단계다.
- 같은 `trace_id`와 `parent_id`를 기록하면 모델 호출과 도구 호출의 인과 구조를 복원할 수 있다.
- span 지연은 종료 시각에서 시작 시각을 빼지만, 부모와 자식 시간을 모두 더해 전체 지연으로 쓰면 안 된다.
- 최종 성공 뒤에도 중간 오류가 남을 수 있으며, 민감한 입력·출력은 기본 기록 대상에서 제외한다.

## 다음 글 예고

다음 글에서는 [가드레일로 도구 실행 전 조건을 검사하는 방법]({{ '/posts/ai-agent-guardrails-tool-validation/' | relative_url }})을 배우고, 차단된 요청이 상태를 바꾸지 않는지 Python으로 확인한다.

## 참고 자료

1. [OpenTelemetry, Traces Data Model](https://opentelemetry.io/docs/specs/otel/trace/data-model/) — trace ID, span ID, 부모 관계, 시각과 상태를 정의한 공식 데이터 모델.
2. [OpenAI Agents SDK, Tracing](https://openai.github.io/openai-agents-python/tracing/) — 에이전트 실행의 모델 생성·도구 호출·가드레일·핸드오프 span과 민감 데이터 설정을 설명한 공식 문서.
3. [OpenAI, Evaluate agent workflows](https://developers.openai.com/api/docs/guides/agent-evals) — 개별 trace의 실패를 반복 가능한 평가 사례로 연결하는 공식 안내.
