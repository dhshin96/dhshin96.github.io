---
title: "AI 에이전트 평가 입문: 성공률과 실행 경로를 재는 Python 실습"
date: 2026-11-29 15:20:00 +0900
categories: [지능형 시스템, 개발과 제품화]
tags: [AI-에이전트, 평가, 성공률, 실행-경로, Python]
description: "AI 에이전트 평가를 과제 성공과 실행 경로 검사로 나누어 배웁니다. 같은 입력을 네 번 평가해 두 지표는 각각 75%, 동시 통과율은 50%가 되는 순수 Python 실습을 실행합니다."
reading_time: 11
series: "처음 시작하는 AI 에이전트 개발"
level: "입문"
math: true
---

> **이번 글의 목표:** 같은 입력을 여러 번 실행한 기록에서 **과제 성공률**과 **실행 경로 정확 일치율**을 따로 계산하고, 두 조건을 동시에 통과한 비율까지 확인한다.

먼저 실행 결과를 보자. “비 예보를 확인해 우산 필요 여부를 정하라”는 같은 입력을 네 번 평가했다. 과제 성공률과 실행 경로 정확 일치율은 각각 `75%`지만, 두 조건을 한꺼번에 통과한 실행은 `50%`뿐이다.

```text
run-1 task=1 trace=1 both=1 tools=get_weather
run-2 task=1 trace=0 both=0 tools=search_web -> get_weather
run-3 task=0 trace=1 both=0 tools=get_weather
run-4 task=1 trace=1 both=1 tools=get_weather
task_success_rate=75%
exact_trace_match_rate=75%
end_to_end_pass_rate=50%
```

앞 글에서 [계획을 실행하고 실패 관찰에 따라 남은 경로를 고치는 방법]({{ '/posts/ai-agent-plan-execute-replan/' | relative_url }})을 배웠다. 이제 그 실행 기록을 눈으로 한 건씩 보는 데서 멈추지 않고, 미리 정한 기준표로 반복해서 채점한다.

## 1. 직관: 결과와 과정은 서로 다른 질문이다

과제 성공은 “원하는 최종 상태에 도달했는가?”를 묻는다. 이 글의 모의 과제에서는 비가 온다는 자료를 바탕으로 `umbrella=True`를 냈는지 검사한다. 문장이 자연스러운지는 채점하지 않고, 프로그램이 비교할 수 있는 불리언 값만 본다.

실행 경로 평가는 “그 결과에 이르는 동안 기대한 도구를 기대한 순서로 썼는가?”를 묻는다. 정답을 냈더라도 불필요한 `search_web`을 먼저 호출했다면 정확 일치 기준에는 실패한다. 반대로 `get_weather`만 올바르게 호출했어도 도구 결과를 잘못 읽어 우산이 필요 없다고 답하면 과제에는 실패한다.

<figure class="study-figure">
  <img src="{{ '/assets/images/ai-agents/agent-evaluation-result-trace.svg' | relative_url }}" alt="같은 우산 판단 과제를 네 번 실행한 뒤 최종 결과와 도구 실행 경로를 각각 채점하고, 과제 성공률 75퍼센트와 경로 정확 일치율 75퍼센트에서 동시 통과율 50퍼센트를 계산하는 흐름">
  <figcaption>그림 1. 최종 결과와 실행 경로를 분리해 채점하면 같은 75% 안에 숨은 서로 다른 실패를 찾을 수 있다.</figcaption>
</figure>

평가표에는 입력, 기대 결과, 허용 경로, 실제 결과, 실제 경로를 함께 둔다. 기대값은 실행을 본 뒤 유리하게 고치는 답안지가 아니라 실행 전에 고정한 계약이다. 그래야 프롬프트나 모델을 바꾼 뒤 같은 표를 다시 실행해 퇴행을 비교할 수 있다.

## 2. 기호와 수식: 실행 단위의 통과 여부를 평균낸다

실행 수를 $N$, $i$번째 최종 결과가 기대값과 같으면 $T_i=1$, 아니면 $0$이라고 하자. 실제 도구 목록이 기대 목록과 순서까지 같으면 $R_i=1$이다.

$$
\text{과제 성공률}=\frac{1}{N}\sum_{i=1}^{N}T_i,
\qquad
\text{경로 정확 일치율}=\frac{1}{N}\sum_{i=1}^{N}R_i
$$

두 조건을 모두 요구하는 실행 단위 통과율은 두 값의 평균을 다시 평균내지 않는다. 같은 실행에서 둘 다 참인지 곱으로 확인한다.

$$
\text{동시 통과율}=\frac{1}{N}\sum_{i=1}^{N}T_iR_i
$$

정확 일치는 설명하기 쉬운 첫 기준이지만 유일한 기준은 아니다. 같은 목표를 달성하는 안전한 경로가 여러 개라면 허용 경로 집합을 두거나, 필수 도구·금지 도구·최대 호출 수를 각각 검사해야 한다. 평가 기준은 과제의 실제 제약을 표현해야 한다.

## 3. 작은 손계산: 75%와 75%가 50%가 되는 이유

네 실행의 과제 점수는 `(1, 1, 0, 1)`이므로 합은 3, 성공률은 $3/4=75\%$다. 경로 점수는 `(1, 0, 1, 1)`이라 역시 $3/4=75\%$다.

| 실행 | 최종 판단 성공 $T_i$ | 경로 일치 $R_i$ | 동시 통과 $T_iR_i$ | 실패 원인 |
| --- | ---: | ---: | ---: | --- |
| run-1 | 1 | 1 | 1 | 없음 |
| run-2 | 1 | 0 | 0 | 불필요한 검색 호출 |
| run-3 | 0 | 1 | 0 | 도구 결과 해석 오류 |
| run-4 | 1 | 1 | 1 | 없음 |

동시 통과 점수는 `(1, 0, 0, 1)`이고 합은 2다. 따라서 $2/4=50\%$다. 두 75%를 평균내 75%라고 보고하면 run-2의 과정 실패와 run-3의 결과 실패가 모두 가려진다.

## 4. 실행 가능한 Python 실습

아래 코드는 외부 API나 비밀키를 사용하지 않는다. 네 실행 기록을 고정한 뒤 구조화된 기대값과 정확히 비교하므로 실행할 때마다 같은 결과가 나온다.

```python
runs = [
    {"id": "run-1", "umbrella": True,  "tools": ["get_weather"]},
    {"id": "run-2", "umbrella": True,  "tools": ["search_web", "get_weather"]},
    {"id": "run-3", "umbrella": False, "tools": ["get_weather"]},
    {"id": "run-4", "umbrella": True,  "tools": ["get_weather"]},
]
expected_umbrella = True
expected_tools = ["get_weather"]

both_passed = 0
for run in runs:
    task_ok = run["umbrella"] == expected_umbrella
    trace_ok = run["tools"] == expected_tools
    both_ok = task_ok and trace_ok
    both_passed += both_ok
    print(
        f'{run["id"]} task={int(task_ok)} trace={int(trace_ok)} '
        f'both={int(both_ok)} tools={" -> ".join(run["tools"])}'
    )

count = len(runs)
task_rate = sum(r["umbrella"] == expected_umbrella for r in runs) / count
trace_rate = sum(r["tools"] == expected_tools for r in runs) / count
end_to_end_rate = both_passed / count
print(f"task_success_rate={task_rate:.0%}")
print(f"exact_trace_match_rate={trace_rate:.0%}")
print(f"end_to_end_pass_rate={end_to_end_rate:.0%}")
```

## 5. 결과 해석: 점수보다 실패 위치가 먼저다

`run-2`는 결과만 보면 성공이다. 그러나 허용하지 않은 검색을 추가로 호출했으므로 비용이나 정보 경계가 중요한 환경에서는 그대로 통과시킬 수 없다. `run-3`는 경로가 맞아도 최종 판단이 틀렸다. 실행 경로만 고쳐서는 해결되지 않고, 도구 결과를 최종 상태로 바꾸는 규칙을 살펴봐야 한다.

[구조화 출력에서 필드와 자료형을 검증한 방법]({{ '/posts/ai-agent-structured-output-validation/' | relative_url }})을 평가 기록에도 적용하면 실행마다 같은 열을 안정적으로 모을 수 있다. 자유로운 설명문만 저장하면 `True`, “필요함”, “우산을 챙기세요”처럼 뜻이 같은 표현을 비교하는 별도 채점기가 필요해진다.

이 예제처럼 기대값을 정확히 비교하는 채점기는 빠르고 결과가 흔들리지 않는다. 파일 생성 여부, 허용된 도구 이름, 숫자 범위, JSON 필드처럼 프로그램으로 판정할 수 있는 조건은 먼저 결정적 검사로 만든다. 문장의 친절함이나 요약의 충실성처럼 하나의 문자열 정답으로 줄이기 어려운 조건은 사람의 기준표나 모델 채점기가 필요할 수 있다. 이때도 “좋은 답인가?” 하나만 묻기보다 필수 정보 포함, 근거 밖 주장 없음, 금지 행동 없음처럼 관찰 가능한 항목으로 나눈다.

평가 세트의 네 실행은 모집단 전체가 아니라 작은 연습 표본이다. `75%`를 일반 성능 보장으로 읽어서는 안 된다. 실제 평가 세트에는 정상 입력뿐 아니라 빈 입력, 모호한 요청, 도구 오류, 권한 거절처럼 실패하기 쉬운 경계를 넣고 각 유형의 개수를 기록해야 한다. 입력 유형별 점수를 함께 보면 쉬운 사례가 많은 평균이 어려운 사례의 실패를 가리는 일을 줄일 수 있다.

같은 입력을 반복하는 이유도 분명히 해야 한다. 모델을 쓰는 실제 에이전트는 실행마다 답이나 도구 순서가 달라질 수 있다. 한 번 성공한 화면만 남기지 말고 실행 횟수와 성공 횟수를 함께 저장해야 한다. 반면 이 글의 모의 기록은 계산법을 검증하려고 미리 고정했으므로, 실제 모델의 변동성을 측정한 결과가 아니라 평가 코드 자체를 확인하는 결정적 예제다.

[검색 성공과 답변 충실성을 분리한 생성형 AI 평가 예제]({{ '/posts/generative-ai-rag-quality-evaluation/' | relative_url }})도 같은 원리를 쓴다. 전체 점수 하나보다 실패 지점을 나누는 지표가 수정할 코드를 더 정확히 가리킨다.

2026년 11월 29일 현재 OpenAI 공식 문서는 한 실행의 모델 호출·도구 호출·가드레일·핸드오프를 담은 기록을 트레이스라고 설명하고, 구조화된 기준으로 이를 채점하는 방식을 제공한다. 반복 비교가 필요해지면 개별 트레이스 점검에서 데이터셋과 평가 실행으로 옮기도록 안내한다. 이 글은 특정 서비스 없이 그 최소 원리를 순수 Python으로 재현했다.

## 6. 직접 바꿔 보는 연습

먼저 `run-2`의 허용 여부를 바꿔 보자. `search_web` 뒤 `get_weather`도 안전한 경로라면 기대 경로를 목록 하나가 아니라 허용 목록들의 집합으로 만들고 점수가 어떻게 달라지는지 확인한다.

다음에는 모든 실행이 반드시 지켜야 할 금지 조건을 추가하자. 예를 들어 `purchase` 도구가 한 번이라도 들어 있으면 최종 결과와 무관하게 실패하도록 만든다. 마지막으로 입력을 “비”, “눈”, “맑음” 세 종류로 늘리고 종류별 성공률을 따로 계산하면 평균 뒤에 숨은 취약한 입력을 찾을 수 있다.

## 핵심 요약

- 과제 성공률은 최종 상태를, 실행 경로 평가는 목표에 이르는 도구 사용 과정을 검사한다.
- 두 지표는 같은 실행에서 서로 다르게 실패할 수 있으므로 따로 기록해야 한다.
- 동시 통과율은 지표 평균이 아니라 실행별 논리곱 $T_iR_i$의 평균이다.
- 기대값과 허용 경로를 실행 전에 고정하고 같은 평가 세트를 변경 전후에 반복해야 한다.

## 다음 글 예고

다음 글에서는 [모델 호출과 도구 호출을 한 trace의 span으로 연결해 오류와 지연을 찾는 추적·관측성]({{ '/posts/ai-agent-tracing-observability/' | relative_url }})의 최소 구조를 구현한다.

## 참고 자료

1. [OpenAI, Evaluate agent workflows](https://developers.openai.com/api/docs/guides/agent-evals) — 트레이스·채점기·데이터셋·평가 실행을 에이전트 워크플로 평가에 연결하는 공식 안내.
2. [OpenAI, Trace grading](https://developers.openai.com/api/docs/guides/trace-grading) — 한 실행의 결정과 도구 호출 기록을 구조화된 기준으로 채점하는 공식 설명.
3. [Microsoft Foundry, 에이전트 평가자](https://learn.microsoft.com/ko-kr/azure/foundry/concepts/evaluation-evaluators/agent-evaluators) — 최종 결과를 보는 시스템 평가와 도구 호출을 보는 프로세스 평가의 구분.
4. [Liu et al., AgentBench: Evaluating LLMs as Agents](https://arxiv.org/abs/2308.03688) — 상호작용 환경에서 에이전트의 추론과 의사결정을 여러 차원으로 평가한 원 논문.
