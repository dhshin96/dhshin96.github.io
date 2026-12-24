---
title: "시계열 예측 입문 ⑧: 단순 지수평활로 최근 값의 가중치 이해하기"
date: 2026-12-09 20:00:00 +0900
categories: [기반 지식, 학습과 모델링]
tags: [시계열, 시계열-예측, 지수평활, 단순-지수평활, 평활계수, Python]
description: "단순 지수평활이 새 관측값과 이전 수준을 섞어 예측을 갱신하는 원리를 배웁니다. 순수 Python으로 평활계수 0.4와 0.8의 다음 예측 105.87과 108.81을 재현합니다."
reading_time: 12
series: "처음 시작하는 시계열 예측"
level: "입문"
math: true
---

> **이번 글의 목표:** 단순 지수평활의 수준 갱신식을 손으로 계산하고, 평활계수 $\alpha$가 최근 관측값의 영향과 예측 반응 속도를 어떻게 바꾸는지 Python으로 확인한다.

갱신 원리를 확인하기 위한 인공 예제다. 여섯 관측값만으로 실제 예측 성능을 평가하지 않는다. 관측값이 `100, 102, 101, 105, 104, 110`일 때 첫 값을 초기 수준으로 두었다. 평활계수 $\alpha=0.4$이면 다음 예측은 **105.87**, $\alpha=0.8$이면 **108.81**이다. 마지막 관측값 110은 같지만 큰 $\alpha$가 최근 변화에 더 빠르게 반응했다. 지수평활은 과거를 버리지 않으면서도 최근 값에 더 많은 무게를 주는 방법이다.

## 1. 직관: 새 값으로 현재 수준을 조금씩 고친다

[나이브 기준선 글]({{ '/posts/time-series-naive-forecast-baseline/' | relative_url }})에서는 마지막 관측값 하나를 그대로 다음 예측으로 사용했다. 단순 지수평활은 한 걸음 더 나아간다. 새 관측값과 지금까지 누적한 수준을 섞어 새로운 수준을 만든다.

예를 들어 이전 수준이 103.12이고 새 관측값이 110이라면 둘 사이에는 6.88의 차이가 있다. $\alpha=0.4$는 이 차이의 40%만큼 수준을 위로 고친다는 뜻이다. 그래서 새 수준은 $103.12+0.4\times6.88\approx105.87$이 된다.

단순 지수평활은 **수준만 있고 뚜렷한 추세와 계절성이 없는 계열**을 위한 출발점이다. 꾸준히 오르는 계열에 쓰면 예측이 변화보다 뒤처질 수 있고, 계절 패턴도 스스로 반복하지 못한다. 먼저 [시계열 구성요소 글]({{ '/posts/time-series-components-chronological-split/' | relative_url }})처럼 시간에 따른 추세와 계절성을 살펴야 하는 이유다.

## 2. 기호와 수식: 수준 갱신식은 오차 수정식과 같다

첫 값을 $y_1$로 세고 초기 수준은 $\ell_1=y_1$로 고정한다. 이후 시점 $t$의 관측값을 $y_t$, 갱신한 수준을 $\ell_t$, 평활계수를 $\alpha$라고 하자. 단순 지수평활의 식은 두 줄이다.

$$
\ell_t=\alpha y_t+(1-\alpha)\ell_{t-1},\qquad 0\le\alpha\le1
$$

$$
\hat y_{t+h\mid t}=\ell_t,\qquad h=1,2,\ldots
$$

첫 식은 새 관측값과 이전 수준의 가중평균이다. 둘째 식은 현재 수준을 미래 예측으로 사용한다. 추세와 계절 성분이 없으므로 여러 단계 앞을 예측해도 값은 마지막 수준으로 같다.

갱신식은 다음처럼 바꿔 쓸 수 있다.

$$
\ell_t=\ell_{t-1}+\alpha(y_t-\ell_{t-1})
$$

괄호 안은 새 관측값과 이전 예측의 차이, 즉 한 단계 예측 오차다. $\alpha$가 크면 오차를 많이 반영해 빠르게 움직이고, 작으면 조금만 반영해 부드럽게 움직인다. $\alpha=1$이면 $\ell_t=y_t$이므로 마지막 값을 그대로 쓰는 나이브 예측과 같아진다.

## 3. 작은 손계산: 110을 보고 수준 갱신하기

$\alpha=0.4$이고, 110을 보기 직전 수준이 $\ell_{t-1}=103.1168$이라고 하자.

$$
\ell_t=0.4\times110+0.6\times103.1168=105.87008
$$

따라서 다음 예측은 105.87이다. 같은 계산을 오차 수정식으로 쓰면 $103.1168+0.4\times(110-103.1168)$이며 결과는 같다.

왜 이름에 ‘지수’가 붙을까? 갱신식을 계속 펼치면 최신 관측값부터 가중치가 $\alpha$, $\alpha(1-\alpha)$, $\alpha(1-\alpha)^2$, $\ldots$로 줄어든다. $\alpha=0.4$일 때 최근 다섯 관측값의 가중치는 `0.4000, 0.2400, 0.1440, 0.0864, 0.0518`이다. 한 시점 과거로 갈 때마다 0.6배가 되므로 오래된 값의 영향이 지수적으로 작아진다.

<figure class="study-figure">
  <img src="{{ '/assets/images/time-series/simple-exponential-smoothing.svg' | relative_url }}" alt="단순 지수평활의 수준 갱신 흐름. 이전 수준 103.12와 새 관측값 110의 차이 6.88에 평활계수 0.4를 곱해 2.75만큼 수정하고 새 수준과 다음 예측 105.87을 만든다. 아래에는 최근 관측값부터 0.4000, 0.2400, 0.1440, 0.0864, 0.0518로 줄어드는 가중치가 표시되어 있다.">
  <figcaption>그림 1. 인공 예제의 갱신 계산이며 표시는 소수 둘째 자리로 반올림했다. 단순 지수평활은 새 관측값과 이전 수준의 차이 중 $\alpha$만큼을 반영한다. 과거로 갈수록 가중치는 $1-\alpha$배씩 줄어든다.</figcaption>
</figure>

## 4. 실행 가능한 Python 실습

중간 계산은 반올림하지 않고 출력만 반올림한다. 다음 코드는 외부 패키지 없이 첫 관측값을 초기 수준으로 두고 모든 수준을 계산한다. 같은 데이터에 $\alpha=0.4$와 0.8을 적용해 반응 속도도 비교한다.

```python
values = [100, 102, 101, 105, 104, 110]


def smooth(alpha):
    level = float(values[0])
    levels = [level]
    for value in values[1:]:
        level = alpha * value + (1 - alpha) * level
        levels.append(level)
    return levels


for alpha in (0.4, 0.8):
    levels = smooth(alpha)
    rounded = [round(level, 2) for level in levels]
    print(f"alpha={alpha:.1f}: {rounded}")
    print(f"next forecast={levels[-1]:.2f}")

weights = [0.4 * (0.6 ** lag) for lag in range(5)]
initial_remainder = 0.6 ** 5
print("recent weights:", [round(weight, 4) for weight in weights])
print("initial remainder:", round(initial_remainder, 4))
print("weight sum:", round(sum(weights) + initial_remainder, 4))
```

실행 출력은 다음과 같다.

```text
alpha=0.4: [100.0, 100.8, 100.88, 102.53, 103.12, 105.87]
next forecast=105.87
alpha=0.8: [100.0, 101.6, 101.12, 104.22, 104.04, 108.81]
next forecast=108.81
recent weights: [0.4, 0.24, 0.144, 0.0864, 0.0518]
initial remainder: 0.0778
weight sum: 1.0
```

## 5. 결과 해석: 큰 $\alpha$가 항상 좋은 것은 아니다

$\alpha=0.8$은 마지막 110에 80%의 가중치를 주므로 예측이 108.81까지 빠르게 올라갔다. 반면 $\alpha=0.4$의 예측은 105.87로 더 완만했다. 큰 $\alpha$는 수준이 갑자기 바뀔 때 빨리 따라가지만 우연한 잡음에도 크게 흔들린다. 작은 $\alpha$는 잡음을 더 많이 평활하지만 실제 변화도 늦게 반영한다.

$\alpha$는 학습 구간의 제곱오차합을 최소화해 추정할 수 있다. 후보를 비교할 때는 [롤링 검증 글]({{ '/posts/time-series-rolling-origin-validation/' | relative_url }})처럼 시간 순서를 지킨다. 선택에 쓰지 않은 마지막 평가 구간은 따로 남긴다. 이 예제는 첫 값으로 초기화하지만 실제 모델에서는 초기 수준도 추정할 수 있다.

`initial remainder` 0.0778은 첫 수준에 남은 가중치다. 최근 다섯 값의 가중치와 합치면 1이 된다. 데이터가 길어질수록 첫 값으로 초기화한 이 코드에서는 $t$번째 수준에 남은 초기값의 가중치가 $(1-\alpha)^{t-1}$이다. $0<\alpha<1$이면 시간이 갈수록 작아진다. 그래서 전체 기록을 다시 읽지 않고 마지막 수준 하나만으로 갱신할 수 있다.

단순 지수평활은 수준만 갱신하므로 상승 추세나 계절 반복을 미래로 연장하지 않는다. 그런 구조가 보이면 추세를 추가한 Holt 방법이나 추세·계절성을 함께 다루는 Holt-Winters 방법이 필요하다.

## 6. 직접 바꿔 보는 연습

1. $\alpha=0.2$로 바꾸면 다음 예측은 103.55다. 110과의 거리를 비교한다.
2. 마지막 값만 90으로 바꾸면 예측은 각각 97.87과 92.81이다. 원래 예측에서 8과 16만큼 내려가는 이유를 갱신식으로 확인한다.
3. 모든 관측값에 50을 더하면 각 수준과 다음 예측도 정확히 50씩 커지는지 확인한다.

## 핵심 요약

- 단순 지수평활은 새 관측값과 이전 수준을 $\alpha$와 $1-\alpha$의 비율로 섞는다.
- 오래된 관측값의 가중치는 과거로 갈수록 $1-\alpha$배씩 줄어든다.
- 큰 $\alpha$는 빠르지만 잡음에 민감하고, 작은 $\alpha$는 부드럽지만 변화에 늦게 반응한다.
- 단순 지수평활은 추세와 계절성이 뚜렷하지 않은 수준 계열에 적합하며 미래 예측은 평평하다.

## 다음 글 예고

다음 글에서는 [시계열을 머신러닝 학습표로 바꾸는 방법]({{ '/posts/time-series-lagged-features/' | relative_url }})을 다룬다. 지연값과 이동 통계를 특성으로 만들 때 미래 정보가 섞이지 않도록 시간 순서를 지키는 원리를 살펴본다.

## 참고 자료

1. [Forecasting: Principles and Practice, Simple exponential smoothing](https://otexts.com/fpp3/exponential-smoothing.html#simple-exponential-smoothing) — 단순 지수평활의 가중평균식, 수준 갱신식, 평평한 다단계 예측과 모수 추정.
2. [statsmodels 0.15.0, SimpleExpSmoothing](https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.SimpleExpSmoothing.html) — 초기 수준 설정과 단순 지수평활 구현의 공식 API 문서.
