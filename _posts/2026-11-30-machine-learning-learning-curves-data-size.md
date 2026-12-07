---
title: "머신러닝 입문 ⑪: 학습곡선으로 데이터 크기와 오차 진단하기"
date: 2026-11-30 20:00:00 +0900
categories: [기반 지식, 학습과 모델링]
tags: [머신러닝, 학습곡선, 데이터 크기, 과대적합, 과소적합, 일반화, Python]
description: "학습 자료 수를 늘리며 학습 MSE와 검증 MSE를 함께 계산합니다. 4개에서 64개로 늘렸을 때 두 오차의 격차가 0.256에서 0.004로 줄어드는 과정을 순수 Python으로 재현합니다."
reading_time: 12
series: "처음 시작하는 머신러닝"
level: "입문"
math: true
---

> **이번 글의 목표:** 학습곡선의 두 축과 두 오차를 읽고, 데이터를 더 모으면 현재 모델의 검증 오차가 줄어들 가능성이 있는지 판단한다.

같은 선형회귀 모델에 학습 자료를 4개만 주면 학습 MSE는 **0.015**, 검증 MSE는 **0.271**이다. 자료를 64개까지 늘리면 두 값은 **0.110**과 **0.115**가 된다. 학습 오차는 커졌지만 검증 오차는 낮아졌고, 두 오차의 격차는 0.256에서 0.004로 줄었다. 이 변화를 자료 수에 따라 이은 것이 학습곡선이다.

앞 글의 [과대적합과 L2 규제]({{ '/posts/machine-learning-overfitting-l2-regularization/' | relative_url }})에서는 규제 강도를 바꿨다. 이번에는 모델과 규제는 그대로 두고 학습 자료의 개수만 바꿔, 데이터 추가가 실제로 도움이 되는 상황을 구분한다.

## 1. 직관: 쉬운 네 문제를 외운 점수만 보면 안 된다

자료가 네 개뿐이면 직선은 그 네 점에 우연히 섞인 흔들림까지 따라가기 쉽다. 그래서 학습 오차는 매우 작지만, 처음 보는 검증 자료에서는 기울기와 절편이 맞지 않아 오차가 커질 수 있다. 자료가 늘면 모든 점을 동시에 잘 맞춰야 하므로 학습 오차는 오히려 조금 커진다. 대신 일부 점의 우연한 흔들림이 평균화되어 검증 오차는 내려갈 수 있다.

**학습곡선(learning curve)**은 가로축에 학습 표본 수 $m$, 세로축에 학습 점수와 검증 점수 또는 오차를 놓은 그래프다. 이 글은 값이 작을수록 좋은 MSE를 사용한다. 정확도처럼 값이 클수록 좋은 점수를 쓴 그래프와는 위아래 해석이 반대이므로 세로축 이름을 먼저 확인해야 한다.

<figure class="study-figure">
  <img src="{{ '/assets/images/machine-learning/learning-curves-data-size.svg' | relative_url }}" alt="학습 표본 수가 4, 8, 16, 32, 64개로 늘 때 학습 MSE는 0.015, 0.065, 0.066, 0.106, 0.110이고 검증 MSE는 0.271, 0.158, 0.127, 0.123, 0.115로 변하는 학습곡선">
  <figcaption>그림 1. 표본이 늘수록 검증 오차가 낮아지고 학습·검증 오차의 격차가 좁아진다.</figcaption>
</figure>

## 2. 기호와 수식: 같은 절차를 크기별로 반복한다

학습 자료가 $m$개일 때 모델을 새로 맞춘 뒤 학습 오차를 계산한다.

$$
E_{\text{train}}(m)=\frac{1}{m}\sum_{i=1}^{m}(y_i-\hat y_i)^2
$$

같은 모델을 학습에 쓰지 않은 검증 자료 $n$개에 적용하면 다음 값을 얻는다.

$$
E_{\text{valid}}(m)=\frac{1}{n}\sum_{j=1}^{n}(y_j-\hat y_j)^2
$$

$m$을 여러 값으로 바꾸고 모델을 매번 처음부터 학습해야 한다. 검증 자료는 모델의 계수를 맞추는 데 쓰지 않는다. 표본을 우연히 어떻게 골랐는지에 따라 곡선이 흔들릴 수 있으므로, 실제 분석에서는 [K-겹 교차검증의 평균과 표준편차]({{ '/posts/machine-learning-k-fold-cross-validation/' | relative_url }})처럼 여러 분할의 결과를 평균하고 퍼짐도 함께 확인한다.

## 3. 작은 손계산: 오차의 크기와 격차를 함께 본다

표본이 4개일 때 두 오차의 격차는 $0.271-0.015=0.256$이다. 64개일 때는 $0.115-0.110=0.005$이며, 반올림 전 값으로는 0.004다. 검증 MSE는 $(0.271-0.115)/0.271\times100\approx57.6\%$ 낮아졌다.

여기서 학습 MSE가 0.015에서 0.110으로 커진 것을 성능 악화로만 읽으면 안 된다. 네 점보다 예순네 점을 모두 맞추는 일이 더 어렵기 때문이다. 중요한 변화는 처음 보는 자료의 오차가 낮아지고, 학습 자료와 검증 자료의 성능 차이가 거의 사라졌다는 점이다.

## 4. 실행 가능한 Python 실습

아래 코드는 외부 패키지 없이 결정적 의사난수 생성기로 학습 자료 64개와 별도 검증 자료 200개를 만든다. 정답 관계는 $y=1+2x$이고 각 표본에는 -0.6에서 0.6 사이의 잡음이 더해진다. 같은 자료 묶음의 앞부분을 4, 8, 16, 32, 64개로 늘리며 절편과 기울기를 다시 계산한다.

```python
def make_data(seed, count):
    state = seed
    data = []
    for _ in range(count):
        state = (1664525 * state + 1013904223) % (2 ** 32)
        x = 2 * (state / 2 ** 32) - 1
        state = (1664525 * state + 1013904223) % (2 ** 32)
        noise = 0.6 * (2 * (state / 2 ** 32) - 1)
        data.append((x, 1 + 2 * x + noise))
    return data

def fit_line(data):
    mean_x = sum(x for x, _ in data) / len(data)
    mean_y = sum(y for _, y in data) / len(data)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in data)
    denominator = sum((x - mean_x) ** 2 for x, _ in data)
    slope = numerator / denominator
    intercept = mean_y - slope * mean_x
    return intercept, slope

def mse(data, weights):
    intercept, slope = weights
    return sum(
        (y - (intercept + slope * x)) ** 2 for x, y in data
    ) / len(data)

train_pool = make_data(seed=2, count=64)
valid_data = make_data(seed=999, count=200)

for size in [4, 8, 16, 32, 64]:
    train_data = train_pool[:size]
    weights = fit_line(train_data)
    print(
        f"m={size:2d} | 학습 MSE={mse(train_data, weights):.3f} | "
        f"검증 MSE={mse(valid_data, weights):.3f}"
    )
```

실행 출력은 다음과 같다.

```text
m= 4 | 학습 MSE=0.015 | 검증 MSE=0.271
m= 8 | 학습 MSE=0.065 | 검증 MSE=0.158
m=16 | 학습 MSE=0.066 | 검증 MSE=0.127
m=32 | 학습 MSE=0.106 | 검증 MSE=0.123
m=64 | 학습 MSE=0.110 | 검증 MSE=0.115
```

## 5. 결과 해석: 데이터 추가의 이득도 평평해진다

4개에서 16개 사이에는 검증 MSE가 0.271에서 0.127로 크게 줄었다. 반면 32개에서 64개로 두 배 늘렸을 때는 0.123에서 0.115로 조금만 줄었다. 곡선이 평평해지기 시작했으므로 같은 방식의 자료를 더 모아 얻을 추가 이득도 작아질 가능성이 있다. 이는 확정된 한계가 아니라 현재 표본과 모델에서 보인 신호다.

학습 오차는 낮고 검증 오차가 높으며 두 곡선 사이가 계속 넓다면 과대적합 가능성이 있다. 그때는 데이터 추가, 규제 강화, 모델 단순화가 후보가 된다. 두 오차가 모두 높고 비슷한 값에서 평평해지면 데이터만 늘려도 개선이 작을 수 있다. 모델 표현력, 특성, 규제 강도를 다시 살펴야 한다. 다만 “높다”는 절대 숫자가 아니라 같은 문제의 기준 모델과 허용 오차에 비추어 판단한다.

곡선의 한 점만 보고 결론을 내리는 것도 피해야 한다. 학습 크기가 16개일 때 검증 MSE 0.127이 나왔다는 사실은, 그 16개가 모집단을 고르게 대표했다는 뜻이 아니다. 다른 16개를 뽑으면 값이 달라질 수 있다. 크기마다 여러 학습 부분집합을 만들고 평균 오차와 표준편차를 기록하면, 자료 수의 효과와 표본 선택의 우연을 분리해 볼 수 있다. 작은 자료에서 오차 막대가 넓고 자료가 늘수록 좁아진다면 모델이 특정 표본 구성에 덜 민감해진다는 추가 근거가 된다.

또한 모든 크기에서 평가 기준과 전처리를 같게 유지해야 한다. 작은 집합에는 MSE, 큰 집합에는 MAE를 쓰면 곡선의 변화가 데이터 수 때문인지 지표 때문인지 알 수 없다. 표준화가 필요하다면 각 학습 부분집합에서 평균과 표준편차를 구하고, 그 값으로 검증 자료를 변환한다. 전체 자료에서 먼저 계산하면 검증 정보가 학습 과정에 새어 들어가 검증 오차가 실제보다 좋아질 수 있다.

이 예제의 검증 자료 200개는 끝까지 고정했고 모델 선택에 쓰는 검증 세트다. 실제 최종 성능을 보고할 때는 [학습·검증·테스트 자료의 역할]({{ '/posts/machine-learning-train-validation-test-split/' | relative_url }})에 따라 별도 테스트 세트를 마지막 한 번만 사용한다. 학습곡선을 본 뒤 모델을 바꿨다면 검증 결과는 이미 선택에 영향을 준 값이기 때문이다.

데이터 수만 늘린다고 항상 좋아지지는 않는다. 새 자료가 기존 자료의 중복이거나 잘못된 레이블을 포함하면 유효한 정보는 거의 늘지 않는다. 학습곡선은 “몇 개면 충분하다”는 보편적인 답을 주지 않는다. 현재 수집 방식에서 표본을 더 추가할 가치가 있는지, 오차와 격차가 어디까지 변하는지를 보여 주는 진단 도구다.

## 6. 직접 바꿔 보는 연습

1. 학습 크기에 `24`, `48`을 추가해 어느 구간부터 검증 MSE가 평평해지는지 확인한다.
2. `noise` 앞의 `0.6`을 `0.2`와 `1.0`으로 바꾸고 두 곡선의 높이와 간격을 비교한다.
3. `train_pool[:size]` 대신 표본 순서를 다르게 섞어, 작은 자료에서 곡선이 얼마나 흔들리는지 확인한다.

## 핵심 요약

- 학습곡선은 학습 표본 수에 따른 학습 오차와 검증 오차를 함께 보여 준다.
- 학습 오차가 조금 커져도 검증 오차와 두 오차의 격차가 줄면 일반화는 좋아질 수 있다.
- 두 곡선이 평평해진 위치를 보면 같은 종류의 데이터를 더 모을 때의 추가 이득을 가늠할 수 있다.

## 다음 글 예고

다음 글인 [하이퍼파라미터와 그리드 탐색]({{ '/posts/machine-learning-hyperparameter-grid-search/' | relative_url }})에서는 여러 후보를 교차검증으로 공정하게 비교하고, 테스트 세트를 선택 과정에서 분리하는 방법을 익힌다.

## 참고 자료

- scikit-learn, [Validation curves: plotting scores to evaluate models](https://scikit-learn.org/stable/modules/learning_curve.html) — 학습곡선의 정의와 과대적합·과소적합 해석을 설명한 공식 사용자 안내서.
- scikit-learn, [learning_curve API](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.learning_curve.html) — 학습 크기별 교차검증 점수 계산 방식과 반환값을 정의한 공식 문서.
- Google for Developers, [Datasets: Data characteristics](https://developers.google.com/machine-learning/crash-course/overfitting/data-characteristics) — 데이터 양뿐 아니라 품질과 신뢰성을 함께 살펴야 하는 이유를 설명한 공식 강의.
