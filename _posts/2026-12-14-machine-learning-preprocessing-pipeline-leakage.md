---
title: "머신러닝 입문 ⑬: 전처리 파이프라인으로 데이터 누수 막기"
date: 2026-12-14 20:00:00 +0900
categories: [기반 지식, 학습과 모델링]
tags: [머신러닝, 전처리, 파이프라인, 데이터 누수, 표준화, Python]
description: "표준화의 fit과 transform을 구분하고 검증 자료가 거리 계산을 바꾸는 과정을 손계산합니다. 순수 Python으로 학습 전용 전처리와 누수된 전처리의 예측을 비교합니다."
reading_time: 12
series: "처음 시작하는 머신러닝"
level: "입문"
math: true
---

> **이번 글의 목표:** 표준화의 통계량은 학습 자료에서만 구하고, 검증 자료에는 그 값을 그대로 적용한다. 이 순서를 전처리 파이프라인으로 묶는 이유를 설명한다.

학습점 두 개로 표준화하면 검증점의 예측은 **0**이다. 같은 계산에 검증 자료까지 섞으면 예측은 **1**로 바뀐다. 정답을 미리 읽지 않아도 평가 자료의 특성값이 예측 규칙에 영향을 줄 수 있다. 아래는 이 경로를 드러내려고 만든 네 점짜리 인공 예제다. 실제 분류 성능을 추정하거나 특정 전처리의 우열을 가리려는 실험은 아니다.

앞의 [하이퍼파라미터와 그리드 탐색]({{ '/posts/machine-learning-hyperparameter-grid-search/' | relative_url }})에서는 후보마다 같은 폴드로 평가했다. 이번에는 그 폴드 안에서 전처리를 어디까지 학습해야 하는지 살핀다.

## 1. 직관: 눈금을 정하는 일도 학습이다

두 특성의 범위가 다르면 유클리드 거리에서 큰 단위의 특성이 더 크게 작용할 수 있다. 표준화는 각 특성에서 평균을 빼고 표준편차로 나누어 눈금을 조정한다. 여기서 평균과 표준편차는 자료를 보고 정하는 값이다. 분류기가 정답을 배우는 과정과 별개로, 전처리도 자료에서 정보를 얻는다.

**fit은 눈금을 정하고, transform은 정해진 눈금으로 바꾼다.** 검증 자료가 들어올 때 평균을 다시 구하면 학습 때와 다른 좌표계를 쓰게 된다. 학습과 검증을 합쳐 눈금을 구하면 좌표계는 같아도, 검증 자료를 미리 이용했다는 문제가 남는다. 학습 자료로 한 번 정한 값을 두 집합에 똑같이 적용해야 한다.

평가에 쓰려던 정보가 학습 절차에 들어가는 현상을 **데이터 누수**라고 한다. 레이블을 직접 넘기는 경우만 해당하지 않는다. 이 글에서는 검증 특성값이 표준편차에 들어가는 한 가지 경로에 집중한다.

<figure class="study-figure">
  <img src="{{ '/assets/images/machine-learning/preprocessing-pipeline-leakage.svg' | relative_url }}" alt="학습점 A와 B에서만 평균과 표준편차를 계산하고 학습 및 검증 자료에 같은 변환을 적용한다. 검증점을 통계량 계산에 섞으면 Q의 제곱거리가 A 4.114, B 0.514로 바뀌어 예측이 0에서 1로 바뀐다.">
  <figcaption>그림 1. 인공 예제의 한 분할. 검증 자료는 변환과 평가에 사용하며, 눈금을 정하는 fit에는 넣지 않는다. 점수 상승을 보장하는 그림이 아니다.</figcaption>
</figure>

## 2. 기호와 수식: 어느 집합의 평균인가

학습 집합을 $T$, 그 크기를 $n$이라 하면 특성 $j$의 변환은 다음과 같다.

$$
\mu_j=\frac{1}{n}\sum_{i\in T}x_{ij},\qquad
s_j=\sqrt{\frac{1}{n}\sum_{i\in T}(x_{ij}-\mu_j)^2},\qquad
z_j=\frac{x_j-\mu_j}{s_j}
$$

분모는 $n-1$이 아니라 $n$이다. scikit-learn의 `StandardScaler`와 같은 정의를 쓴다. 값이 모두 같아 $s_j=0$이면 코드에서는 나눗셈용 값을 1로 둔다. 표준화는 분포를 정규분포로 바꾸는 작업이 아니며, 새 자료의 평균이 반드시 0이 되게 하는 작업도 아니다. 0이 되는 것은 통계량을 구한 학습 자료의 특성별 평균이다.

두 점 $a,b$를 같은 통계량으로 변환하면 제곱거리는 $d^2(a,b)=\sum_j((a_j-b_j)/s_j)^2$다. 차이를 구할 때 평균은 사라지지만 표준편차는 남는다. 따라서 검증 자료가 평균에 영향을 준다는 사실만으로 설명을 끝내면 부족하다. 이 예제에서 이웃 순서를 바꾸는 것은 **특성별 표준편차의 비율**이다. 특성이 하나뿐이면 같은 양수로 거리를 나누어도 최근접 이웃의 순서는 바뀌지 않는다.

## 3. 작은 손계산: 검증점 Q의 이웃을 추적한다

학습점은 $A=(0,0)$, 레이블 0과 $B=(2,10)$, 레이블 1이다. 검증점은 $Q=(1.5,0)$, 레이블 0과 $R=(1,100)$, 레이블 1로 고정한다. 두 특성에는 별도 단위나 현실 의미를 부여하지 않는다. 가까운 학습점 하나의 레이블을 그대로 예측하는 1-최근접 이웃을 사용한다.

학습점만 보면 평균은 $(1,5)$, 표준편차는 $(1,5)$다. Q에서 두 학습점까지의 제곱거리를 계산하자.

$$
d^2(Q,A)=(1.5/1)^2+(0/5)^2=2.25
$$

$$
d^2(Q,B)=(-0.5/1)^2+(-10/5)^2=4.25
$$

거리가 작은 A의 레이블 **0**이 예측값이다. 반면 네 점을 모두 써서 눈금을 정하면 표준편차는 약 $(0.740,42.057)$이 된다. R의 두 번째 특성 100이 그 축의 눈금을 크게 늘린다. 두 번째 특성 차이 10의 영향이 줄면서 Q의 제곱거리는 A까지 **4.114**, B까지 **0.514**가 된다. 이제 B의 레이블 **1**을 예측한다. 학습점과 Q는 그대로인데 다른 검증점 R이 Q의 예측에 관여한 것이다.

## 4. 실행 가능한 Python 실습

Python 표준 라이브러리만 사용한다. 난수나 후보 탐색은 없고, 분할과 학습점 순서를 고정한다. 거리가 같으면 먼저 적은 학습점을 고른다. 비교는 반올림 전 값으로 하고 출력만 소수 셋째 자리까지 표시한다. 결측값 없는 유한한 두 특성만 다루며 범용 전처리 구현은 아니다.

```python
from math import sqrt

train = [(0, 0), (2, 10)]
labels = [0, 1]
valid = [(1.5, 0), (1, 100)]
answers = [0, 1]

def fit_scale(rows):
    if not rows:
        raise ValueError("학습 자료가 비어 있습니다")
    n = len(rows)
    means = [sum(r[j] for r in rows) / n for j in range(2)]
    scales = [
        sqrt(sum((r[j] - means[j]) ** 2 for r in rows) / n) or 1.0
        for j in range(2)
    ]
    return means, scales

def transform(rows, means, scales):
    return [
        [(r[j] - means[j]) / scales[j] for j in range(2)]
        for r in rows
    ]

def evaluate(fit_rows):
    means, scales = fit_scale(fit_rows)
    fitted = transform(train, means, scales)
    queries = transform(valid, means, scales)
    distances, predictions = [], []
    for q in queries:
        d2 = [sum((q[j] - r[j]) ** 2 for j in range(2)) for r in fitted]
        nearest = min(range(len(train)), key=lambda i: (d2[i], i))
        distances.append(d2)
        predictions.append(labels[nearest])
    accuracy = sum(p == y for p, y in zip(predictions, answers)) / len(answers)
    return scales, distances[0], predictions, accuracy

for name, rows in [("학습만", train), ("검증혼합", train + valid)]:
    scales, q_d2, predictions, accuracy = evaluate(rows)
    print(name)
    print("표준편차:", [f"{s:.3f}" for s in scales])
    print("Q 제곱거리:", [f"{d:.3f}" for d in q_d2])
    print(f"예측={predictions}, 정확도={accuracy:.3f}")
```

실행 출력 전체는 다음과 같다.

```text
학습만
표준편차: ['1.000', '5.000']
Q 제곱거리: ['2.250', '4.250']
예측=[0, 1], 정확도=1.000
검증혼합
표준편차: ['0.740', '42.057']
Q 제곱거리: ['4.114', '0.514']
예측=[1, 1], 정확도=0.500
```

## 5. 결과 해석: 점수보다 정보의 경계를 본다

누수된 쪽의 정확도가 오히려 낮다. 누수가 모든 표본에서 점수를 올린다는 법칙은 없다. 문제는 평가에 남겨 둔 자료를 이미 사용해 평가의 독립성을 훼손했다는 데 있다. 올바른 절차의 1.000도 인공 검증점 두 개를 맞혔다는 뜻뿐이다. 실제 일반화 성능의 근거로 삼을 수 없다. 이 실습은 누수 경로 비교이며 최종 테스트는 수행하지 않는다.

코드의 `evaluate(train)`는 통계량 계산 → 학습·검증 변환 → 이웃 예측을 순서대로 묶는다. KNN은 회귀계수처럼 값을 최적화하는 학습 대신 학습점을 보관해 예측 때 거리를 구한다. 그래도 앞단 표준화의 통계량은 학습 집합에 맞춰 구해야 한다.

이 순서를 라이브러리에서 묶는 도구가 `Pipeline`이다. 중간 전처리 단계의 `fit`과 `transform` 뒤에 마지막 모델의 `fit`을 연결한다. 예측 때는 이미 학습한 전처리로 변환한 뒤 모델을 호출한다. **파이프라인 전체**를 교차검증이나 그리드 탐색에 전달해야 각 폴드의 학습 부분으로 전처리를 새로 학습한다. 전체 자료를 먼저 표준화해 놓고 분류기만 교차검증하면 누수는 남는다.

폴드마다 새로 학습한다는 점이 헷갈리면 [K-겹 교차검증의 분할과 평균]({{ '/posts/machine-learning-k-fold-cross-validation/' | relative_url }})을 복습하자. 이번 코드가 한 분할의 내부라면, 교차검증은 학습·검증 역할을 바꾸며 이 전체 절차를 반복하는 것이다. 평균과 표준편차가 폴드마다 달라도 정상이다.

후보를 고른 뒤에는 테스트를 제외한 개발 자료 전체로 전처리와 모델을 다시 학습할 수 있다. 테스트에는 변환과 예측만 적용한다. 이 단계의 역할은 [학습·검증·테스트 분리]({{ '/posts/machine-learning-train-validation-test-split/' | relative_url }})와 같다. 파이프라인을 써도 테스트를 fit에 넣으면 문제가 생기므로, 도구와 별개로 전달하는 자료의 범위를 확인해야 한다.

코드를 검토할 때는 점수표보다 `fit_scale`에 들어가는 행 목록을 먼저 보자. `transform`의 입력에 검증점이 있는 것은 정상이고, `fit_scale`의 입력에 검증점이 있는 것이 이 예제의 누수다. 정답 배열 `answers`는 정확도 계산에만 쓰인다. 정답을 통계량 계산에 넘기지 않았다는 사실만으로는 안전성을 확인할 수 없다. 또한 파이프라인은 이미 겹쳐 나뉜 표본이나 잘못 정한 분할을 자동으로 고치지 않는다. 자료를 나누는 단계와 나눈 뒤 처리하는 단계는 각각 확인해야 한다.

## 6. 직접 바꿔 보는 연습

1. R을 `(1, 10)`으로 바꿔 두 경로를 실행한다. 혼합 경로의 Q 제곱거리는 약 4.114와 4.457이며, 두 경로 모두 예측 `[0, 1]`이 된다. 예측이 같다고 누수가 없다고 말할 수 있는가?
2. `fit_scale([(2, 10), (2, 10)])`을 실행한다. 평균은 `[2.0, 10.0]`, 나눗셈용 눈금은 `[1.0, 1.0]`이다. 같은 두 점을 변환하면 모두 `[0.0, 0.0]`이 되는지 확인한다.

## 핵심 요약

- 표준화도 평균과 표준편차를 자료에서 학습한다. 학습 자료로 fit하고 검증·테스트에는 transform만 적용한다.
- 표준편차는 특성별 거리의 비중을 바꾼다. 정답 없이 특성만 섞어도 누수가 생길 수 있다.
- 교차검증에는 전처리와 모델을 묶은 전체 파이프라인을 전달한다. 누수 여부를 점수의 높고 낮음만으로 판단하지 않는다.

## 다음 글 예고

다음 글에서는 **주성분 분석(PCA)과 차원 축소**를 다룬다. 두 특성을 한 축으로 줄일 때 보존하는 변동과 잃는 정보를 작은 좌표 예제로 확인한다.

## 참고 자료

공식 문서 확인일: 2026-12-14. 실습은 scikit-learn을 설치하지 않는 순수 Python 구현이다.

- scikit-learn, [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html) — 전처리 누수와 분할별 fit·transform 원칙.
- scikit-learn, [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html) — 특성별 표준화, 분산 분모와 상수 특성 처리.
- scikit-learn, [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html) — 전처리와 추정기를 연결해 함께 교차검증하는 공식 API.
