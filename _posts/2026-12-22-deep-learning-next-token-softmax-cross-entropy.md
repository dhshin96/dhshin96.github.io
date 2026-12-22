---
title: "딥러닝 입문 ⑬: 다음 토큰 확률과 교차엔트로피를 계산하는 원리"
date: 2026-12-22 20:00:00 +0900
categories: [학습과 모델링]
tags: [딥러닝, Transformer, 소프트맥스, 로짓, 교차엔트로피, Python]
description: "디코더 출력 벡터를 어휘별 로짓과 다음 토큰 확률로 바꾸는 과정을 배웁니다. 어휘 세 개의 인공 예제로 정답 토큰 손실과 두 위치의 평균 손실을 순수 Python으로 검산합니다."
reading_time: 12
series: "처음 시작하는 딥러닝"
level: "입문"
math: true
---

> **이번 글의 목표:** 디코더의 숫자 벡터가 다음 토큰의 확률이 되는 과정을 계산하고, 정답에 부여한 확률로 교차엔트로피 손실을 구한다.

어휘별 점수 `[2, 1, 0]`을 확률로 바꾸면 **`[0.6652, 0.2447, 0.0900]`**, 첫 토큰이 정답일 때 손실은 **`0.4076`**이다. 같은 점수라도 둘째 토큰이 정답이면 손실은 **`1.4076`**이 된다. 출력층의 계산만 따라갈 수 있도록 벡터와 가중치를 직접 정했다.

## 1. 직관: 표현 벡터와 어휘별 점수는 다르다

앞 글의 [크로스 어텐션 실습]({{ '/posts/deep-learning-transformer-cross-attention/' | relative_url }})에서는 디코더가 원문 정보를 읽는 방법을 살폈다. 그렇게 모은 정보는 여전히 숫자 벡터다. 최종 디코더 출력을 얻은 뒤에는 **어휘의 각 토큰에 점수 하나씩**을 붙이는 출력층이 필요하다. 크로스 어텐션의 가중합을 곧바로 토큰 확률로 읽어서는 안 된다.

예를 들어 최종 표현이 좌표 두 개이고 어휘가 세 개라면, 출력층은 숫자 두 개를 받아 점수 세 개를 만든다. 이 점수가 로짓(logit)이다. 로짓은 음수여도 되고 합이 1일 필요도 없다. 소프트맥스는 세 점수를 함께 비교해 합이 1인 확률 분포로 바꾼다. 한 위치의 다음 토큰 후보들은 같은 분모를 나눠 쓴다.

어텐션은 읽을 **시퀀스 위치**를 비교했고, 출력층은 생성할 **어휘 항목**을 비교한다. 어휘에는 단어 조각이나 종료 기호도 들어갈 수 있다. 여기서는 분할기 없이 `가`, `나`, `<eos>`라는 세 토큰만 지정한다.

## 2. 기호와 수식: 어휘 방향으로 정규화한다

한 위치의 최종 디코더 출력을 행벡터 $h$, 어휘 크기를 $V$라고 하자. 토큰 인덱스는 0부터 $V-1$까지다. 출력 가중치 $W$와 편향 $b$로 로짓 $z$를 만든다.

$$
z=hW+b,\qquad p_j=\frac{\exp(z_j)}{\sum_{k=0}^{V-1}\exp(z_k)}
$$

$h$의 좌표가 $d$개면 $W$는 $d\times V$, $b$와 $z$는 좌표가 $V$개다. 여러 위치를 한꺼번에 계산해도 같은 $W$를 쓰고, 각 위치의 어휘 방향으로 따로 소프트맥스를 적용한다.

정답 토큰의 인덱스를 $y$라 하면, 이번 글에서 쓸 한 위치의 교차엔트로피는 다음과 같다.

$$
L=-\log p_y
$$

로그는 자연로그다. 정답에 높은 확률을 주면 손실이 작아지고, 정답 확률이 작으면 손실이 커진다. 앞서 다룬 [손실함수와 이진 교차엔트로피]({{ '/posts/deep-learning-loss-functions-mse-cross-entropy/' | relative_url }})에서 선택지를 세 토큰으로 넓힌 셈이다. 정답은 위치마다 하나이며, 클래스 가중치와 레이블 스무딩은 사용하지 않는다. 패딩 없는 두 유효 위치의 손실을 같은 비중으로 평균 낸다.

## 3. 손계산: 벡터 두 개에서 정답 확률 하나까지

첫 위치의 출력 $h=[1,0]$, 편향은 영벡터, 출력 가중치는 다음처럼 정한다. 열 순서는 `가`, `나`, `<eos>`다.

$$
W=\begin{bmatrix}2&1&0\\0&1&2\end{bmatrix},\qquad
z=[1,0]W=[2,1,0]
$$

첫 열의 내적은 $1\times2+0\times0=2$다. 나머지 열도 같은 방법으로 1과 0을 얻는다. 이 세 점수에서 최댓값 2를 빼면 `[0, -1, -2]`, 지수화하면 약 `[1, 0.3679, 0.1353]`이다. 합 `1.5032`로 나누면 첫 토큰 `가`의 확률은 약 `0.6652`가 된다. 정답이 `가`이므로 손실은 반올림 전 확률로 계산한 $-\log p_0\approx0.4076$이다.

최댓값을 빼도 지수의 공통 배수가 분자·분모에서 약분되어 확률은 같다. 가장 큰 지수를 0으로 만들어 큰 양수의 지수 계산을 피한다.

<figure class="study-figure">
  <img src="{{ '/assets/images/deep-learning/next-token-softmax-cross-entropy.svg' | relative_url }}" alt="인공 예제의 첫 위치: 디코더 출력 h=[1,0]에 2행 3열 출력 가중치를 곱하면 가, 나, 종료 토큰의 로짓은 2, 1, 0이다. 어휘 방향 소프트맥스로 확률 0.6652, 0.2447, 0.0900을 얻고 정답 가의 음의 로그는 손실 0.4076이다.">
  <figcaption>그림 1. 한 위치의 출력층 계산. 디코더 출력과 가중치를 직접 정한 예제에서 정답 ‘가’의 손실을 구한다.</figcaption>
</figure>

## 4. 실행 가능한 Python 실습

외부 패키지와 난수 없이 실행한다. 두 위치의 벡터와 가중치를 직접 지정하므로 학습은 하지 않는다. 첫 위치의 정답은 `가`, 둘째는 `<eos>`다. 두 출력 벡터는 정답 시퀀스의 앞부분을 입력으로 받은 디코더의 최종 출력이라고 가정한다. 실제 입력과 정답을 한 칸씩 맞추는 작업은 다음 글에서 다룬다.

```python
import math

vocab = ["가", "나", "<eos>"]
hidden = [[1.0, 0.0], [0.0, 2.0]]
W = [[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]]
b = [0.0, 0.0, 0.0]
targets = [0, 2]


def output_logits(h):
    return [sum(h[i] * W[i][j] for i in range(2)) + b[j]
            for j in range(len(vocab))]


def probabilities_and_loss(logits, target):
    if not logits or not all(math.isfinite(z) for z in logits):
        raise ValueError("finite, nonempty logits required")
    if not 0 <= target < len(logits):
        raise ValueError("target outside vocabulary")
    maximum = max(logits)
    exps = [math.exp(z - maximum) for z in logits]
    total = sum(exps)
    probs = [e / total for e in exps]
    loss = (maximum - logits[target]) + math.log(total)
    return probs, loss


losses = []
for position, (h, target) in enumerate(zip(hidden, targets), 1):
    z = output_logits(h)
    probs, loss = probabilities_and_loss(z, target)
    # 동점이면 먼저 나온 인덱스를 고른다: 이 예제에서 정한 규칙.
    predicted = max(range(len(vocab)), key=lambda j: probs[j])
    losses.append(loss)
    print(f"position {position} logits:", z)
    print("probabilities:", [round(p, 4) for p in probs])
    print(f"greedy={vocab[predicted]}, target={vocab[target]}, loss={loss:.4f}")
print(f"mean loss: {sum(losses) / len(losses):.4f}")

z = output_logits(hidden[0])
_, changed_target = probabilities_and_loss(z, 1)
shifted, shifted_loss = probabilities_and_loss([v + 1000 for v in z], 0)
uniform, uniform_loss = probabilities_and_loss([0.0] * 3, 0)
print(f"target changed to 나: {changed_target:.4f}")
print("shifted probabilities:", [round(p, 4) for p in shifted])
print(f"shifted loss: {shifted_loss:.4f}")
print("uniform probabilities:", [round(p, 4) for p in uniform])
print(f"uniform loss: {uniform_loss:.4f}")
```

실행 출력 전체다. 내부 계산은 반올림하지 않고 표시할 때만 소수 넷째 자리까지 반올림한다.

```text
position 1 logits: [2.0, 1.0, 0.0]
probabilities: [0.6652, 0.2447, 0.09]
greedy=가, target=가, loss=0.4076
position 2 logits: [0.0, 2.0, 4.0]
probabilities: [0.0159, 0.1173, 0.8668]
greedy=<eos>, target=<eos>, loss=0.1429
mean loss: 0.2753
target changed to 나: 1.4076
shifted probabilities: [0.6652, 0.2447, 0.09]
shifted loss: 0.4076
uniform probabilities: [0.3333, 0.3333, 0.3333]
uniform loss: 1.0986
```

## 5. 결과 해석: 맞혔는지와 얼마나 확신했는지를 나눈다

둘째 위치는 `h=[0,2]`라서 로짓이 `[0,2,4]`다. 정답 `<eos>`와 다른 후보의 점수 차이가 첫 위치보다 커 정답 확률은 `0.8668`로 높고 손실은 `0.1429`로 낮다. 두 위치에서 최대 확률 토큰을 골랐을 때 모두 정답이지만, 손실은 서로 다르다. 평균 손실은 두 위치의 손실을 더해 2로 나눈 0.2753이다.

코드는 확률을 구한 뒤 다시 로그를 취하는 대신, 같은 식을 안정적인 형태로 계산한다. $m=\max_j z_j$일 때 다음 식을 쓴다.

$$
L=(m-z_y)+\log\sum_{k=0}^{V-1}\exp(z_k-m)
$$

작은 확률이 컴퓨터에서 0으로 반올림되면 `log(0)`을 계산할 수 있으므로 손실은 로짓에서 직접 구한다. 실제 PyTorch의 `CrossEntropyLoss`도 클래스 인덱스 정답을 쓸 때 정규화하지 않은 로짓을 입력으로 받는다. 이미 소프트맥스를 적용한 확률을 이 API에 넣으면 여기서 의도한 손실과 달라진다. API 규약은 2026년 12월 22일 공식 문서로 확인했다.

최대 확률 토큰을 고르는 탐욕 선택은 생성 규칙 하나다. 손실 계산에는 정답의 인덱스를 사용한다. 코드의 `max`는 동점이면 어휘 목록에서 먼저 나온 인덱스를 고르도록 했다. 이 예제에서 정한 동점 처리 규칙이다.

## 6. 직접 바꿔 보는 연습

마지막 세 실험을 하나씩 추적하자. 정답만 `나`로 바꾸면 확률은 그대로인데 손실은 `1.4076`으로 커진다. 모든 로짓에 1000을 더하면 확률과 손실은 그대로다. 절대 점수보다 후보 사이의 차이가 중요하다는 것을 확인할 수 있다.

이어 `W`의 여섯 값을 모두 0으로 바꿔 본문 루프를 다시 실행하자. 편향도 0이므로 두 위치 모두 균등 확률이 되고 각 손실과 평균 손실은 `1.0986`이다. 탐욕 선택은 두 번 다 `가`여서 둘째 정답 `<eos>`는 맞히지 못한다.

## 핵심 요약

- 출력층은 디코더 표현을 어휘별 로짓으로 바꾸고, 소프트맥스는 어휘 방향의 확률을 만든다.
- 손실은 정답 확률의 음의 자연로그이며 탐욕 선택 결과와 구분한다.
- 여러 위치의 평균에는 실제 계산에 포함한 유효 위치 수를 사용한다.
- 로짓에서 최댓값을 빼 확률을 구하고, 손실도 로짓에서 직접 계산한다.

## 다음 글 예고

다음 글에서는 디코더 입력과 정답을 한 칸씩 옮겨 맞추는 교사 강요(teacher forcing)를 다룬다. 시작·종료 토큰과 인과 마스크를 연결해, 학습할 때 정답의 앞부분을 쓰는 이유를 살펴본다.

## 참고 자료

1. [Vaswani 외, Attention Is All You Need, 3.4절](https://arxiv.org/html/1706.03762v7) — 최종 디코더 출력을 선형 변환과 소프트맥스로 다음 토큰 확률로 바꾸는 구조.
2. [Dive into Deep Learning, Softmax Regression](https://d2l.ai/chapter_linear-classification/softmax-regression.html) — 로짓, 다중 클래스 확률, 교차엔트로피와 log-sum-exp 관계.
3. [PyTorch 공식 문서, CrossEntropyLoss](https://docs.pytorch.org/docs/2.16/generated/torch.nn.CrossEntropyLoss.html) — 로짓 입력, 클래스 인덱스 정답과 손실 규약. 실습은 PyTorch 없이 순수 Python으로 실행했다.
