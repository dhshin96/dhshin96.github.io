---
title: "딥러닝 입문 ⑫: 크로스 어텐션이 인코더 출력을 읽는 원리와 실습"
date: 2026-12-08 20:00:00 +0900
categories: [학습과 모델링]
tags: [딥러닝, Transformer, 크로스 어텐션, 인코더, 디코더, Python]
description: "크로스 어텐션의 쿼리는 디코더에서, 키와 값은 인코더에서 오는 이유를 배웁니다. 두 쿼리와 세 원문 위치의 가중합을 순수 Python으로 계산하고 값 교환·패딩 제외 결과를 비교합니다."
reading_time: 12
series: "처음 시작하는 딥러닝"
level: "입문"
math: true
---

> **이번 글의 목표:** 디코더 쿼리 두 개가 인코더의 키·값 세 쌍을 읽는 과정을 계산하고, 셀프 어텐션의 인과 마스크를 그대로 옮기면 안 되는 이유를 설명한다.

쿼리 `[1, 0]`이 키 `[[2, 0], [0, 2], [0, 0]]`을 조회하면 가중치는 **`[0.6728, 0.1636, 0.1636]`**, 값 `[10, 20, 40]`의 가중합은 **`16.5432`**다. 쿼리만 `[0, 1]`로 바꾸면 출력은 **`21.6358`**이 된다. 학습된 번역 모델이 아니라, 정보의 출처와 가중합을 분리해 보려고 만든 인공 예제다.

## 1. 직관: 지금 만든 표현으로 원문을 다시 읽는다

앞 글의 [인과 마스크 실습]({{ '/posts/deep-learning-transformer-causal-mask/' | relative_url }})에서는 디코더가 목표 문장의 미래 위치를 보지 못하게 했다. 그렇다면 원문 정보는 어디서 가져올까? 인코더가 만든 원문 표현을 읽는 별도 연결이 **크로스 어텐션**, 또는 교차 어텐션이다.

원래 Transformer의 디코더 블록은 마스크드 셀프 어텐션 뒤에 크로스 어텐션을 두고, 그 뒤에 위치별 피드포워드 신경망을 둔다. 각 부분층에는 잔차 연결과 정규화가 함께 붙는다. 이번에는 그중 원문을 읽는 계산 하나만 떼어 낸다. 셀프 어텐션 결과를 포함한 디코더의 현재 표현이 조회의 출발점이고, 인코더 출력이 조회할 정보다.

셀프 어텐션은 쿼리·키·값의 출처가 같은 시퀀스다. 크로스 어텐션에서는 쿼리의 출처와 키·값의 출처가 갈라진다. 계산식이 새로 생기는 것이 아니라, 같은 어텐션 식에 서로 다른 두 시퀀스를 연결하는 셈이다. 따라서 목표 문장 길이와 원문 길이가 같을 필요도 없다.

## 2. 기호와 수식: 행은 목표 위치, 열은 원문 위치

디코더 쪽 표현을 $D$, 인코더 출력을 $H$라고 하면 학습 가능한 투영 행렬로 다음 세 행렬을 만든다.

$$
Q=DW_Q,\qquad K=HW_K,\qquad V=HW_V
$$

$$
A=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right),\qquad C=AV
$$

$d_k$는 쿼리와 키의 좌표 수이며, 소프트맥스는 **각 행의 원문 위치 방향**으로 계산한다. 목표 위치가 $m$개, 원문 위치가 $n$개라면 $Q$는 $m\times d_k$, $K$는 $n\times d_k$, 가중치 $A$는 $m\times n$이다. 값이 위치마다 $d_v$개 좌표를 가지면 $V$는 $n\times d_v$, 결과 $C$는 $m\times d_v$가 된다.

즉 원문의 어느 위치를 얼마나 읽을지 정하되, 결과의 행 수는 디코더 쿼리 수를 따른다. 쿼리와 키의 좌표 수는 내적을 위해 같아야 하지만, 값의 좌표 수까지 같아야 하는 것은 아니다. 아래 예제는 $m=2$, $n=3$, $d_k=2$, $d_v=1$로 잡는다.

## 3. 작은 손계산: 첫 쿼리의 세 가중치를 추적한다

투영을 마친 $Q$, $K$, $V$를 직접 지정하자. 첫 쿼리는 `[1, 0]`이고, 세 키와 내적하면 `[2, 0, 0]`이다. 이를 $\sqrt{2}$로 나눈 점수는 약 `[1.4142, 0, 0]`이다. 최댓값을 빼서 지수화하면 `[1, 0.2431, 0.2431]`, 그 합으로 나누면 `[0.6728, 0.1636, 0.1636]`이 된다.

이제 각 키와 짝지어진 값 10, 20, 40을 같은 순서로 섞는다. 반올림 전 가중치로 계산한 결과는 다음과 같다.

$$
c_1=a_{11}\times10+a_{12}\times20+a_{13}\times40
\approx16.5432
$$

둘째 쿼리 `[0, 1]`은 둘째 키와 더 큰 내적을 만든다. 첫 두 가중치가 바뀌어 `[0.1636, 0.6728, 0.1636]`이 되고 결과는 `21.6358`이다. 둘 다 같은 원문 값 세 개를 읽었지만 조회 기준이 달라 서로 다른 표현을 만든다. 가장 큰 가중치의 값 하나만 고르는 연산은 아니다.

<figure class="study-figure">
  <img src="{{ '/assets/images/deep-learning/transformer-cross-attention.svg' | relative_url }}" alt="디코더의 두 쿼리 Q와 인코더에서 온 세 키 K 및 세 값 V를 연결한 크로스 어텐션. 2행 3열 가중치의 첫 행은 0.6728, 0.1636, 0.1636이고 둘째 행은 0.1636, 0.6728, 0.1636이다. 값 10, 20, 40을 섞은 출력은 16.5432와 21.6358이다.">
  <figcaption>그림 1. 인공 예제의 한 헤드 계산. 쿼리 두 개가 같은 원문 세 위치를 읽으며, 출력은 두 개다. 투영·잔차 연결·정규화는 생략했다.</figcaption>
</figure>

## 4. 실행 가능한 Python 실습

외부 패키지나 난수 없이 실행한다. 이미 투영된 숫자를 사용하므로 가중치 학습과 완전한 디코더 블록은 구현하지 않는다. `keep`은 원문 위치를 포함할지 정하는 목록으로, `False`인 위치는 소프트맥스의 분모에서도 뺀다. 모든 위치가 제외되면 유효한 확률을 만들 수 없어 오류를 낸다.

```python
import math

queries = [[1.0, 0.0], [0.0, 1.0]]
keys = [[2.0, 0.0], [0.0, 2.0], [0.0, 0.0]]
values = [10.0, 20.0, 40.0]


def cross_attention(qs, ks, vs, keep=None):
    if keep is None:
        keep = [True] * len(ks)
    if not ks or not (len(ks) == len(vs) == len(keep)):
        raise ValueError("key/value/mask lengths must match")
    if not any(keep):
        raise ValueError("at least one source position is required")
    width = len(ks[0])
    if width == 0 or any(len(x) != width for x in ks + qs):
        raise ValueError("query/key widths must match")
    weights, outputs = [], []
    for q in qs:
        scores = [sum(a * b for a, b in zip(q, k)) / math.sqrt(width)
                  if ok else -math.inf for k, ok in zip(ks, keep)]
        maximum = max(scores)
        exps = [math.exp(s - maximum) for s in scores]
        row = [e / sum(exps) for e in exps]
        weights.append(row)
        outputs.append(sum(w * v for w, v in zip(row, vs)))
    return weights, outputs


weights, outputs = cross_attention(queries, keys, values)
for i, (row, out) in enumerate(zip(weights, outputs), 1):
    print(f"query {i} weights:", [round(x, 4) for x in row])
    print(f"query {i} output: {out:.4f}")

swapped_weights, swapped = cross_attention(queries, keys, [40.0, 20.0, 10.0])
print("value swap, weights unchanged:", weights == swapped_weights)
print("value swap outputs:", [round(x, 4) for x in swapped])
_, excluded = cross_attention(queries, keys, values, [True, True, False])
print("exclude source 3:", [round(x, 4) for x in excluded])
_, zero_query = cross_attention([[0.0, 0.0]], keys, values)
print("zero query output:", round(zero_query[0], 4))
```

실행 출력 전체는 다음과 같다. 내부 계산은 반올림하지 않고 표시할 때만 소수 넷째 자리까지 반올림한다.

```text
query 1 weights: [0.6728, 0.1636, 0.1636]
query 1 output: 16.5432
query 2 weights: [0.1636, 0.6728, 0.1636]
query 2 output: 21.6358
value swap, weights unchanged: True
value swap outputs: [31.821, 21.6358]
exclude source 3: [11.9557, 18.0443]
zero query output: 23.3333
```

## 5. 결과 해석: 점수는 키로, 내용은 값으로 결정한다

값의 첫째와 셋째를 교환해도 가중치는 그대로다. 점수 계산에 $V$가 들어가지 않기 때문이다. 그러나 첫 쿼리의 출력은 `31.8210`로 달라진다. 큰 가중치가 붙은 첫 키의 값이 10에서 40으로 바뀌었기 때문이다. 둘째 출력은 우연히 그대로인데, 이 행에서 교환한 두 위치의 가중치가 같아서다. 값이 바뀌면 모든 출력이 반드시 바뀐다고 해석하면 안 된다.

여기서는 키를 고정하고 값만 바꿨다. 실제로 원문 입력을 바꾸면 같은 인코더 출력에서 파생되는 키와 값이 함께 변할 수 있다. 이 조작은 두 역할을 분리하기 위한 실험이며, 숫자의 변화가 번역 품질을 뜻하지 않는다.

또한 원문 세 위치가 모두 유효하다면 첫 쿼리도 세 위치 전체를 읽는다. 원문은 생성 시작 전에 이미 주어져 있으므로 디코더 셀프 어텐션의 삼각형 마스크를 이곳에 그대로 붙이지 않는다. 목표 위치 번호와 원문 위치 번호 사이에는 '미래'를 정하는 공통 시간축이 없기 때문이다. 다만 원문의 빈 패딩 위치는 제외해야 한다. 코드의 셋째 위치 제외 실험은 이때 분모가 달라지는 효과를 보여 준다.

## 6. 직접 바꿔 보는 연습

코드 마지막의 영벡터 쿼리는 내적 점수가 모두 0이어서 세 값의 평균인 `23.3333`을 만든다. 이 호출에 `keep=[True, True, False]`를 추가하면 남은 두 값의 평균 `15.0`이 나오는지 확인하자. 이어 `keep=[False, False, False]`로 바꾸면 0을 출력하는 대신 `ValueError`가 발생해야 한다. 읽을 위치가 없다는 상황을 조용히 정상 출력으로 처리하지 않는 연습이다.

가중합 자체가 낯설면 [쿼리·키·값을 처음 계산한 글]({{ '/posts/deep-learning-attention-query-key-value/' | relative_url }})에서 한 쿼리의 계산을 복습하면 좋다. 이번에는 같은 연산을 두 시퀀스 사이에 연결했다는 차이를 짚어 보자.

## 핵심 요약

- 크로스 어텐션은 디코더에서 만든 쿼리로 인코더의 키·값을 읽는다.
- 목표 길이와 원문 길이는 달라도 되며, 출력 위치 수는 쿼리 수를 따른다.
- 값만 바꾸면 가중치는 유지되지만 가중합은 달라질 수 있다.
- 전체 원문을 주는 설정에서는 인과 마스크 대신 원문의 패딩 제외 여부를 확인한다.

## 다음 글 예고

다음 글 [다음 토큰 확률과 교차엔트로피를 계산하는 원리]({{ '/posts/deep-learning-next-token-softmax-cross-entropy/' | relative_url }})에서는 디코더의 출력 벡터를 어휘별 점수로 바꾸고, 다음 토큰의 확률과 교차엔트로피 손실을 계산한다.

## 참고 자료

1. [Vaswani 외, Attention Is All You Need, 3.1·3.2.3절](https://arxiv.org/html/1706.03762v7) — 원래 Transformer의 디코더 구성과 인코더–디코더 어텐션의 Q·K·V 출처.
2. [Dive into Deep Learning, Encoders, Decoders, and Cross-Attention](https://d2l.ai/chapter_transformers/encoders-decoders.html) — 두 시퀀스를 연결하는 구조와 원문 패딩 마스크. 이 글의 순수 Python 실습은 교과서의 모델 학습 코드와 별개다.
