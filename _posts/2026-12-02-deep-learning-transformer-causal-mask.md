---
title: "딥러닝 입문 ⑪: Transformer 인과 마스크 손계산·Python 실습"
date: 2026-12-02 20:00:00 +0900
categories: [학습과 모델링]
tags: [딥러닝, Transformer, 디코더, 인과 마스크, 마스크드 셀프 어텐션, Python]
description: "Transformer 디코더의 인과 마스크가 미래 토큰의 어텐션 가중치를 0으로 만드는 과정을 배웁니다. 네 위치의 점수 행렬을 손계산하고 순수 Python으로 검산합니다."
reading_time: 13
series: "처음 시작하는 딥러닝"
level: "입문"
math: true
---

> **이번 글의 목표:** 인과 마스크를 어텐션 점수에 적용해 각 위치가 자기 자신과 이전 위치만 보게 만들고, 미래 값이 바뀌어도 현재 출력이 변하지 않는지 계산한다.

두 번째 위치의 점수 `[1, 2, 0, -1]`에 인과 마스크를 씌우면 가중치는 **`[0.2689, 0.7311, 0, 0]`**이 된다. 값 `[10, 20, 30, 40]`의 가중합은 **`17.3106`**이다. 미래 값 30과 40을 300과 400으로 바꿔도 이 출력은 그대로다. 이번 글에서는 미래 정보를 차단하는 이 삼각형 계산을 확인한다.

앞 글에서 [어텐션과 피드포워드 신경망을 잔차 연결로 묶은 Transformer 인코더 블록]({{ '/posts/deep-learning-transformer-encoder-block/' | relative_url }})을 완성했다. 디코더도 비슷한 블록을 쓰지만, 첫 셀프 어텐션에는 아직 생성되지 않은 위치를 가리는 제약이 하나 더 필요하다.

## 1. 직관: 한꺼번에 계산하되 답지는 가린다

다음 토큰을 예측하는 모델은 왼쪽에서 오른쪽으로 읽는다. 두 번째 위치의 표현을 만들 때 세 번째와 네 번째 토큰을 미리 보면, 예측해야 할 답의 일부를 입력에서 확인하는 셈이다. 학습이 끝난 뒤 실제로 생성할 때는 그 미래 토큰이 아직 존재하지 않으므로 학습 조건과 생성 조건도 어긋난다.

그렇다고 학습할 때 모든 위치를 반드시 순서대로 계산할 필요는 없다. 전체 시퀀스의 쿼리·키·값을 행렬로 한꺼번에 만들고, 각 쿼리가 볼 수 있는 칸만 남기면 된다. 첫 위치는 첫 칸, 둘째 위치는 첫째와 둘째 칸, 넷째 위치는 네 칸 모두를 본다. 허용된 칸이 아래 삼각형을 이루므로 **인과 마스크(causal mask)** 또는 **미래 보기 마스크**라고 부른다.

인과 마스크와 패딩 마스크는 목적이 다르다. 인과 마스크는 현재보다 뒤인 위치를 가리고, 패딩 마스크는 길이를 맞추려고 덧붙인 빈 토큰을 가린다. 이번 글은 인과 마스크만 다룬다.

## 2. 기호와 수식: 점수에 0 또는 마이너스 무한대를 더한다

[쿼리·키·값으로 어텐션 가중합을 만들었던 앞선 계산]({{ '/posts/deep-learning-attention-query-key-value/' | relative_url }})에 마스크 행렬 $M$을 더하면 마스크드 셀프 어텐션이 된다.

$$
\mathrm{MaskedAttention}(Q,K,V)
=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V
$$

쿼리 위치를 $i$, 키 위치를 $j$라고 할 때 마스크는 다음처럼 정한다.

$$
M_{ij}=\begin{cases}
0 & j\le i \\
-\infty & j>i
\end{cases}
$$

허용된 점수에는 0을 더해 그대로 두고, 미래 점수에는 $-\infty$를 더한다. 소프트맥스에서 $e^{-\infty}=0$이므로 가린 칸의 가중치는 0이 된다. 남은 가중치는 허용된 칸끼리 다시 합이 1이 되도록 정규화된다. 소프트맥스 뒤의 가중치를 단순히 0으로만 바꾸면 전체 합이 1보다 작아질 수 있으므로, 마스크는 소프트맥스 전에 적용해야 한다.

## 3. 작은 손계산: 두 번째 위치는 앞의 두 값만 섞는다

네 위치의 값이 $V=[10,20,30,40]$이고, 두 번째 쿼리의 스케일된 점수가 `[1, 2, 0, -1]`이라고 하자. 두 번째 위치에서 세 번째와 네 번째는 미래이므로 마스크 적용 뒤 점수는 `[1, 2, -∞, -∞]`가 된다.

계산을 안정적으로 하려고 최댓값 2를 빼면 `[-1, 0, -∞, -∞]`다. 지수값은 약 `[0.3679, 1, 0, 0]`이고, 합 1.3679로 나눈 가중치는 다음과 같다.

$$
[0.2689,\ 0.7311,\ 0,\ 0]
$$

따라서 두 번째 위치의 출력은 $0.2689\times10+0.7311\times20=17.3106$이다. 마스크가 없다면 미래 값에도 가중치가 생겨 출력은 `19.1438`이 된다. 더 중요한 검사는 미래 값만 `[300, 400]`으로 크게 바꾸는 것이다. 인과 마스크 출력은 여전히 `17.3106`이지만, 마스크 없는 출력은 `54.2139`로 달라진다.

<figure class="study-figure">
  <img src="{{ '/assets/images/deep-learning/transformer-causal-mask.svg' | relative_url }}" alt="네 토큰의 인과 마스크 계산도. 첫 번째 행은 첫 위치만, 두 번째 행은 첫째와 둘째 위치만, 세 번째 행은 첫째부터 셋째 위치까지만, 네 번째 행은 모든 위치를 허용한다. 두 번째 행의 미래 두 칸은 마이너스 무한대로 바뀌어 소프트맥스 가중치가 0이 되고 출력은 17.3106이 된다.">
  <figcaption>그림 1. 인과 마스크는 각 행에서 현재 위치 오른쪽의 점수를 가려 아래 삼각형만 남긴다.</figcaption>
</figure>

## 4. 실행 가능한 Python 실습

다음 코드는 외부 패키지 없이 네 위치의 인과 마스크, 소프트맥스 가중치, 값의 가중합을 계산한다. `-math.inf`를 사용해 원 논문의 마스킹을 그대로 표현한다.

```python
import math

scores = [
    [2.0, 1.0, 0.0, -1.0],
    [1.0, 2.0, 0.0, -1.0],
    [0.0, 1.0, 2.0, -1.0],
    [0.0, 1.0, 2.0, 3.0],
]
values = [10.0, 20.0, 30.0, 40.0]


def softmax(row):
    maximum = max(row)
    exps = [math.exp(x - maximum) for x in row]
    total = sum(exps)
    return [x / total for x in exps]


def causal_attention(score_rows, value_row):
    all_weights, outputs = [], []
    for i, row in enumerate(score_rows):
        masked = [score if j <= i else -math.inf
                  for j, score in enumerate(row)]
        weights = softmax(masked)
        output = sum(weight * value
                     for weight, value in zip(weights, value_row))
        all_weights.append(weights)
        outputs.append(output)
    return all_weights, outputs


weights, outputs = causal_attention(scores, values)
for i, (row, output) in enumerate(zip(weights, outputs), 1):
    print(f"position {i} weights:", [round(x, 4) for x in row])
    print(f"position {i} output: {output:.4f}")

unmasked_weights = softmax(scores[1])
unmasked_output = sum(w * v for w, v in zip(unmasked_weights, values))
changed_values = [10.0, 20.0, 300.0, 400.0]
_, changed_outputs = causal_attention(scores, changed_values)
changed_unmasked = sum(w * v for w, v in zip(unmasked_weights, changed_values))
print("position 2 unmasked output:", round(unmasked_output, 4))
print("position 2 causal after future change:", round(changed_outputs[1], 4))
print("position 2 unmasked after future change:", round(changed_unmasked, 4))
```

실행 출력은 다음과 같다.

```text
position 1 weights: [1.0, 0.0, 0.0, 0.0]
position 1 output: 10.0000
position 2 weights: [0.2689, 0.7311, 0.0, 0.0]
position 2 output: 17.3106
position 3 weights: [0.09, 0.2447, 0.6652, 0.0]
position 3 output: 25.7521
position 4 weights: [0.0321, 0.0871, 0.2369, 0.6439]
position 4 output: 34.9265
position 2 unmasked output: 19.1438
position 2 causal after future change: 17.3106
position 2 unmasked after future change: 54.2139
```

## 5. 결과 해석: 행마다 볼 수 있는 범위가 한 칸씩 넓어진다

첫 번째 행은 자신만 보므로 가중치가 `[1, 0, 0, 0]`이다. 행이 내려갈 때마다 허용되는 키가 하나씩 늘고, 마지막 행은 이미 모든 위치가 현재 또는 과거이므로 아무 칸도 가리지 않는다. 같은 점수 행렬을 병렬로 계산하면서도 위치마다 다른 정보 범위를 지키는 구조다.

인과 마스크는 미래 값의 **기여를 0으로 만드는 규칙**이지, 미래 토큰의 존재를 학습 데이터에서 지우는 규칙은 아니다. 학습 때는 목표 시퀀스를 한 칸 옮겨 입력하고 모든 위치의 손실을 함께 계산할 수 있다. 다만 각 위치의 표현은 마스크 덕분에 정답 쪽 미래 표현을 참조하지 못한다.

PyTorch의 `scaled_dot_product_attention`에서는 `is_causal=True`로 하삼각형 제약을 요청할 수 있다. 같은 함수의 불리언 `attn_mask`는 `True`인 칸이 계산에 참여한다. 반면 다른 어텐션 API는 불리언 의미가 반대일 수 있으므로 함수 문서를 확인해야 한다. 이번 순수 Python 코드는 라이브러리 규약보다 수학적 원리를 분리해 보여 준다.

## 6. 직접 바꿔 보는 연습

첫째, `scores[2]`의 마지막 점수를 100으로 바꿔도 세 번째 위치 출력이 변하지 않는지 확인한다. 둘째, 조건 `j <= i`를 `j < i`로 바꿔 자기 위치까지 가리면 첫 행의 소프트맥스를 계산할 수 없는 이유를 살펴본다. 셋째, 값 목록을 2차원 벡터 네 개로 바꾸고 각 좌표의 가중합을 계산해 본다.

[멀티헤드 어텐션은 같은 입력을 여러 표현 공간에서 나눠 보는 계산]({{ '/posts/deep-learning-multi-head-attention-positional-encoding/' | relative_url }})이었다. 각 헤드에 같은 인과 제약을 적용하되, 헤드마다 점수와 가중치는 다르게 나오는 예제로 확장해 보자.

## 핵심 요약

- 인과 마스크는 현재 위치보다 뒤인 어텐션 점수에 $-\infty$를 더한다.
- 소프트맥스를 지나면 미래 위치의 가중치는 0이 되고, 허용된 가중치의 합은 1이 된다.
- 각 위치는 자기 자신과 이전 위치만 보므로 미래 값이 바뀌어도 현재 출력은 변하지 않는다.
- 전체 점수 행렬은 병렬로 계산하면서 아래 삼각형의 정보 흐름만 허용할 수 있다.
- 패딩 마스크와 인과 마스크는 가리는 대상과 목적이 다르다.

## 다음 글 예고

다음 글인 [크로스 어텐션이 인코더 출력을 읽는 원리와 실습]({{ '/posts/deep-learning-transformer-cross-attention/' | relative_url }})에서는 Transformer 디코더의 마스크드 셀프 어텐션 뒤에 인코더 출력과 연결되는 크로스 어텐션을 붙이고, 쿼리·키·값이 어느 쪽에서 오는지 계산한다.

## 참고 자료

1. [Vaswani 외, Attention Is All You Need](https://arxiv.org/abs/1706.03762) — 디코더가 이후 위치를 보지 못하도록 소프트맥스 입력의 금지된 연결을 $-\infty$로 가리는 원 논문.
2. [Dive into Deep Learning, Attention Scoring and Masking](https://d2l.ai/chapter_attention-mechanisms-and-transformers/attention-scoring-functions.html) — 유효 길이와 마스킹된 소프트맥스 계산을 설명하는 공개 교과서.
3. [PyTorch, scaled_dot_product_attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) — `is_causal`과 불리언·실수형 어텐션 마스크 규약을 확인한 공식 문서.
