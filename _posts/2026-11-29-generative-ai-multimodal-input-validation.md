---
title: "생성형 AI 멀티모달 입문: 텍스트와 이미지 입력 함께 검증하기"
date: 2026-11-29 15:00:00 +0900
categories: [학습과 모델링, 지능형 시스템]
tags: [생성형-AI, 멀티모달, 이미지-입력, 패치, Python]
description: "텍스트와 이미지가 한 요청에 들어가는 멀티모달 입력 구조를 배웁니다. 96×64 이미지를 패치 6개로 나누고 입력 오류를 찾는 순수 Python 실습을 실행합니다."
reading_time: 10
series: "처음 시작하는 생성형 AI"
level: "입문"
math: true
---

> **이번 글의 목표:** 텍스트와 이미지가 서로 다른 입력 단위로 들어오는 이유를 이해하고, 모델 호출 전에 형식·크기·질문을 검증하는 입력 계약을 만든다.

먼저 결과부터 보자. 96×64 픽셀 PNG를 32×32 패치로 덮으면 가로 3칸, 세로 2칸이므로 이미지 입력 단위는 `6 patches`다. 같은 검사기에 SVG를 넣으면 `지원하지 않는 형식: SVG`, 질문을 비우면 `질문이 비어 있음`으로 호출 전에 멈춘다. **멀티모달 입력은 파일을 첨부하는 기능이 아니라, 서로 다른 자료형과 질문을 하나의 검증 가능한 요청으로 묶는 과정**이다.

앞 글에서 [프롬프트·RAG·파인튜닝의 선택 기준]({{ '/posts/generative-ai-finetuning-decision-guide/' | relative_url }})을 나눴다. 이번에는 모델을 바꾸지 않고 한 요청에 이미지 근거를 추가하는 경우를 다룬다.

## 1. 직관: 한 요청 안에 서로 다른 입력 부품이 있다

텍스트 모델은 문장을 토큰으로 바꿔 계산한다. 이미지는 글자가 아니므로 그대로 같은 토큰화 규칙을 쓸 수 없다. 대표적인 비전 Transformer는 이미지를 작은 격자 조각인 **패치**로 나누고 각 패치를 벡터로 바꾼다. 텍스트 토큰과 이미지 패치 벡터는 출발점이 다르지만, 모델이 비교할 수 있는 표현으로 변환된 뒤 질문에 필요한 관계를 계산한다.

이 설명은 일반적인 구조의 직관이다. 공개 API가 특정 모델 내부에서 항상 같은 방식으로 두 입력을 결합한다는 뜻은 아니다. 2026년 11월 29일 확인한 OpenAI Responses API는 한 사용자 메시지의 `content`에 `input_text`와 `input_image`를 함께 넣는다. 이미지 입력은 URL, Base64 데이터, 업로드한 파일 ID로 전달할 수 있고, 현재 공식 안내의 지원 형식은 PNG·JPEG·WEBP·비애니메이션 GIF다.

<figure class="study-figure">
  <img src="{{ '/assets/images/generative-ai/multimodal-input-validation-flow.svg' | relative_url }}" alt="텍스트 질문은 텍스트 토큰으로, 96 곱하기 64 픽셀 이미지는 32 곱하기 32 패치 여섯 개로 나뉜다. 두 입력 부품은 하나의 요청으로 묶이기 전에 파일 형식, 크기, 질문 유무를 검사하고, 검증을 통과한 요청만 멀티모달 모델로 전달된다.">
  <figcaption>그림 1. 텍스트와 이미지는 서로 다른 단위로 준비되지만 하나의 입력 계약으로 함께 검증한다.</figcaption>
</figure>

이미지의 지역 패턴이 어떻게 숫자로 계산되는지 먼저 보고 싶다면 [CNN 합성곱과 특징 맵 손계산]({{ '/posts/deep-learning-cnn-convolution-feature-map/' | relative_url }})이 도움이 된다. CNN은 필터를 이동시키고, 여기서 다루는 패치 방식은 이미지를 일정한 격자 단위로 묶는다는 차이가 있다.

## 2. 기호와 수식: 이미지 크기가 패치 수를 정한다

이미지 너비를 $W$, 높이를 $H$, 정사각형 패치 한 변을 $P$라 하자. 가장자리의 남는 픽셀까지 덮으려면 올림을 사용한다.

$$
N_{image}=\left\lceil\frac{W}{P}\right\rceil
\left\lceil\frac{H}{P}\right\rceil
$$

$W=96$, $H=64$, $P=32$이면 $N_{image}=\lceil3\rceil\times\lceil2\rceil=6$이다. 너비가 97로 한 픽셀만 늘면 가로 패치가 4개가 되어 총 8개가 된다. 따라서 해상도가 커지면 입력 단위와 계산량도 늘 수 있다.

OpenAI 공식 문서도 일부 모델의 이미지 입력 비용을 32×32 패치 수로 계산한다. 다만 모델과 `detail` 설정에 따라 리사이즈 규칙, 패치 예산, 토큰 배수가 달라진다. 위 식은 작은 손계산의 핵심이며 실제 비용은 호출 시점의 해당 모델 표를 다시 확인해야 한다.

## 3. 작은 손계산: 정상 입력과 오류 입력을 분리한다

입력 계약을 세 칸으로 단순화하자. 첫째, 형식 $F$가 허용 목록에 있어야 한다. 둘째, 너비와 높이 $W,H$가 모두 양수여야 한다. 셋째, 이미지에서 무엇을 확인할지 묻는 질문 $Q$가 비어 있지 않아야 한다.

정상 입력 `chart.png`, 96×64, 질문 있음은 세 조건을 통과하고 패치 6개를 얻는다. `diagram.svg`는 이 예제의 허용 형식에 없으므로 실패한다. PNG라도 질문이 공백이면 이미지 전체를 막연히 설명하게 두지 않고 실패시킨다. 모델의 답을 평가하기 전에 **요청 자체가 재현 가능한지** 먼저 확인하는 셈이다.

## 4. 실행 가능한 Python 실습

아래 코드는 외부 패키지나 API를 사용하지 않는다. 공개 API의 응답을 흉내 내지 않고, 호출 전에 우리가 확인할 수 있는 메타데이터만 검사한다.

```python
from math import ceil

ALLOWED = {"PNG", "JPEG", "WEBP", "GIF"}
PATCH = 32

cases = [
    {"name": "정상 입력", "format": "PNG", "width": 96, "height": 64,
     "question": "막대의 개수와 최고값을 알려 주세요."},
    {"name": "형식 오류", "format": "SVG", "width": 96, "height": 64,
     "question": "도형의 개수를 알려 주세요."},
    {"name": "질문 누락", "format": "PNG", "width": 96, "height": 64,
     "question": "   "},
]

def validate(case):
    if case["format"] not in ALLOWED:
        return f'지원하지 않는 형식: {case["format"]}'
    if case["width"] <= 0 or case["height"] <= 0:
        return "이미지 크기가 올바르지 않음"
    if not case["question"].strip():
        return "질문이 비어 있음"
    patches = ceil(case["width"] / PATCH) * ceil(case["height"] / PATCH)
    return f"{patches} patches, 검증 통과"

for case in cases:
    print(f'{case["name"]}: {validate(case)}')
```

실행 출력은 다음과 같다.

```text
정상 입력: 6 patches, 검증 통과
형식 오류: 지원하지 않는 형식: SVG
질문 누락: 질문이 비어 있음
```

## 5. 결과 해석: 입력 검증과 답변 검증은 다르다

`검증 통과`는 이미지 내용이 정확히 이해됐다는 뜻이 아니다. 파일을 읽을 수 있고 질문이 명확하다는 **입력 단계의 통과**다. 작은 글자, 회전된 이미지, 가려진 물체, 정확한 위치 판독은 여전히 실패할 수 있다. 공식 문서도 작은 글자 인식이나 좌표처럼 세부 정보가 필요한 작업에서는 지원 모델의 더 높은 `detail` 설정과 크기 제한을 함께 확인하라고 안내한다.

답변 단계에는 별도 기준이 필요하다. 예를 들어 차트 질문이라면 `bar_count`는 정수, `max_value`는 숫자처럼 출력 계약을 정한다. [JSON 스키마로 구조화 출력을 검증한 방법]({{ '/posts/generative-ai-structured-output-json-schema/' | relative_url }})을 이어 적용하면 이미지 이해 결과도 필드 누락과 자료형 오류를 분리해 검사할 수 있다. 이미지 정답을 알고 있는 작은 평가 세트를 만들어 값까지 비교해야 정확도를 말할 수 있다.

입력 순서도 문맥이다. 이미지 여러 장을 보낼 때는 “첫 번째 이미지와 두 번째 이미지를 비교하라”처럼 대상과 작업을 함께 적는다. 파일명만 믿지 말고 요청 안에서 대상을 가리켜야 한다. 질문마다 필요한 이미지가 무엇인지 명시하면, 관련 없는 그림을 근거로 섞는 오류도 평가하기 쉬워진다. 개인정보나 불필요한 배경이 들어 있다면 호출 전에 자르거나 가리고, 원본 크기와 전처리 기록을 남겨 재현 가능하게 만든다.

## 6. 직접 바꿔 보는 연습

1. 정상 입력의 너비를 97로 바꾸고 패치 수가 6에서 8로 늘어나는지 확인한다.
2. 너비가 0인 사례를 추가해 크기 오류가 형식 검사 다음에 잡히는지 확인한다.
3. 허용 목록에서 `GIF`를 빼고 정책 변경이 결과에 어떻게 반영되는지 살펴본다.
4. `expected_fields = ["bar_count", "max_value"]`를 추가해 질문에 두 항목이 모두 명시됐는지 검사한다.

## 핵심 요약

- 멀티모달 입력은 텍스트와 이미지를 각각 알맞은 단위로 바꿔 한 요청에서 관계를 계산하게 한다.
- 패치 방식에서는 이미지 크기와 패치 크기가 입력 단위 수를 정하며, 가장자리를 덮기 위해 올림을 쓴다.
- 모델 호출 전에는 파일 형식·크기·질문을 검사하고, 호출 후에는 출력 구조와 실제 정답을 별도로 검증한다.
- API의 지원 형식, 크기 제한, `detail` 값은 바뀔 수 있으므로 사용하는 모델의 최신 공식 문서를 확인한다.

## 다음 글 예고

다음 글인 [멀티모달 출력 평가: 필드 정확도와 전체 통과율 계산]({{ '/posts/generative-ai-multimodal-output-evaluation/' | relative_url }})에서는 이미지 질문의 정답표를 만들고 두 지표의 분모와 통과 조건을 나눠 계산한다.

## 참고 자료

1. OpenAI, [Responses API overview](https://developers.openai.com/api/reference/responses/overview) — 텍스트·이미지 입력을 받는 현재 Responses API 개요(2026-11-29 확인).
2. OpenAI, [Images and vision](https://developers.openai.com/api/docs/guides/images-vision) — 이미지 전달 방식, 지원 형식, `detail`, 패치 계산 규칙(2026-11-29 확인).
3. Alexey Dosovitskiy et al., [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) — 이미지를 패치 시퀀스로 바꿔 Transformer에 넣는 Vision Transformer 원 논문.
