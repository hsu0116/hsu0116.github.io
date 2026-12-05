# Jev 한국어 문장 생성 테스트

마피아 게임 NPC 대사에 TypeSafe AI의 Jev를 쓸 수 있는지 확인하는 테스트입니다.

## 실행

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install typesafe-sdk                # Python 3.11 이상 (3.10 안 됨)
export TYPESAFE_API_KEY=...             # 키는 코드나 저장소에 넣지 않기

python jev_sentence_test.py --fake      # 키 없이 흐름만 점검
python jev_sentence_test.py --models    # 쓸 수 있는 모델 확인 (기본값: jev-latest)
python jev_sentence_test.py --runs 3    # 실제 테스트
```

결과는 `results.jsonl`에 쌓입니다. `human` 칸에 어순, 조사, 적합성을 1~5점으로 매기세요.
Jev의 자체 채점(Noul)은 과신 경향이 있어 참고만 합니다.

## 비교하는 두 방식

| 방식 | 하는 일 | 호출 수 |
|---|---|---|
| word | 어절 약 70개 중에서 다음 어절을 한 번에 하나씩 고름 | 최대 12번, 순차 |
| slot | 의도, 대상, 근거, 이유, 말투만 고르고 문장은 템플릿이 만듦 | 2번 |

- 근거 후보에는 상황의 `events`, 즉 게임에서 실제로 일어난 일만 들어갑니다. 대상과 관련된 사건만 후보로 줍니다.
- "연락 안 된 이유" 후보는 `REASONS`에 있습니다. 바빴음, 잠들었음, 숨었음, 폰 못 봄 등입니다.

## SDK 호출 형식 (typesafe-sdk 0.7.6 소스에서 확인)

```python
from typesafe_sdk import Choice, Noul, TypeSafeClient
with TypeSafeClient() as client:
    r = client.system_one(
        state={...},                                     # 문자열, dict, 리스트 가능
        questions={"이름": Choice(instructions="...", criteria={"라벨": "설명" or None})},
        model="jev-latest",
    )
    r.choices["이름"].choice, .confidence, .probabilities
    r.nouls["이름"].noul                                  # 예(참)일 확률
    r.usage.input_tokens
```

- 한 번 호출할 때 질문 여러 개를 함께 보낼 수 있습니다. slot 방식이 이 기능을 씁니다.
- 기본 엔드포인트는 `https://api.typesafe.ai/v1/systemone`, 기본 타임아웃은 10초입니다.
