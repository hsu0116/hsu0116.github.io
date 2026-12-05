# Jev 한국어 NPC 대사 테스트

마피아 게임 NPC 대사에 TypeSafe AI의 Jev를 쓸 수 있는지 확인하는 테스트입니다.

## 실행

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install typesafe-sdk==0.7.6        # Python 3.11 이상 (3.10 안 됨)
export TYPESAFE_API_KEY=...            # 키는 코드나 저장소에 넣지 않기

python jev_sentence_test.py --fake               # 키 없이 흐름 점검
python jev_sentence_test.py --models             # 쓸 수 있는 모델: jev-latest, jev-preview
python jev_sentence_test.py --runs 3             # 최고 확률 선택, Jev와 규칙 비교
python jev_sentence_test.py --runs 5 --sample    # 확률대로 뽑아 대사 다양성 확인
```

결과는 `results.jsonl`에 쌓이고, 이 파일은 저장소에 올라가지 않습니다.

## 구조

Jev는 무엇을 할지만 고르고, 문장은 템플릿이 만듭니다. 문법은 템플릿이 책임집니다.

1. **1차 호출:** 의도와 사람을 한 덩어리로 고릅니다. 예: `ask_reason:민수`는 "민수에게 왜 그랬는지 따진다"입니다. 의도는 ask_reason(따져 묻기), suspect(의심), defend(변호), ask_evidence(근거 요구) 네 가지입니다.
2. **2차 호출:** 그 사람, 그 의도에 맞는 실제 사건만 근거 후보로 줍니다. ask_reason이면 근거와 질문을 한 덩어리로 고릅니다. 예: 연락 안 됨 + "폰을 못 본 거야?"
3. **템플릿:** 받침에 맞는 조사(이/가, 은/는, 아/야)와 반말/존댓말을 처리합니다.

- 근거 후보에는 게임에서 실제로 일어난 일만 넣습니다. 지어낸 근거는 후보에 없습니다.
- 비교용 `rule` 방식은 API를 쓰지 않습니다. 게임 엔진이 아는 사건만 보고 우선순위 규칙으로 고릅니다. 채팅에서만 드러난 일은 모릅니다.
- 상황마다 정답으로 칠 (의도, 사람) 조합을 정해 두고 자동 채점합니다.

## 결과 (2026-12-05, jev-latest)

| | 단어 방식 (삭제됨) | Jev, 최고 확률 | Jev, 확률 0.2 이상에서 뽑기 | 규칙 |
|---|---|---|---|---|
| 정답 | 0/9 (같은 어절 반복) | 9/12 | 14/20 | 9/12 |
| 서로 다른 문장 | - | 4 | 11 | 4 |
| 문장 하나 만드는 시간 | 1.76초 | 0.3초 | 0.3초 | 0초 |
| 입력 토큰 | 약 12,000 | 약 1,500 | 약 1,500 | 0 |

상황별 결과:
- **silent_vote, defend:** Jev와 규칙 모두 정답입니다.
- **flip_flop:** 말 바꾼 사실이 채팅에만 있는 상황입니다. Jev는 한국어 채팅의 모순을 읽고 준호를 추궁했고, 규칙은 못 했습니다. Jev가 쓸모 있다는 가장 중요한 신호입니다.
- **unreachable:** Jev는 계속 "민수에게 준호를 믿는 근거를 대라"를 골랐습니다(확률 약 0.55). 핵심인 "준호 연락 안 됨"을 무시했습니다. 아주 틀린 수는 아니지만 기대와 다릅니다.
- **확률대로 뽑기:** 바닥값 없이 뽑으면 13/20이었고, 확률 0.1짜리 엉뚱한 선택이 섞였습니다. 그래서 0.2 미만은 뽑지 않고, 근거는 항상 최고 확률을 쓰게 했습니다.
- **Jev 자체 채점(Noul):** 딱 맞는 문장에 0.15를 주는 등 믿기 어려워 `--judge`를 줄 때만 합니다.
- **확신도:** 0.4~0.75였고, 과신 경향은 보이지 않았습니다.

## 결론과 다음 할 일

- **추천 구조:** 게임 기록처럼 구조화된 정보는 규칙으로 충분합니다. Jev는 **채팅처럼 자유로운 글을 읽고 판단할 때** 값어치가 있습니다.
  - 한 가지 방법은 규칙으로 먼저 고르고, 채팅이 있을 때만 Jev에게 묻는 것입니다.
  - 다른 방법은 Jev의 보기에 규칙이 고른 것을 함께 주는 것입니다.
- **unreachable 개선:** 상황 설명에서 핵심 사건을 강조하는 지시문을 시험합니다. 예: "가장 최근, 가장 중요한 사건에 반응하라"
- **상황 추가:** 상황을 10개 이상으로 늘립니다. 특히 채팅 기반 상황과 NPC가 마피아라서 속여야 하는 상황이 필요합니다.
- **템플릿 확장:** 의도마다 템플릿 변형을 늘리고, NPC 성격별로 말투를 고정합니다.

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

- 한 번 호출할 때 질문 여러 개를 함께 보낼 수 있습니다. 한국어 라벨도 문제없이 동작했습니다.
- 인증 헤더는 `Authorization: Bearer <키>`입니다. 기본 엔드포인트는 `https://api.typesafe.ai/v1/systemone`, 기본 타임아웃은 10초입니다.
