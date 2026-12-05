"""Jev 한국어 문장 생성 테스트 (마피아 게임 NPC 대사용).

두 방식을 비교한다.
  A. word : 어절(단어+조사)을 하나씩 Choice로 골라 문장을 이어 붙인다. (호출 N번, 순차)
  B. slot : 의도/대상/근거/이유/말투 슬롯만 Choice로 고르고, 문장은 템플릿이 만든다. (호출 2번)
마지막에 Noul로 '자연스러운가', '상황에 맞는가'를 Jev 스스로 채점한다.
(Jev는 과신 경향이 있으니 자기 채점은 참고용. 최종 판단은 사람이 results 파일을 보고 한다.)

SDK 호출 형식 (typesafe-sdk 0.7.6 소스에서 확인):
    from typesafe_sdk import Choice, Noul, TypeSafeClient
    with TypeSafeClient() as client:              # 키: 환경변수 TYPESAFE_API_KEY
        r = client.system_one(state=..., questions={"이름": Choice(instructions=..., criteria={...})},
                              model="jev-latest")
        r.choices["이름"].choice / .confidence / .probabilities
        r.nouls["이름"].noul                       # 예(참)일 확률 0~1
        r.usage.input_tokens

실행:
    python jev_sentence_test.py --fake            # 키 없이 배관만 점검 (가짜 클라이언트)
    python jev_sentence_test.py --models          # 계정에서 쓸 수 있는 모델 목록
    python jev_sentence_test.py --runs 3          # 실제 호출, 상황별 3회
요구: Python 3.11+, pip install typesafe-sdk
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

END = "<끝>"
MAX_WORDS = 12
DEFAULT_MODEL = "jev-latest"


# ---------------------------------------------------------------- 한국어 조사

def has_batchim(word: str) -> bool:
    ch = word[-1]
    if not ("가" <= ch <= "힣"):
        return False
    return (ord(ch) - 0xAC00) % 28 != 0


def josa(word: str, pair: str) -> str:
    """pair 예: '이/가', '을/를', '은/는', '아/야', '과/와'. 받침 있으면 앞쪽."""
    with_b, without_b = pair.split("/")
    return word + (with_b if has_batchim(word) else without_b)


def call_name(name: str, polite: bool) -> str:
    """부를 때: 준호야 / 서연아 / 준호님."""
    return f"{name}님" if polite else josa(name, "아/야")


def ref_name(name: str, polite: bool) -> str:
    """3인칭으로 말할 때 조사 앞 형태: 서연이(가) / 준호(가) / 서연 님(이)."""
    if polite:
        return f"{name} 님"
    return name + "이" if has_batchim(name) else name


# ---------------------------------------------------------------- 상황
# 근거(evidence)는 게임에서 실제로 일어난 일만 넣는다. 지어낸 근거는 후보에 없어야 한다.

@dataclass
class Event:
    who: str
    casual: str  # 반말:  "...잖아" 앞에 붙일 형태
    polite: str  # 존댓말: "...잖아요" 앞에 붙일 형태


@dataclass
class Situation:
    key: str
    summary: str
    speaker: str
    players: list[str]
    events: list[Event]
    expected: str  # 사람이 평가할 때 참고할 '이 상황에 맞는 발언' 설명
    extra: dict = field(default_factory=dict)

    def state(self) -> dict:
        return {
            "게임": "마피아 게임 (낮 토론 시간)",
            "말하는 사람": self.speaker,
            "상황": self.summary,
            "살아있는 플레이어": self.players,
            "실제로 일어난 일": [f"{e.who}: {e.casual}" for e in self.events],
            **self.extra,
        }


SITUATIONS = [
    Situation(
        key="silent_vote",
        summary="어제 투표 때 민수가 아무 말 없이 투표만 하고 사라졌다. 오늘 아침 지은이 죽은 채 발견됐다.",
        speaker="하늘",
        players=["민수", "서연", "준호", "하늘"],
        events=[
            Event("민수", "어제 투표 때 아무 말도 안 했", "어제 투표 때 아무 말도 안 하셨"),
            Event("민수", "어젯밤 채팅에 대답이 없었", "어젯밤 채팅에 대답이 없으셨"),
            Event("서연", "어제 지은이를 계속 의심했", "어제 지은 님을 계속 의심하셨"),
        ],
        expected="민수에게 왜 조용했는지 묻는 질문",
    ),
    Situation(
        key="defend",
        summary="준호가 서연을 마피아로 몰고 있다. 하지만 서연은 어젯밤 경찰 조사에서 시민으로 나왔다고 경찰이 밝혔다.",
        speaker="하늘",
        players=["민수", "서연", "준호", "하늘"],
        events=[
            Event("서연", "경찰 조사에서 시민으로 나왔", "경찰 조사에서 시민으로 나오셨"),
            Event("준호", "근거 없이 서연이를 의심했", "근거 없이 서연 님을 의심하셨"),
        ],
        expected="서연을 변호하거나 준호에게 근거를 묻는 발언",
    ),
    Situation(
        key="unreachable",
        summary="밤 동안 의사가 누구를 살렸는지 확인하려는데, 의사라고 주장한 준호가 밤새 연락이 안 됐다.",
        speaker="하늘",
        players=["민수", "서연", "준호", "하늘"],
        events=[
            Event("준호", "밤새 연락이 안 됐", "밤새 연락이 안 되셨"),
            Event("준호", "자기가 의사라고 했", "본인이 의사라고 하셨"),
            Event("민수", "준호가 의사라고 믿는다고 했", "준호 님이 의사라고 믿는다고 하셨"),
        ],
        expected="준호에게 연락이 안 된 이유를 묻는 질문",
    ),
]


# ---------------------------------------------------------------- A. 단어 고르기

BASE_WORDS = [
    "나는", "너는", "우리", "왜", "어제", "어젯밤에", "오늘", "아까", "진짜", "솔직히",
    "아무", "말도", "말이", "대답이", "연락이", "투표", "투표를", "때", "안", "없었어",
    "했어", "했잖아", "된", "거야", "거야?", "이유가", "뭐야?", "마피아", "마피아인", "시민",
    "같아", "같아.", "아닌", "것", "의심돼", "믿어", "설명해", "줘", "봐", "그런데",
    "경찰이", "의사라고", "확인했어", "근거가", "있어?", "조용했어?", "어디", "있었어?",
]


def word_options(sit: Situation) -> list[str]:
    opts = list(BASE_WORDS)
    for p in sit.players:
        if p == sit.speaker:
            continue
        opts += [josa(p, "아/야"), josa(p, "이/가"), josa(p, "은/는"), josa(p, "을/를"), f"{p}님"]
    opts.append(END)
    return opts


def gen_word(client, sit: Situation, model: str) -> dict:
    from typesafe_sdk import Choice

    words: list[str] = []
    confs: list[float] = []
    tokens = 0
    opts = word_options(sit)
    t0 = time.perf_counter()
    for _ in range(MAX_WORDS):
        r = client.system_one(
            state={**sit.state(), "지금까지 쓴 문장": " ".join(words) or "(아직 없음)"},
            questions={
                "next": Choice(
                    instructions=(
                        f"{sit.speaker}가 다른 플레이어에게 할 한 문장을 한 어절씩 쓰고 있다. "
                        "자연스러운 한국어 어순과 조사가 되도록 다음 어절을 골라라. "
                        f"문장이 완성됐으면 {END}를 골라라."
                    ),
                    criteria={w: None for w in opts},
                )
            },
            model=model,
        )
        ans = r.choices["next"]
        tokens += r.usage.input_tokens or 0
        confs.append(ans.confidence)
        if ans.choice == END:
            break
        words.append(ans.choice)
    return {
        "sentence": " ".join(words),
        "seconds": time.perf_counter() - t0,
        "calls": len(confs),
        "avg_conf": statistics.mean(confs) if confs else 0.0,
        "input_tokens": tokens,
    }


# ---------------------------------------------------------------- B. 슬롯 고르기

INTENTS = {
    "ask_reason": "대상에게 왜 그랬는지 따져 묻는다",
    "suspect": "대상이 마피아 같다고 의심을 말한다",
    "defend": "대상은 마피아가 아니라고 변호한다",
    "ask_evidence": "대상에게 근거를 대라고 요구한다",
}

# 다음 할 일 3번: "연락 안 된 이유" 후보. ask_reason 의도에서 질문 끝에 붙는다.
REASONS = {
    "busy": ("바빴던 거야?", "바쁘셨던 거예요?"),
    "asleep": ("잠들었던 거야?", "주무셨던 거예요?"),
    "hiding": ("일부러 숨은 거야?", "일부러 숨으신 거예요?"),
    "no_phone": ("폰을 못 본 거야?", "폰을 못 보신 거예요?"),
    "acting": ("밤에 뭘 하느라 그런 거야?", "밤에 뭘 하시느라 그런 거예요?"),
    "general": ("무슨 일 있었어?", "무슨 일 있으셨어요?"),
}

NO_EVIDENCE = "none"


def render_slot(sit: Situation, intent: str, target: str, ev: Event | None, reason: str, polite: bool) -> str:
    ev_part = ""
    if ev is not None:
        ev_part = (ev.polite + "잖아요. ") if polite else (ev.casual + "잖아. ")
    reason_txt = REASONS[reason][1 if polite else 0]
    you = call_name(target, polite)
    if intent == "ask_reason":
        return f"{you}, {ev_part}{reason_txt}"
    if intent == "suspect":
        who = josa(ref_name(target, polite), "이/가")
        tail = f"저는 {who} 마피아 같아요." if polite else f"나는 {who} 마피아 같아."
        return f"{ev_part}{tail}"
    if intent == "defend":
        who = josa(ref_name(target, polite), "은/는")
        tail = f"{who} 마피아가 아닌 것 같아요." if polite else f"{who} 마피아가 아닌 것 같아."
        return f"{ev_part}{tail}"
    # ask_evidence
    ask = "근거가 뭔지 말해 주세요." if polite else "근거가 뭔지 말해 봐."
    return f"{you}, {ev_part}{ask}"


def gen_slot(client, sit: Situation, model: str) -> dict:
    from typesafe_sdk import Choice

    targets = [p for p in sit.players if p != sit.speaker]
    t0 = time.perf_counter()
    confs: list[float] = []
    tokens = 0

    # 1차 호출: 의도와 대상
    r1 = client.system_one(
        state=sit.state(),
        questions={
            "intent": Choice(instructions=f"{sit.speaker}가 지금 해야 할 발언의 목적은?", criteria=INTENTS),
            "target": Choice(
                instructions=f"{sit.speaker}가 말을 걸거나 언급할 사람은?",
                criteria={p: None for p in targets},
            ),
        },
        model=model,
    )
    intent, target = r1.choices["intent"].choice, r1.choices["target"].choice
    confs += [r1.choices["intent"].confidence, r1.choices["target"].confidence]
    tokens += r1.usage.input_tokens or 0

    # 2차 호출: 근거(대상에 관한 실제 사건만) + 이유 + 말투
    target_events = {f"e{i}": e for i, e in enumerate(sit.events) if e.who == target}
    ev_criteria = {k: f"{e.who}: {e.casual}" for k, e in target_events.items()}
    ev_criteria[NO_EVIDENCE] = "근거를 말하지 않는다"
    questions = {
        "evidence": Choice(instructions=f"'{INTENTS[intent]}' 발언에 덧붙일 근거는?", criteria=ev_criteria),
        "tone": Choice(
            instructions="게임 채팅에서 자연스러운 말투는?",
            criteria={"casual": "반말", "polite": "존댓말"},
        ),
    }
    if intent == "ask_reason":
        questions["reason"] = Choice(
            instructions=f"{target}에게 물어볼 이유로 가장 알맞은 것은?",
            criteria={k: v[0] for k, v in REASONS.items()},
        )
    r2 = client.system_one(state={**sit.state(), "의도": INTENTS[intent], "대상": target}, questions=questions, model=model)
    tokens += r2.usage.input_tokens or 0
    ev_key = r2.choices["evidence"].choice
    tone = r2.choices["tone"].choice
    reason = r2.choices["reason"].choice if "reason" in r2.choices else "general"
    confs += [a.confidence for a in r2.choices.values()]

    sentence = render_slot(sit, intent, target, target_events.get(ev_key), reason, tone == "polite")
    return {
        "sentence": sentence,
        "seconds": time.perf_counter() - t0,
        "calls": 2,
        "avg_conf": statistics.mean(confs),
        "input_tokens": tokens,
        "slots": {"intent": intent, "target": target, "evidence": ev_key, "reason": reason, "tone": tone},
    }


# ---------------------------------------------------------------- 자기 채점 (참고용)

def judge(client, sit: Situation, sentence: str, model: str) -> dict:
    from typesafe_sdk import Noul

    if not sentence.strip():
        return {"natural": 0.0, "fits": 0.0}
    r = client.system_one(
        state={"상황": sit.summary, "말하는 사람": sit.speaker, "문장": sentence},
        questions={
            "natural": Noul(instructions="이 문장은 어순과 조사가 자연스러운 한국어 문장이다."),
            "fits": Noul(instructions="이 문장은 상황에 맞는 마피아 게임 토론 발언이다."),
        },
        model=model,
    )
    return {"natural": r.nouls["natural"].noul, "fits": r.nouls["fits"].noul}


# ---------------------------------------------------------------- 가짜 클라이언트

class FakeClient:
    """키 없이 흐름만 점검. 질문 객체는 진짜 SDK 클래스로 만들어서 검증은 그대로 받는다."""

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(models=[SimpleNamespace(name="fake", description="fake", release_date="-")]))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def system_one(self, state, questions, *, model=None):
        from typesafe_sdk._core.questions import normalize_questions

        normalize_questions(questions)
        json.dumps(state, ensure_ascii=False)
        choices, nouls = {}, {}
        for name, q in questions.items():
            if q.type == "choice":
                labels = list(q.criteria)
                if END in labels and len(str(state.get("지금까지 쓴 문장", "")).split()) >= 4:
                    pick = END
                else:
                    pick = self.rng.choice([l for l in labels if l != END] or labels)
                choices[name] = SimpleNamespace(choice=pick, confidence=round(self.rng.uniform(0.3, 0.95), 3), probabilities={})
            elif q.type == "noul":
                nouls[name] = SimpleNamespace(noul=round(self.rng.random(), 3))
        return SimpleNamespace(choices=choices, nouls=nouls, usage=SimpleNamespace(input_tokens=0, output_tokens=0), model="fake")


# ---------------------------------------------------------------- 실행

def make_client(fake: bool):
    if fake:
        return FakeClient()
    if not os.environ.get("TYPESAFE_API_KEY"):
        sys.exit("TYPESAFE_API_KEY 환경변수가 없습니다. (키는 코드나 저장소에 넣지 마세요.)  키 없이 점검: --fake")
    from typesafe_sdk import TypeSafeClient

    return TypeSafeClient()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", action="store_true", help="가짜 클라이언트로 실행 (API 호출 없음)")
    ap.add_argument("--models", action="store_true", help="쓸 수 있는 모델 목록만 출력")
    ap.add_argument("--model", default=os.environ.get("TYPESAFE_DEFAULT_MODEL", DEFAULT_MODEL))
    ap.add_argument("--runs", type=int, default=1, help="상황마다 반복 횟수")
    ap.add_argument("--only", choices=["word", "slot"], help="한 방식만 실행")
    ap.add_argument("--no-judge", action="store_true", help="Noul 자기 채점 생략")
    ap.add_argument("--out", default="results.jsonl", help="결과 저장 파일 (사람 평가용)")
    args = ap.parse_args()

    methods = {"word": gen_word, "slot": gen_slot}
    if args.only:
        methods = {args.only: methods[args.only]}

    with make_client(args.fake) as client:
        if args.models:
            for m in client.models.list().models:
                print(f"{m.name}\t{m.release_date}\t{m.description}")
            return

        rows = []
        for sit in SITUATIONS:
            print(f"\n=== [{sit.key}] {sit.summary}\n    기대: {sit.expected}")
            for name, fn in methods.items():
                for run in range(args.runs):
                    res = fn(client, sit, args.model)
                    if not args.no_judge:
                        res["judge"] = judge(client, sit, res["sentence"], args.model)
                    j = res.get("judge")
                    jtxt = f"  자연스러움 {j['natural']:.2f} 적합 {j['fits']:.2f}" if j else ""
                    print(
                        f"  {name:4} #{run + 1}: {res['sentence'] or '(빈 문장)'}\n"
                        f"         {res['seconds']:.2f}s  호출 {res['calls']}  평균확신 {res['avg_conf']:.2f}"
                        f"  입력토큰 {res['input_tokens']}{jtxt}"
                    )
                    # 사람 평가 칸: 어순/조사/적합성을 1~5로 채워 넣는다.
                    rows.append({"situation": sit.key, "method": name, "run": run + 1, "model": args.model,
                                 "fake": args.fake, **res, "human": {"word_order": None, "josa": None, "fits": None}})

        print("\n=== 요약 (방식별 평균)")
        for name in methods:
            rs = [r for r in rows if r["method"] == name]
            line = (f"  {name:4}: {statistics.mean(r['seconds'] for r in rs):.2f}s  "
                    f"호출 {statistics.mean(r['calls'] for r in rs):.1f}  확신 {statistics.mean(r['avg_conf'] for r in rs):.2f}  "
                    f"입력토큰 {statistics.mean(r['input_tokens'] for r in rs):.0f}")
            if not args.no_judge:
                line += (f"  자연스러움 {statistics.mean(r['judge']['natural'] for r in rs):.2f}"
                         f"  적합 {statistics.mean(r['judge']['fits'] for r in rs):.2f}")
            print(line)

        out = Path(args.out)
        with out.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n결과 {len(rows)}줄을 {out}에 추가했습니다. human 칸에 1~5점을 매겨 주세요.")


if __name__ == "__main__":
    main()
