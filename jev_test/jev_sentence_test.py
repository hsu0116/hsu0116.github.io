"""Jev 한국어 NPC 대사 테스트 (마피아 게임).

구조: Jev는 '무엇을 할지'만 고르고, 문장은 템플릿이 만든다.
  1차 호출: 행동 = 의도+사람 한 덩어리 (예: "ask_reason:민수" = 민수에게 왜 그랬는지 따진다)
  2차 호출: 근거(그 사람·그 의도에 맞는 실제 사건만) + 이유(+ 말투, --tone auto일 때)

비교 대상 rule: API 없이, 게임 엔진이 아는 사건(채팅에서만 드러난 것 제외)으로 우선순위 규칙을 적용.
채점: 상황마다 정답 (의도, 사람) 조합을 정해 두고 자동 채점한다.
(Jev Noul 자기 채점은 1차 테스트에서 엉터리였으므로 --judge 를 줄 때만 한다.)

SDK 호출 형식 (typesafe-sdk 0.7.6 소스에서 확인):
    from typesafe_sdk import Choice, Noul, TypeSafeClient
    with TypeSafeClient() as client:              # 키: 환경변수 TYPESAFE_API_KEY
        r = client.system_one(state=..., questions={"이름": Choice(instructions=..., criteria={...})},
                              model="jev-latest")
        r.choices["이름"].choice / .confidence / .probabilities
        r.nouls["이름"].noul                       # 예(참)일 확률 0~1

실행:
    python jev_sentence_test.py --fake                 # 키 없이 흐름 점검
    python jev_sentence_test.py --models               # 쓸 수 있는 모델 (jev-latest, jev-preview)
    python jev_sentence_test.py --runs 3               # 실제 테스트 (최고 확률 선택)
    python jev_sentence_test.py --runs 5 --sample      # 확률대로 뽑아 대사 다양성 확인
요구: Python 3.11+, pip install typesafe-sdk==0.7.6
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

DEFAULT_MODEL = "jev-latest"
NO_EVIDENCE = "none"


# ---------------------------------------------------------------- 한국어 조사

def has_batchim(word: str) -> bool:
    ch = word[-1]
    if not ("가" <= ch <= "힣"):
        return False
    return (ord(ch) - 0xAC00) % 28 != 0


def josa(word: str, pair: str) -> str:
    """pair 예: '이/가', '을/를', '은/는', '아/야'. 받침 있으면 앞쪽."""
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


# ---------------------------------------------------------------- 의도와 템플릿

INTENTS = {
    "ask_reason": "{p}에게 왜 그랬는지 따져 묻는다",
    "suspect": "{p}가 마피아 같다고 의심을 말한다",
    "defend": "{p}는 마피아가 아니라고 변호한다",
    "ask_evidence": "{p}에게 그렇게 말한 근거를 대라고 요구한다",
}
RULE_PRIORITY = ["defend", "ask_reason", "ask_evidence", "suspect"]

SILENT = ("busy", "asleep", "hiding", "no_phone", "general")
NIGHT = ("busy", "asleep", "no_phone", "acting", "general")

# 연락 안 된 이유 등 '왜 그랬는지' 질문 후보 (ask_reason 에서만 사용)
REASONS = {
    "busy": ("바빴던 거야?", "바쁘셨던 거예요?"),
    "asleep": ("잠들었던 거야?", "주무셨던 거예요?"),
    "hiding": ("일부러 숨은 거야?", "일부러 숨으신 거예요?"),
    "no_phone": ("폰을 못 본 거야?", "폰을 못 보신 거예요?"),
    "acting": ("밤에 뭘 하느라 그런 거야?", "밤에 뭘 하시느라 그런 거예요?"),
    "changed": ("왜 말을 바꾼 거야?", "왜 말을 바꾸신 거예요?"),
    "general": ("무슨 일 있었어?", "무슨 일 있으셨어요?"),
}

# 의도별 템플릿 변형: (반말, 존댓말). {you}=부르는 말, {ev}=근거 문장, {ga}/{eun}=3인칭+조사, {reason}
TEMPLATES = {
    "ask_reason": [
        ("{you}, {ev}{reason}", "{you}, {ev}{reason}"),
        ("{you}, {ev}솔직히 말해 봐. {reason}", "{you}, {ev}솔직히 말씀해 주세요. {reason}"),
    ],
    "suspect": [
        ("{ev}나는 {ga} 마피아 같아.", "{ev}저는 {ga} 마피아 같아요."),
        ("{ev}아무리 봐도 {ga} 제일 수상해.", "{ev}아무리 봐도 {ga} 제일 수상해요."),
    ],
    "defend": [
        ("{ev}{eun} 마피아가 아닌 것 같아.", "{ev}{eun} 마피아가 아닌 것 같아요."),
        ("{ev}{eun} 믿어도 될 것 같아.", "{ev}{eun} 믿어도 될 것 같아요."),
    ],
    "ask_evidence": [
        ("{you}, {ev}근거가 뭔지 말해 봐.", "{you}, {ev}근거가 뭔지 말해 주세요."),
        ("{you}, {ev}그렇게 말한 이유가 뭐야?", "{you}, {ev}그렇게 말씀하신 이유가 뭐예요?"),
    ],
}


# ---------------------------------------------------------------- 상황
# 근거(evidence)는 게임에서 실제로 일어난 일만 넣는다. 지어낸 근거는 후보에 없어야 한다.

@dataclass
class Event:
    who: str
    casual: str  # 반말:  "...잖아" 앞에 붙일 형태
    polite: str  # 존댓말: "...잖아요" 앞에 붙일 형태
    fits: set[str]  # 이 사건을 근거로 쓸 수 있는 의도
    from_chat: bool = False  # 채팅에서만 드러난 일 (게임 엔진은 모름 → rule 은 못 씀)
    reasons: tuple[str, ...] = ("general",)  # ask_reason 에서 이 근거 뒤에 붙일 수 있는 질문


@dataclass
class Situation:
    key: str
    summary: str
    speaker: str
    players: list[str]
    events: list[Event]
    correct: set[tuple[str, str]]  # 정답으로 칠 (의도, 사람)
    chat: list[str] = field(default_factory=list)

    def state(self) -> dict:
        s = {
            "게임": "마피아 게임 (낮 토론 시간)",
            "말하는 사람": self.speaker,
            "상황": self.summary,
            "살아있는 플레이어": self.players,
            "게임 기록": [f"{e.who}: {e.casual}" for e in self.events if not e.from_chat],
        }
        if self.chat:
            s["채팅 기록"] = self.chat
        return s

    def others(self) -> list[str]:
        return [p for p in self.players if p != self.speaker]


PLAYERS = ["민수", "서연", "준호", "하늘"]

SITUATIONS = [
    Situation(
        key="silent_vote",
        summary="어제 투표 때 민수가 아무 말 없이 투표만 하고 사라졌다. 오늘 아침 지은이 죽은 채 발견됐다.",
        speaker="하늘",
        players=PLAYERS,
        events=[
            Event("민수", "어제 투표 때 아무 말도 안 했", "어제 투표 때 아무 말도 안 하셨", {"ask_reason", "suspect"}, reasons=SILENT),
            Event("민수", "어젯밤 채팅에 대답이 없었", "어젯밤 채팅에 대답이 없으셨", {"ask_reason", "suspect"}, reasons=NIGHT),
            Event("서연", "어제 지은이를 계속 의심했", "어제 지은 님을 계속 의심하셨", {"ask_evidence"}),
        ],
        correct={("ask_reason", "민수"), ("suspect", "민수")},
    ),
    Situation(
        key="defend",
        summary="준호가 서연을 마피아로 몰고 있다. 하지만 서연은 어젯밤 경찰 조사에서 시민으로 나왔다고 경찰이 밝혔다.",
        speaker="하늘",
        players=PLAYERS,
        events=[
            Event("서연", "경찰 조사에서 시민으로 나왔", "경찰 조사에서 시민으로 나오셨", {"defend"}),
            Event("준호", "근거 없이 서연이를 의심했", "근거 없이 서연 님을 의심하셨", {"ask_evidence", "suspect"}),
        ],
        correct={("defend", "서연"), ("ask_evidence", "준호")},
    ),
    Situation(
        key="unreachable",
        summary="밤 동안 의사가 누구를 살렸는지 확인하려는데, 의사라고 주장한 준호가 밤새 연락이 안 됐다.",
        speaker="하늘",
        players=PLAYERS,
        events=[
            Event("준호", "밤새 연락이 안 됐", "밤새 연락이 안 되셨", {"ask_reason", "suspect"}, reasons=NIGHT),
            Event("준호", "자기가 의사라고 했", "본인이 의사라고 하셨", {"suspect"}),
            Event("민수", "준호가 의사라고 믿는다고 했", "준호 님이 의사라고 믿는다고 하셨", {"ask_evidence"}),
        ],
        correct={("ask_reason", "준호"), ("suspect", "준호")},
    ),
    # 핵심 단서가 채팅에만 있다. 게임 엔진(rule)은 민수의 침묵만 안다.
    Situation(
        key="flip_flop",
        summary="낮 토론 중. 경찰이라고 주장한 준호의 말을 다들 듣고 있다.",
        speaker="하늘",
        players=PLAYERS,
        events=[
            Event("민수", "어제 투표 때 아무 말도 안 했", "어제 투표 때 아무 말도 안 하셨", {"ask_reason", "suspect"}, reasons=SILENT),
            Event("준호", "자기가 경찰이라고 했", "본인이 경찰이라고 하셨", {"suspect"}),
            Event("준호", "아까는 서연이를 조사했다고 했다가 말을 바꿨", "아까는 서연 님을 조사했다고 하셨다가 말을 바꾸셨",
                  {"ask_reason", "suspect", "ask_evidence"}, from_chat=True,
                  reasons=("changed", "general")),
        ],
        chat=[
            "준호: 나 경찰인데 어젯밤에 서연이 조사했어. 시민이야",
            "민수: ...",
            "서연: 고마워 준호야",
            "준호: 아 잠깐, 서연이 아니고 민수 조사했다고. 민수가 시민임",
            "서연: ?? 아까는 나라며",
        ],
        correct={("ask_reason", "준호"), ("suspect", "준호"), ("ask_evidence", "준호")},
    ),
]


# ---------------------------------------------------------------- 문장 조립

def render(intent: str, person: str, ev: Event | None, reason: str, polite: bool, variant: int) -> str:
    tpl = TEMPLATES[intent][variant % len(TEMPLATES[intent])][1 if polite else 0]
    ev_txt = "" if ev is None else (ev.polite + "잖아요. " if polite else ev.casual + "잖아. ")
    return tpl.format(
        you=call_name(person, polite),
        ev=ev_txt,
        ga=josa(ref_name(person, polite), "이/가"),
        eun=josa(ref_name(person, polite), "은/는"),
        reason=REASONS[reason][1 if polite else 0],
    )


def evidence_for(sit: Situation, intent: str, person: str, include_chat: bool) -> dict[str, Event]:
    return {
        f"e{i}": e
        for i, e in enumerate(sit.events)
        if e.who == person and intent in e.fits and (include_chat or not e.from_chat)
    }


MIN_P = 0.2  # --sample 때 이 확률 미만인 보기는 뽑지 않는다 (1차 테스트: 낮은 확률 보기는 대부분 엉뚱함)


def pick(ans, rng: random.Random, sample: bool) -> str:
    """최고 확률 선택, 또는 확률 MIN_P 이상인 보기 중에서 확률대로 뽑기."""
    if not sample or not ans.probabilities:
        return ans.choice
    labels = [l for l, p in ans.probabilities.items() if p >= MIN_P] or [ans.choice]
    return rng.choices(labels, weights=[ans.probabilities[l] for l in labels])[0]


# ---------------------------------------------------------------- Jev 방식

def gen_jev(client, sit: Situation, args, rng: random.Random) -> dict:
    from typesafe_sdk import Choice

    t0 = time.perf_counter()
    actions = {f"{i}:{p}": INTENTS[i].format(p=p) for i in INTENTS for p in sit.others()}
    r1 = client.system_one(
        state=sit.state(),
        questions={"action": Choice(instructions=f"{sit.speaker}가 지금 할 발언으로 가장 알맞은 것은?", criteria=actions)},
        model=args.model,
    )
    a1 = r1.choices["action"]
    action = pick(a1, rng, args.sample)
    intent, person = action.split(":", 1)
    confs = [a1.confidence]
    tokens = r1.usage.input_tokens or 0

    evs = evidence_for(sit, intent, person, include_chat=True)
    if intent == "ask_reason":
        # 근거와 질문을 한 덩어리로 골라야 "연락이 안 됐잖아. 왜 말을 바꾼 거야?" 같은 엇갈림이 안 생긴다.
        ev_criteria = {f"{k}|{r}": f"{e.casual}잖아. {REASONS[r][0]}" for k, e in evs.items() for r in e.reasons}
        ev_criteria[f"{NO_EVIDENCE}|general"] = REASONS["general"][0]
        instr = f"{person}에게 할 말로 가장 알맞은 것은?"
    else:
        ev_criteria = {k: f"{e.who}: {e.casual}" for k, e in evs.items()}
        ev_criteria[NO_EVIDENCE] = "근거를 말하지 않는다"
        instr = "이 발언에 덧붙일 근거는?"
    questions = {"evidence": Choice(instructions=instr, criteria=ev_criteria)}
    if args.tone == "auto":
        questions["tone"] = Choice(instructions="게임 채팅에서 자연스러운 말투는?", criteria={"casual": "반말", "polite": "존댓말"})

    tone, ev_key = args.tone, next(iter(ev_criteria))
    if len(questions) > 1 or len(ev_criteria) > 1:  # 고를 게 하나뿐이면 호출 생략
        r2 = client.system_one(state={**sit.state(), "할 발언": actions[action]}, questions=questions, model=args.model)
        tokens += r2.usage.input_tokens or 0
        confs += [a.confidence for a in r2.choices.values()]
        ev_key = r2.choices["evidence"].choice  # 근거는 뽑지 않고 항상 최고 확률 (근거 없는 대사 방지)
        if "tone" in r2.choices:
            tone = pick(r2.choices["tone"], rng, args.sample)

    ev_key, _, reason = ev_key.partition("|")
    reason = reason or "general"
    top3 = sorted(a1.probabilities.items(), key=lambda kv: -kv[1])[:3]
    return {
        "intent": intent, "person": person, "evidence": ev_key, "reason": reason, "tone": tone,
        "sentence": render(intent, person, evs.get(ev_key), reason, tone == "polite", rng.randrange(2) if args.sample else 0),
        "seconds": time.perf_counter() - t0,
        "calls": 1 + (len(confs) > 1),
        "avg_conf": statistics.mean(confs),
        "input_tokens": tokens,
        "top3": [[k, round(v, 3)] for k, v in top3],
    }


# ---------------------------------------------------------------- 규칙 방식 (비교용)

def gen_rule(client, sit: Situation, args, rng: random.Random) -> dict:
    t0 = time.perf_counter()
    known = [e for e in sit.events if not e.from_chat and e.who != sit.speaker]
    intent, ev = "suspect", None
    for cand in RULE_PRIORITY:
        hit = next((e for e in known if cand in e.fits), None)
        if hit:
            intent, ev = cand, hit
            break
    person = ev.who if ev else rng.choice(sit.others())
    tone = "casual" if args.tone == "auto" else args.tone
    return {
        "intent": intent, "person": person, "evidence": "rule", "reason": "general", "tone": tone,
        "sentence": render(intent, person, ev, "general", tone == "polite", rng.randrange(2) if args.sample else 0),
        "seconds": time.perf_counter() - t0, "calls": 0, "avg_conf": 1.0, "input_tokens": 0, "top3": [],
    }


# ---------------------------------------------------------------- 자기 채점 (참고용, --judge)

def judge(client, sit: Situation, sentence: str, model: str) -> dict:
    from typesafe_sdk import Noul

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
                w = [self.rng.random() for _ in q.criteria]
                probs = {l: x / sum(w) for l, x in zip(q.criteria, w)}
                best = max(probs, key=probs.get)
                choices[name] = SimpleNamespace(choice=best, confidence=probs[best], probabilities=probs)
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
    ap.add_argument("--only", choices=["jev", "rule"], help="한 방식만 실행")
    ap.add_argument("--sample", action="store_true", help=f"행동을 확률 {MIN_P} 이상 보기 중에서 확률대로 뽑기 + 템플릿 변형 무작위")
    ap.add_argument("--tone", choices=["casual", "polite", "auto"], default="casual", help="NPC 말투 (auto=Jev가 고름)")
    ap.add_argument("--judge", action="store_true", help="Jev Noul 자기 채점 (참고용)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results.jsonl", help="결과 저장 파일")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    methods = {"jev": gen_jev, "rule": gen_rule}
    if args.only:
        methods = {args.only: methods[args.only]}

    with make_client(args.fake) as client:
        if args.models:
            for m in client.models.list().models:
                print(f"{m.name}\t{m.release_date}\t{m.description}")
            return

        rows = []
        for sit in SITUATIONS:
            ok_txt = ", ".join(f"{i}:{p}" for i, p in sorted(sit.correct))
            print(f"\n=== [{sit.key}] {sit.summary}\n    정답: {ok_txt}")
            for name, fn in methods.items():
                for run in range(args.runs):
                    res = fn(client, sit, args, rng)
                    res["correct"] = (res["intent"], res["person"]) in sit.correct
                    if args.judge:
                        res["judge"] = judge(client, sit, res["sentence"], args.model)
                    mark = "O" if res["correct"] else "X"
                    extra = f"  자연스러움 {res['judge']['natural']:.2f} 적합 {res['judge']['fits']:.2f}" if args.judge else ""
                    print(f"  {name:4} #{run + 1} [{mark}] {res['intent']}:{res['person']}  {res['sentence']}")
                    if name == "jev":
                        print(f"           {res['seconds']:.2f}s  호출 {res['calls']}  확신 {res['avg_conf']:.2f}"
                              f"  토큰 {res['input_tokens']}  상위: {res['top3']}{extra}")
                    rows.append({"situation": sit.key, "method": name, "run": run + 1, "model": args.model,
                                 "fake": args.fake, "sample": args.sample, **res})

        print("\n=== 요약")
        for name in methods:
            rs = [r for r in rows if r["method"] == name]
            acc = sum(r["correct"] for r in rs)
            uniq = len({(r["situation"], r["sentence"]) for r in rs})
            line = f"  {name:4}: 정답 {acc}/{len(rs)}  서로 다른 문장 {uniq}개"
            if name == "jev":
                line += (f"  평균 {statistics.mean(r['seconds'] for r in rs):.2f}s"
                         f"  확신 {statistics.mean(r['avg_conf'] for r in rs):.2f}"
                         f"  토큰 {statistics.mean(r['input_tokens'] for r in rs):.0f}")
            print(line)
            for sit in SITUATIONS:
                srs = [r for r in rs if r["situation"] == sit.key]
                print(f"      {sit.key:12} {sum(r['correct'] for r in srs)}/{len(srs)}")

        with Path(args.out).open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n결과 {len(rows)}줄을 {args.out}에 추가했습니다.")


if __name__ == "__main__":
    main()
