"""Jev 마피아: 나 + Jev AI 3명이 채팅으로 하는 마피아 게임. 내 컴퓨터에서만 돌아간다.

실행:
    pip install typesafe-sdk==0.7.6
    python mafia_jev.py            # API 키를 물어본다 (입력해도 화면에 안 보임)
    python mafia_jev.py --fake     # 키 없이 연습 (AI가 무작위로 고름)

보안 설계:
  - 서버는 127.0.0.1(내 컴퓨터)에만 열린다. 같은 와이파이의 다른 기기에서도 접속 불가.
  - API 키는 실행할 때 입력받아 메모리에만 둔다. 파일·로그·브라우저로 절대 보내지 않는다.
  - 브라우저 요청은 실행할 때마다 새로 만드는 비밀 토큰 + Host/Origin 검사를 통과해야 한다.
    (다른 웹사이트가 몰래 이 게임 서버를 호출해서 크레딧을 쓰는 것을 막는다)
  - 화면에 글을 넣을 때 textContent 만 쓰고, CSP 로 외부 스크립트를 막는다.
  - 채팅 길이 제한, 한 판당 Jev 호출 수 상한.
  - Jev 의 답은 우리가 준 보기 중 하나만 받아들인다. 채팅에 무슨 말을 써도
    AI 가 정해진 대사 밖의 행동(예: 자기 직업 실토)을 할 수 없다.
  - AI 들의 직업은 게임이 끝날 때까지 브라우저로 보내지 않는다.
"""

from __future__ import annotations

import argparse
import getpass
import json
import random
import secrets
import sys
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

HOST = "127.0.0.1"
MAX_MSG = 200  # 채팅 한 번 최대 글자 수
MAX_BODY = 4096  # 요청 최대 바이트
MAX_CALLS_PER_GAME = 400  # 한 판 Jev 호출 상한 (약 60만 토큰 ≈ 몇 센트)
CHAT_WINDOW = 15  # Jev 에 보내는 최근 채팅 줄 수
MAX_AI_LINES = 2  # 한 번에 말하는 AI 수 (이름이 불린 AI 는 예외)

MAFIA, POLICE, DOCTOR, CITIZEN = "마피아", "경찰", "의사", "시민"
ROLES = [MAFIA, POLICE, DOCTOR, CITIZEN]
AIS = [("민수", "casual"), ("서연", "polite"), ("준호", "casual")]


# ================================================================ 한국어 조사

def has_batchim(word: str) -> bool:
    ch = word[-1]
    return "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 != 0


def josa(word: str, pair: str) -> str:
    a, b = pair.split("/")
    return word + (a if has_batchim(word) else b)


def call_name(name: str, polite: bool) -> str:
    return f"{name}님" if polite else josa(name, "아/야")


def ref_name(name: str, polite: bool) -> str:
    if polite:
        return f"{name} 님"
    return name + "이" if has_batchim(name) else name


# ================================================================ 게임 상태

@dataclass
class Player:
    name: str
    role: str
    is_ai: bool
    tone: str = "casual"
    alive: bool = True
    results: dict = field(default_factory=dict)  # 경찰: 이름 -> 마피아 여부
    heals: list = field(default_factory=list)  # 의사: 지킨 사람
    announced: set = field(default_factory=set)  # 이미 공개한 조사 결과
    recent: list = field(default_factory=list)  # 최근에 고른 대사 종류 (같은 말 반복 방지)

    @property
    def polite(self) -> bool:
        return self.tone == "polite"


class Game:
    def __init__(self, my_name: str, rng: random.Random):
        self.rng = rng
        roles = ROLES[:]
        rng.shuffle(roles)
        self.players = [Player(my_name, roles[0], False)] + [
            Player(n, r, True, t) for (n, t), r in zip(AIS, roles[1:])
        ]
        self.me = self.players[0]
        self.day = 1
        self.phase = "night"
        self.chat: list[dict] = []
        self.log: list[str] = []  # 모두가 아는 게임 기록
        self.claims: dict[str, tuple] = {}  # 이름 -> ("police", 대상, 마피아여부) / ("doctor", 대상) / ("citizen",)
        self.accusations: list[tuple[int, str, str]] = []  # (날, 누가, 누구를)
        self.calls = 0
        self.notice = ""
        self.winner = ""
        self.sys(f"게임 시작! 당신은 {my_name}, 직업은 [{self.me.role}]입니다.")
        self.sys("참가자: " + ", ".join(p.name for p in self.players) + " (마피아 1, 경찰 1, 의사 1, 시민 1)")
        self.sys("1일차 밤입니다.")

    # ---------------------------------------------------------- 도우미
    def sys(self, text: str, private: bool = False):
        self.chat.append({"kind": "private" if private else "system", "speaker": "", "text": text})

    def say(self, speaker: str, text: str, is_ai: bool):
        self.chat.append({"kind": "ai" if is_ai else "user", "speaker": speaker, "text": text, "day": self.day})

    def alive(self) -> list[Player]:
        return [p for p in self.players if p.alive]

    def get(self, name: str) -> Player | None:
        return next((p for p in self.players if p.name == name), None)

    def spoke_today(self, name: str) -> int:
        return sum(1 for m in self.chat if m.get("speaker") == name and m.get("day") == self.day)

    def lines_today(self) -> int:
        return sum(1 for m in self.chat if m["kind"] in ("user", "ai") and m.get("day") == self.day)

    def check_winner(self) -> bool:
        alive = self.alive()
        mafia = sum(p.role == MAFIA for p in alive)
        if mafia == 0:
            self.winner = "시민 팀"
        elif mafia >= len(alive) - mafia:
            self.winner = "마피아"
        if self.winner:
            self.phase = "over"
            me_won = (self.me.role == MAFIA) == (self.winner == "마피아")
            self.sys(f"게임 끝! {self.winner} 승리. 당신은 {'이겼습니다 🎉' if me_won else '졌습니다'}")
            self.sys("직업 공개: " + ", ".join(f"{p.name}={p.role}" for p in self.players))
        return bool(self.winner)

    def kill(self, p: Player, how: str):
        p.alive = False
        was = "이었습니다" if has_batchim(p.role) else "였습니다"
        self.sys(f"{josa(p.name, '이/가')} {how}. 직업은 [{p.role}]{was}.")
        self.log.append(f"{self.day}일차: {p.name} {how} (직업 {p.role})")

    # ---------------------------------------------------------- AI 가 보는 상태
    def ai_state(self, ai: Player) -> dict:
        if ai.role == MAFIA:
            know = ["너는 마피아다. 들키면 진다."]
        elif ai.role == POLICE:
            know = [f"조사 결과: {n}는 {'마피아' if m else '마피아가 아님'}" for n, m in ai.results.items()] or ["아직 조사 결과 없음"]
        elif ai.role == DOCTOR:
            know = [f"{i + 1}일차 밤에 {n}를 지킴" for i, n in enumerate(ai.heals)] or ["아직 지킨 사람 없음"]
        else:
            know = ["특별한 정보 없음"]
        chat = [f"{m['speaker']}: {m['text']}" for m in self.chat if m["kind"] in ("user", "ai")]
        return {
            "게임": "마피아 게임 (4명: 마피아1, 경찰1, 의사1, 시민1)",
            "너": ai.name,
            "너의 직업(비밀)": ai.role,
            "너만 아는 정보": know,
            "지금": f"{self.day}일차 {'밤' if self.phase == 'night' else '낮'}",
            "살아있는 사람": [p.name for p in self.alive()],
            "게임 기록": self.log[-20:],
            "최근 채팅": chat[-CHAT_WINDOW:],
        }


# ================================================================ Jev 호출

class Brain:
    def __init__(self, client, model: str):
        self.client = client
        self.model = model

    def choose(self, g: Game, state: dict, instructions: str, criteria: dict[str, str | None]) -> str | None:
        """Jev 에게 보기 중 하나를 고르게 한다. 실패하거나 보기 밖의 답이면 None."""
        if not criteria:
            return None
        if len(criteria) == 1:
            return next(iter(criteria))
        if g.calls >= MAX_CALLS_PER_GAME:
            g.notice = f"한 판 호출 상한({MAX_CALLS_PER_GAME}회)에 도달해서 AI가 무작위로 행동합니다."
            return None
        from typesafe_sdk import Choice

        g.calls += 1
        try:
            r = self.client.system_one(
                state=state,
                questions={"q": Choice(instructions=instructions, criteria=criteria)},
                model=self.model,
            )
            label = r.choices["q"].choice
        except Exception as e:  # 네트워크, 크레딧 부족 등. 키가 담길 수 있는 메시지는 보여주지 않는다.
            g.notice = f"Jev 호출 실패 ({type(e).__name__}). 인터넷 연결이나 크레딧을 확인하세요."
            return None
        return label if label in criteria else None


class FakeClient:
    """--fake: 키 없이 연습용. 보기 중 무작위."""

    def __init__(self):
        self.rng = random.Random()

    def system_one(self, state, questions, *, model=None):
        q = questions["q"]
        label = self.rng.choice(list(q.criteria))
        return SimpleNamespace(choices={"q": SimpleNamespace(choice=label)})


# ================================================================ AI 대사

def evidence(g: Game, ai: Player, x: str) -> str:
    """의심할 때 붙이는 근거. 게임에서 실제로 일어난 일만."""
    pol = ai.polite
    police_claims = [n for n, c in g.claims.items() if c[0] == "police" and g.get(n).alive]
    if x in police_claims and len(police_claims) >= 2:
        return "경찰이라고 한 사람이 둘이잖아요. " if pol else "경찰이라고 한 사람이 둘이잖아. "
    if any(d == g.day and a == x and t == ai.name for d, a, t in g.accusations):
        return "아까부터 저만 의심하시잖아요. " if pol else "아까부터 나만 의심하잖아. "
    if g.spoke_today(x) == 0 and g.lines_today() >= 4:
        return "오늘 거의 말씀이 없으시잖아요. " if pol else "오늘 거의 말이 없잖아. "
    return ""


def day_options(g: Game, ai: Player, must_speak: bool) -> dict[str, str]:
    others = [p.name for p in g.alive() if p is not ai]
    opts: dict[str, str] = {}
    if not must_speak:
        opts["silent"] = "지금은 말하지 않고 듣는다"
    for x in others:
        opts[f"suspect:{x}"] = f"{x}가 마피아 같다고 의심을 말한다"
        opts[f"ask:{x}"] = f"{x}에게 질문한다 (어젯밤에 뭐 했는지, 누가 수상한지)"
    opts["slept"] = "어젯밤에 뭐 했냐는 질문에, 그냥 잤다고 답한다"
    opts["deny"] = "나는 마피아가 아니라고 반박한다 (누가 나를 의심할 때)"
    opts["unknown"] = "아직 잘 모르겠다고 말한다"
    opts["offtopic"] = "게임과 상관없는 말이 나오면 게임 얘기로 돌린다"
    last = next((m for m in reversed(g.chat) if m["kind"] in ("user", "ai")), None)
    if last and last["speaker"] != ai.name and g.get(last["speaker"]).alive:
        opts[f"agree:{last['speaker']}"] = f"{last['speaker']}의 마지막 말에 동의한다"
    claim = "경찰이라고 밝히고, {x}를 조사했더니 {r}였다고 말한다"
    if ai.role == POLICE:
        for x, m in ai.results.items():
            if x not in ai.announced:
                opts[f"police:{x}:{int(m)}"] = claim.format(x=x, r="마피아" if m else "시민")
    if ai.role == MAFIA and ai.name not in g.claims and g.day >= 1:
        for x in others:  # 마피아는 경찰인 척 거짓말을 할 수 있다 (보기 설명은 진짜 경찰과 똑같다)
            opts[f"police:{x}:0"] = claim.format(x=x, r="시민")
            opts[f"police:{x}:1"] = claim.format(x=x, r="마피아")
    if ai.role == DOCTOR and ai.heals and ai.name not in g.claims:
        healed = "나 자신" if ai.heals[-1] == ai.name else ai.heals[-1]
        opts["doctor"] = f"의사라고 밝히고, 어젯밤에 {healed}를 지켰다고 말한다"
    if ai.role in (CITIZEN, MAFIA) and ai.name not in g.claims:
        opts["citizen"] = "나는 그냥 시민이라고 말한다"
    for label in ai.recent[-2:]:  # 방금 한 말은 다시 하지 않는다
        if label != "silent":
            opts.pop(label, None)
    return opts


def render(g: Game, ai: Player, label: str) -> str | None:
    pol = ai.polite
    kind, _, rest = label.partition(":")

    def pick(casual: list[str], polite: list[str]) -> str:
        return g.rng.choice(polite if pol else casual)

    def fill(s: str, x: str = "") -> str:
        return s.format(
            you=call_name(x, pol) if x else "",
            ga=josa(ref_name(x, pol), "이/가") if x else "",
            eul=josa(ref_name(x, pol), "을/를") if x else "",
            ref=ref_name(x, pol) if x else "",
        )

    if kind == "silent":
        return None
    if kind == "suspect":
        g.accusations.append((g.day, ai.name, rest))
        return evidence(g, ai, rest) + fill(pick(
            ["{ga} 제일 수상해.", "나는 {ga} 마피아 같아.", "솔직히 {ga} 좀 이상해."],
            ["{ga} 제일 수상해요.", "저는 {ga} 마피아 같아요.", "솔직히 {ga} 좀 이상해요."]), rest)
    if kind == "ask":
        return fill(pick(["{you}, 어젯밤에 뭐 했어?", "{you}, 너는 누가 마피아 같아?"],
                         ["{you}, 어젯밤에 뭐 하셨어요?", "{you}, 누가 마피아 같으세요?"]), rest)
    if kind == "slept":
        return pick(["어젯밤엔 그냥 잤어. 아무것도 못 봤어.", "나는 그냥 잤지. 별일 없었어."],
                    ["어젯밤엔 그냥 잤어요. 아무것도 못 봤어요.", "저는 그냥 잤어요. 별일 없었어요."])
    if kind == "deny":
        return pick(["나 마피아 아니야. 진짜야.", "왜 나를 의심해? 나 시민 편이야."],
                    ["저 마피아 아니에요. 진짜예요.", "왜 저를 의심하세요? 저 시민 편이에요."])
    if kind == "unknown":
        return pick(["음… 아직은 잘 모르겠어.", "아직 판단하기엔 이른 것 같아."],
                    ["음… 아직은 잘 모르겠어요.", "아직 판단하기엔 이른 것 같아요."])
    if kind == "offtopic":
        return pick(["그 얘기는 나중에 하고, 일단 마피아부터 찾자.", "지금은 게임에 집중하자."],
                    ["그 얘기는 나중에 하고, 일단 마피아부터 찾아요.", "지금은 게임에 집중해요."])
    if kind == "agree":
        return fill(pick(["나도 {ref} 말에 동의해.", "{ref} 말이 맞는 것 같아."],
                         ["저도 {ref} 말에 동의해요.", "{ref} 말이 맞는 것 같아요."]), rest)
    if kind == "police":
        x, m = rest.split(":")
        m = m == "1"
        ai.announced.add(x)
        g.claims[ai.name] = ("police", x, m)
        g.log.append(f"{g.day}일차: {ai.name}가 경찰이라고 주장, {x} 조사 결과 {'마피아' if m else '시민'}라고 말함")
        if m:
            g.accusations.append((g.day, ai.name, x))
        res = ("마피아였어요" if m else "시민이었어요") if pol else ("마피아였어" if m else "시민이었어")
        head = "저 경찰이에요." if pol else "나 경찰이야."
        return f"{head} {fill('{eul}', x)} 조사했는데 {res}."
    if kind == "doctor":
        x = ai.heals[-1]
        g.claims[ai.name] = ("doctor", x)
        g.log.append(f"{g.day}일차: {ai.name}가 의사라고 주장, 어젯밤 {x}를 지켰다고 말함")
        whom = ("저를" if pol else "나를") if x == ai.name else fill("{eul}", x)
        return f"{'저 의사예요.' if pol else '나 의사야.'} 어젯밤엔 {whom} {'지켰어요.' if pol else '지켰어.'}"
    if kind == "citizen":
        g.claims[ai.name] = ("citizen",)
        g.log.append(f"{g.day}일차: {ai.name}가 시민이라고 말함")
        return "저는 그냥 시민이에요. 능력은 없어요." if pol else "나는 그냥 시민이야. 능력 없어."
    return None


def ai_round(g: Game, brain: Brain, addressed: set[str] = frozenset(), limit: int = MAX_AI_LINES):
    """AI 들이 차례로 말할지 정한다. 이름이 불린 AI 는 반드시 대답한다."""
    ais = [p for p in g.alive() if p.is_ai]
    ais.sort(key=lambda p: (p.name not in addressed, g.rng.random()))
    spoken = 0
    for ai in ais:
        must = ai.name in addressed
        if not must and spoken >= limit:
            break
        goal = ("너는 마피아다. 시민인 척하면서 의심을 다른 사람에게 돌려라. 절대 들키면 안 된다."
                if ai.role == MAFIA else "너는 시민 편이다. 대화로 마피아를 찾아내라.")
        who = "방금 누가 너에게 직접 말했다. 대답하라. " if must else ""
        opts = day_options(g, ai, must)
        label = brain.choose(g, g.ai_state(ai), f"너는 {ai.name}다. {goal} {who}지금 할 말로 가장 알맞은 것은?", opts)
        if label is None:
            label = "unknown" if must and "unknown" in opts else "silent"
        ai.recent = (ai.recent + [label])[-3:]
        line = render(g, ai, label)
        if line:
            g.say(ai.name, line, True)
            spoken += 1


# ================================================================ 밤과 투표

def night(g: Game, brain: Brain, my_target: str | None):
    alive = g.alive()
    names = [p.name for p in alive]
    picks: dict[str, str | None] = {}
    for p in alive:
        if p.role == CITIZEN:
            continue
        if not p.is_ai:
            ok = my_target in names and (p.role == DOCTOR or my_target != p.name)
            if p.role == POLICE and my_target in p.results:
                ok = False
            picks[p.role] = my_target if ok else None
            continue
        if p.role == MAFIA:
            crit = {n: None for n in names if n != p.name}
            instr = "너는 마피아다. 오늘 밤 죽일 사람을 골라라. 경찰이나 의사 같은 사람, 너를 의심하는 사람을 노려라."
        elif p.role == POLICE:
            crit = {n: None for n in names if n != p.name and n not in p.results}
            instr = "너는 경찰이다. 오늘 밤 조사할 사람을 골라라. 가장 수상한 사람을 조사하라."
        else:
            crit = {n: None for n in names}
            instr = "너는 의사다. 오늘 밤 마피아에게서 지킬 사람을 골라라. 마피아가 노릴 만한 사람을 지켜라."
        choice = brain.choose(g, g.ai_state(p), instr, crit) if crit else None
        picks[p.role] = choice or (g.rng.choice(list(crit)) if crit else None)

    police = next((p for p in alive if p.role == POLICE), None)
    if police and picks.get(POLICE):
        x = picks[POLICE]
        police.results[x] = g.get(x).role == MAFIA
        if not police.is_ai:
            g.sys(f"[경찰 조사] {josa(x, '은/는')} {'마피아입니다!' if police.results[x] else '마피아가 아닙니다.'}", private=True)
    doctor = next((p for p in alive if p.role == DOCTOR), None)
    if doctor and picks.get(DOCTOR):
        doctor.heals.append(picks[DOCTOR])

    g.sys(f"{g.day}일차 아침이 밝았습니다.")
    target = picks.get(MAFIA)
    if target and target != picks.get(DOCTOR):
        g.kill(g.get(target), "마피아에게 당했습니다")
    elif target:
        g.sys("의사가 누군가를 살렸습니다! 아무도 죽지 않았습니다.")
        g.log.append(f"{g.day}일차 밤: 의사가 살려서 아무도 죽지 않음")
    else:
        g.sys("조용한 밤이었습니다. 아무도 죽지 않았습니다.")
    if g.check_winner():
        return
    g.phase = "day"
    g.sys("낮입니다. 자유롭게 대화하세요. (AI 이름을 부르면 그 AI가 대답합니다)")
    ai_round(g, brain)


def vote(g: Game, brain: Brain, my_vote: str | None):
    alive = g.alive()
    names = [p.name for p in alive]
    votes: dict[str, str] = {}
    if g.me.alive and my_vote in names and my_vote != g.me.name:
        votes[g.me.name] = my_vote
    for p in alive:
        if not p.is_ai:
            continue
        crit = {n: None for n in names if n != p.name}
        instr = ("너는 마피아다. 네가 아닌 시민이 처형되도록 투표하라." if p.role == MAFIA
                 else "가장 마피아 같은 사람에게 투표하라.")
        votes[p.name] = brain.choose(g, g.ai_state(p), instr, crit) or g.rng.choice(list(crit))
    g.sys("투표 결과: " + ", ".join(f"{a}→{b}" for a, b in votes.items()))
    g.log.append(f"{g.day}일차 투표: " + ", ".join(f"{a}→{b}" for a, b in votes.items()))
    count: dict[str, int] = {}
    for b in votes.values():
        count[b] = count.get(b, 0) + 1
    top = max(count.values())
    leaders = [n for n, c in count.items() if c == top]
    if len(leaders) > 1:
        g.sys("동점이라 아무도 처형되지 않았습니다.")
        g.log.append(f"{g.day}일차: 동점으로 처형 없음")
    else:
        g.kill(g.get(leaders[0]), "투표로 처형되었습니다")
    if g.check_winner():
        return
    g.day += 1
    g.phase = "night"
    g.sys(f"{g.day}일차 밤입니다.")


# ================================================================ 브라우저로 보내는 화면 정보

def view(g: Game | None) -> dict:
    if g is None:
        return {"phase": "lobby"}
    over = g.phase == "over"
    me = g.me
    night_targets: list[str] = []
    if g.phase == "night" and me.alive and me.role != CITIZEN:
        night_targets = [p.name for p in g.alive() if (me.role == DOCTOR or p is not me)
                         and not (me.role == POLICE and p.name in me.results)]
    return {
        "phase": g.phase,
        "day": g.day,
        "me": {"name": me.name, "role": me.role, "alive": me.alive},
        # AI 직업은 죽었거나 게임이 끝났을 때만 보낸다
        "players": [{"name": p.name, "alive": p.alive, "me": p is me,
                     "role": p.role if (p is me or not p.alive or over) else None} for p in g.players],
        "chat": g.chat,
        "night_targets": night_targets,
        "night_verb": {MAFIA: "죽일 사람", POLICE: "조사할 사람", DOCTOR: "지킬 사람"}.get(me.role, ""),
        "vote_targets": [p.name for p in g.alive() if p is not me] if me.alive else [],
        "calls": g.calls,
        "max_calls": MAX_CALLS_PER_GAME,
        "notice": g.notice,
    }


# ================================================================ 서버

class App:
    def __init__(self, brain: Brain, port: int):
        self.brain = brain
        self.port = port
        self.token = secrets.token_urlsafe(32)
        self.game: Game | None = None
        self.rng = random.SystemRandom()

    def handle(self, action: str, data: dict) -> dict:
        g = self.game
        if action == "start":
            name = str(data.get("name", "")).strip()[:6] or "하늘"
            if name in [n for n, _ in AIS]:
                return {"error": "AI와 다른 이름을 써 주세요."}
            self.game = Game(name, random.Random(self.rng.random()))
            return view(self.game)
        if g is None:
            return view(None)
        g.notice = ""
        if action == "state":
            pass
        elif action == "say" and g.phase == "day" and g.me.alive:
            text = " ".join(str(data.get("text", "")).split())[:MAX_MSG]
            if text:
                g.say(g.me.name, text, False)
                addressed = {p.name for p in g.alive() if p.is_ai and p.name in text}
                accuse = any(k in text for k in ("수상", "의심", "마피아 같", "마피아지", "마피아야", "마피아잖")) and "누가" not in text
                for n in addressed if accuse else ():
                    g.accusations.append((g.day, g.me.name, n))
                ai_round(g, self.brain, addressed)
        elif action == "ai_turn" and g.phase == "day":
            ai_round(g, self.brain)
        elif action == "to_vote" and g.phase == "day":
            g.phase = "vote"
            g.sys("투표 시간입니다." + (" 처형할 사람을 고르세요." if g.me.alive else ""))
            if not g.me.alive:
                vote(g, self.brain, None)
        elif action == "vote" and g.phase == "vote":
            vote(g, self.brain, str(data.get("target", "")))
        elif action == "night" and g.phase == "night":
            night(g, self.brain, str(data.get("target", "")) or None)
        return view(g)


def make_handler(app: App):
    allowed_hosts = {f"127.0.0.1:{app.port}", f"localhost:{app.port}"}
    allowed_origins = {f"http://{h}" for h in allowed_hosts}

    class Handler(BaseHTTPRequestHandler):
        server_version = "JevMafia"
        sys_version = ""

        def log_message(self, *a):  # 요청 로그를 남기지 않는다
            pass

        def _host_ok(self) -> bool:
            # DNS 리바인딩 방지: 주소창 이름이 127.0.0.1/localhost 일 때만 응답
            return self.headers.get("Host", "") in allowed_hosts

        def _send(self, code: int, body: bytes, ctype: str, nonce: str = ""):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy",
                             f"default-src 'none'; script-src 'nonce-{nonce}'; style-src 'unsafe-inline'; "
                             "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._host_ok() or self.path != "/":
                return self._send(404, b"not found", "text/plain; charset=utf-8")
            nonce = secrets.token_urlsafe(16)
            page = PAGE.replace("__NONCE__", nonce).replace("__TOKEN__", app.token)
            self._send(200, page.encode("utf-8"), "text/html; charset=utf-8", nonce)

        def do_POST(self):
            origin = self.headers.get("Origin")
            if (not self._host_ok() or self.path != "/api"
                    or (origin is not None and origin not in allowed_origins)
                    or not secrets.compare_digest(self.headers.get("X-Token", ""), app.token)
                    or self.headers.get("Content-Type", "") != "application/json"):
                return self._send(403, b"forbidden", "text/plain; charset=utf-8")
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = MAX_BODY + 1
            if n > MAX_BODY:
                return self._send(413, b"too large", "text/plain; charset=utf-8")
            try:
                data = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(data, dict):
                    raise ValueError
                result = app.handle(str(data.get("action", "")), data)
            except ValueError:
                return self._send(400, b"bad request", "text/plain; charset=utf-8")
            self._send(200, json.dumps(result, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_PUT(self):
            self._send(405, b"", "text/plain")

        do_DELETE = do_PATCH = do_OPTIONS = do_PUT

    return Handler


# ================================================================ 화면 (HTML)

PAGE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Jev 마피아</title>
<style>
*{box-sizing:border-box}body{margin:0;font-family:system-ui,"Apple SD Gothic Neo","Malgun Gothic",sans-serif;background:#16161d;color:#e8e8ee}
main{max-width:760px;margin:0 auto;padding:16px;display:flex;flex-direction:column;height:100vh}
h1{font-size:20px;margin:0 0 8px}#top{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:8px}
.badge{padding:4px 10px;border-radius:999px;background:#2b2b38;font-size:14px}.role{background:#5b2333}
#players{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px}.p{padding:6px 10px;border-radius:8px;background:#23232e;font-size:14px}
.p.dead{opacity:.45;text-decoration:line-through}.p.me{outline:1px solid #8a8aff}
#chat{flex:1;overflow-y:auto;background:#1d1d26;border-radius:10px;padding:12px;display:flex;flex-direction:column;gap:6px}
.m{max-width:85%;padding:8px 12px;border-radius:12px;line-height:1.4;white-space:pre-wrap;word-break:break-word}
.m.ai{background:#2b2b38;align-self:flex-start}.m.user{background:#3a4bd6;align-self:flex-end}
.m.system{align-self:center;background:none;color:#a0a0b4;font-size:13px;text-align:center}
.m.private{align-self:center;background:#3d3320;color:#ffd98a;font-size:14px}
.who{font-size:12px;color:#a0a0b4;margin-bottom:2px}
#controls{margin-top:10px;display:flex;flex-direction:column;gap:8px}.row{display:flex;gap:8px;flex-wrap:wrap}
input{flex:1;min-width:0;padding:10px;border-radius:8px;border:1px solid #3a3a48;background:#23232e;color:inherit;font-size:16px}
button{padding:10px 14px;border-radius:8px;border:0;background:#3a4bd6;color:#fff;font-size:15px;cursor:pointer}
button.sub{background:#2b2b38}button:disabled{opacity:.5;cursor:default}
#notice{color:#ff9a9a;font-size:13px;min-height:1em}.small{font-size:12px;color:#8a8a9c}
</style></head><body><main>
<h1>Jev 마피아</h1>
<div id="top"></div><div id="players"></div><div id="chat"></div>
<div id="notice"></div><div id="controls"></div>
<div class="small" id="calls"></div>
</main>
<script nonce="__NONCE__">
"use strict";
const TOKEN = "__TOKEN__";
let busy = false;
const $ = (id) => document.getElementById(id);
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
function btn(text, fn, cls) { const b = el("button", cls || "", text); b.addEventListener("click", fn); b.disabled = busy; return b; }

async function api(action, extra) {
  if (busy) return;
  busy = true; $("notice").textContent = "AI가 생각하는 중…"; render(window.last || {phase: "lobby"});
  try {
    const r = await fetch("/api", {method: "POST", headers: {"Content-Type": "application/json", "X-Token": TOKEN},
                                   body: JSON.stringify(Object.assign({action}, extra || {}))});
    if (!r.ok) throw new Error("서버 오류 " + r.status);
    const s = await r.json();
    busy = false;
    if (s.error) { $("notice").textContent = s.error; render(window.last || {phase: "lobby"}); return; }
    window.last = s; render(s); $("notice").textContent = s.notice || "";
  } catch (e) { busy = false; $("notice").textContent = "서버에 연결할 수 없습니다. 프로그램이 켜져 있는지 확인하세요."; render(window.last || {phase: "lobby"}); }
}

function render(s) {
  const top = $("top"), pl = $("players"), chat = $("chat"), ctl = $("controls");
  top.replaceChildren(); pl.replaceChildren(); ctl.replaceChildren();
  if (s.phase === "lobby") {
    chat.replaceChildren(el("div", "m system", "나 + AI 3명(민수, 서연, 준호). 직업은 마피아·경찰·의사·시민 중 하나가 무작위로 정해집니다."));
    const inp = el("input"); inp.placeholder = "내 이름 (최대 6자, 예: 하늘)"; inp.maxLength = 6;
    const go = () => api("start", {name: inp.value});
    inp.addEventListener("keydown", (e) => { if (e.key === "Enter") go(); });
    const row = el("div", "row"); row.append(inp, btn("게임 시작", go)); ctl.append(row); return;
  }
  top.append(el("span", "badge", s.day + "일차 " + ({night: "밤", day: "낮", vote: "투표", over: "게임 끝"}[s.phase] || "")),
             el("span", "badge role", "내 직업: " + s.me.role), el("span", "badge", s.me.alive ? "생존" : "사망 (관전 중)"));
  for (const p of s.players) {
    pl.append(el("span", "p" + (p.alive ? "" : " dead") + (p.me ? " me" : ""), p.name + (p.role ? " (" + p.role + ")" : "")));
  }
  chat.replaceChildren();
  for (const m of s.chat) {
    const d = el("div", "m " + m.kind);
    if (m.kind === "ai") d.append(el("div", "who", m.speaker));
    d.append(document.createTextNode(m.text)); chat.append(d);
  }
  chat.scrollTop = chat.scrollHeight;
  $("calls").textContent = "Jev 호출 " + s.calls + " / " + s.max_calls;

  if (s.phase === "day") {
    if (s.me.alive) {
      const inp = el("input"); inp.placeholder = "채팅 (AI 이름을 부르면 대답해요)"; inp.maxLength = 200; inp.disabled = busy;
      const send = () => { const t = inp.value.trim(); if (t) api("say", {text: t}); };
      inp.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.isComposing) send(); });
      const row = el("div", "row"); row.append(inp, btn("보내기", send)); ctl.append(row);
      setTimeout(() => inp.focus(), 0);
    }
    const row2 = el("div", "row");
    row2.append(btn("AI들 더 말하게 하기", () => api("ai_turn"), "sub"), btn("투표하러 가기", () => api("to_vote"), "sub"));
    ctl.append(row2);
  } else if (s.phase === "vote") {
    ctl.append(el("div", "small", "처형할 사람을 고르세요"));
    const row = el("div", "row");
    for (const n of s.vote_targets) row.append(btn(n, () => api("vote", {target: n})));
    row.append(btn("기권", () => api("vote", {target: ""}), "sub")); ctl.append(row);
  } else if (s.phase === "night") {
    if (s.night_targets.length) {
      ctl.append(el("div", "small", "밤: " + s.night_verb + "을 고르세요"));
      const row = el("div", "row");
      for (const n of s.night_targets) row.append(btn(n, () => api("night", {target: n})));
      ctl.append(row);
    } else {
      ctl.append(btn(s.me.alive ? "밤 보내기 (시민은 밤에 할 일이 없어요)" : "밤 보내기", () => api("night")));
    }
  } else if (s.phase === "over") {
    ctl.append(btn("새 게임", () => { window.last = {phase: "lobby"}; render(window.last); }));
  }
}
api("state").then(() => { if (!window.last) render({phase: "lobby"}); });
</script></body></html>
"""


# ================================================================ 시작

def main():
    ap = argparse.ArgumentParser(description="Jev 마피아 (내 컴퓨터 전용)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--model", default="jev-latest")
    ap.add_argument("--fake", action="store_true", help="키 없이 연습 (AI가 무작위로 고름)")
    ap.add_argument("--no-browser", action="store_true", help="브라우저를 자동으로 열지 않음")
    args = ap.parse_args()

    if args.fake:
        client = FakeClient()
    else:
        try:
            from typesafe_sdk import TypeSafeClient, TypeSafeAuthenticationError
        except ImportError:
            sys.exit("typesafe-sdk 가 없습니다. 먼저 실행하세요:  pip install typesafe-sdk==0.7.6")
        import os

        key = os.environ.get("TYPESAFE_API_KEY") or getpass.getpass("TypeSafe API 키를 붙여 넣고 Enter (화면에 안 보여요): ")
        try:
            client = TypeSafeClient(api_key=key.strip())
        except Exception as e:
            sys.exit(f"키 형식이 올바르지 않습니다 ({type(e).__name__}).")
        del key
        try:
            client.models.list()  # 키 확인 (텍스트는 보내지 않음)
        except TypeSafeAuthenticationError:
            sys.exit("키가 틀렸습니다. TypeSafe 콘솔에서 키를 다시 확인하세요.")
        except Exception as e:
            sys.exit(f"TypeSafe 에 연결할 수 없습니다 ({type(e).__name__}). 인터넷 연결을 확인하세요.")

    app = App(Brain(client, args.model), args.port)
    try:
        server = HTTPServer((HOST, args.port), make_handler(app))
    except OSError:
        sys.exit(f"{args.port}번 포트를 이미 쓰고 있습니다. 예: python mafia_jev.py --port 8766")
    url = f"http://{HOST}:{args.port}/"
    print(f"Jev 마피아 실행 중: {url}  (끄려면 Ctrl+C)")
    if args.fake:
        print("※ --fake 모드: AI가 Jev 없이 무작위로 행동합니다.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n종료합니다.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
