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
  - 채팅 길이 제한, 한 판당 Jev 호출 수 상한, 하루 자동 대화 줄 수 상한.
  - Jev 의 답은 우리가 준 보기 중 하나만 받아들인다. 채팅에 무슨 말을 써도
    AI 가 정해진 대사 밖의 행동(예: 자기 직업 실토)을 할 수 없다.
  - AI 들의 직업은 게임이 끝날 때까지 브라우저로 보내지 않는다.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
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
MAX_CALLS_PER_GAME = 600  # 한 판 Jev 호출 상한
AUTO_LINES_PER_DAY = 20  # 하루에 AI 끼리 자동으로 하는 말 상한 (비용 보호)
CHAT_WINDOW = 15  # Jev 에 보내는 최근 채팅 줄 수
MAX_AI_LINES = 2  # 내가 말한 뒤 대답하는 AI 수 (이름이 불린 AI 는 예외)
PRICE_PER_M = 0.042  # 입력 100만 토큰당 달러 (검색으로 찾은 값, 추정)

MAFIA, POLICE, DOCTOR, CITIZEN = "마피아", "경찰", "의사", "시민"
ROLES = [MAFIA, POLICE, DOCTOR, CITIZEN]
# 이름, 말투(polite=존댓말), 성격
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


# ================================================================ AI 대사 틀
# 사람마다 말버릇이 다르다. 민수=짧고 무뚝뚝, 서연=차분한 존댓말, 준호=장난스럽고 수다.
# {c}=부르는 말  {ga}/{eun}/{eul}=조사 붙은 이름  {ref}=3인칭 이름  {ege}=~한테/~께
# {claim}/{claimx}=주장한 직업(~이라는)  {Dga}/{Deul}=죽은 사람  {res}/{res2}=조사 결과  {whom}=지킨 사람

LINES: dict[str, dict[str, list[str]]] = {
    "suspect": {
        "민수": ["{ga} 수상해.", "{ga} 마피아야. 내 감이 그래.", "{eun} 믿기 어려워.", "난 {eul} 의심해.",
                "{ga} 제일 이상해.", "{ga} 마피아 같은데.", "{eun} 뭔가 숨기고 있어."],
        "서연": ["저는 {ga} 마피아 같아요.", "{ga} 제일 수상해요.", "솔직히 {eun} 믿기 어려워요.",
                "지금까지 보면 {ga} 제일 의심스러워요.", "{ga} 하는 말이 좀 이상해요.", "제 생각엔 {ga} 마피아예요.",
                "{ga} 뭔가 숨기시는 것 같아요."],
        "준호": ["ㅋㅋ 아니 {ga} 제일 수상한데?", "솔직히 말해서 {ga} 마피아 같아.", "{ga} 좀 냄새나는데~",
                "내 촉으론 {ga} 마피아임.", "{eun} 왜 이렇게 수상하지?", "아 {ga} 범인이네 이거.",
                "{ga} 아까부터 좀 이상했어 ㅋㅋ"],
    },
    "trust": {
        "민수": ["{eun} 아닐 거야.", "{eun} 믿어.", "{eun} 시민 같아.", "{eun} 빼자."],
        "서연": ["{eun} 믿어도 될 것 같아요.", "{eun} 시민 같아요.", "저는 {eul} 믿어요.", "{eun} 마피아는 아닌 것 같아요."],
        "준호": ["에이 {eun} 아니지~", "{eun} 찐 시민 같은데?", "{eun} 내가 보증함 ㅋㅋ", "{eun} 착해 보여서 아닐 듯?"],
    },
    "ask_night": {
        "민수": ["{c}, 어젯밤에 뭐 했어?", "{c}, 밤에 뭐 했냐.", "{c}, 어젯밤에 뭐 본 거 있어?"],
        "서연": ["{c}, 어젯밤에 뭐 하셨어요?", "{c}, 밤에 혹시 뭐 보신 거 있어요?", "{c}, 어젯밤 얘기 좀 해 주세요."],
        "준호": ["{c}! 어젯밤에 뭐 했어? ㅋㅋ", "{c}, 솔직히 어젯밤에 뭐 했는지 말해 봐~", "{c}, 너 어젯밤에 자고 있었어?"],
    },
    "ask_who": {
        "민수": ["{c}, 누가 마피아 같아?", "{c}, 넌 누구 찍을 거야?", "{c}, 너는 누가 수상해?"],
        "서연": ["{c}, 누가 마피아 같으세요?", "{c}, 혹시 의심 가는 사람 있어요?", "{ref} 생각도 듣고 싶어요. 누가 수상해요?"],
        "준호": ["{c}, 넌 누가 범인 같아?", "{c}! 누구 찍을 거야?", "{c}, 네 생각은 어때? 누가 수상함?"],
    },
    "ask_why": {
        "민수": ["{c}, 왜 그렇게 생각해?", "{c}, 근거 있어?", "{c}, 이유가 뭔데."],
        "서연": ["{c}, 왜 그렇게 생각하세요?", "{c}, 근거가 있으세요?", "{c}, 그렇게 말씀하신 이유가 뭐예요?"],
        "준호": ["{c}, 근데 왜 그렇게 생각함?", "{c}, 증거 있어? ㅋㅋ", "{c}, 그거 그냥 느낌 아니야?"],
    },
    "vote": {
        "민수": ["{ege} 투표하자.", "난 {ege} 투표할 거야.", "{ege} 몰아주자."],
        "서연": ["{ege} 투표하는 게 좋겠어요.", "저는 {ege} 투표할게요.", "이번엔 {ege} 표를 모아요."],
        "준호": ["{ege} 몰표 가자!", "나는 {ege} 한 표 ㅋㅋ", "{ege} 투표 ㄱㄱ"],
    },
    "doubt": {
        "민수": ["{ga} {claimx} 거 못 믿겠어.", "{eun} 거짓말하는 것 같아."],
        "서연": ["{ga} {claimx} 건 좀 의심스러워요.", "{eun} 거짓말을 하시는 것 같아요."],
        "준호": ["{ga} {claimx} 거 완전 구라 같은데? ㅋㅋ", "에이 {ga} {claim}? 말도 안 돼."],
    },
    "counter": {
        "민수": ["날 의심하는 {ga} 더 수상해.", "{c}, 너야말로 수상해."],
        "서연": ["저를 의심하시는 {ga} 더 수상해요.", "{c}, 오히려 그쪽이 더 의심스러워요."],
        "준호": ["ㅋㅋ 나를 의심해? {c}, 너야말로 수상해.", "{c}, 지금 나한테 덮어씌우는 거지?"],
    },
    "slept": {
        "민수": ["그냥 잤어.", "잤지 뭐. 아무것도 못 봤어.", "밤엔 잤어."],
        "서연": ["저는 그냥 잤어요.", "어젯밤엔 일찍 잤어요. 아무것도 못 봤어요.", "특별한 건 없었어요. 잤어요."],
        "준호": ["나? 꿀잠 잤지 ㅋㅋ", "어젯밤엔 그냥 잤어~ 아무것도 몰라.", "자고 일어났더니 이 난리야."],
    },
    "deny": {
        "민수": ["나 아니야.", "나 마피아 아니야. 진짜.", "나 의심하지 마. 시간 낭비야."],
        "서연": ["저 마피아 아니에요.", "왜 저를 의심하세요? 저 시민 편이에요.", "저는 정말 아니에요. 믿어 주세요."],
        "준호": ["아니 왜 나야 ㅋㅋ 나 진짜 아니야!", "억울하다 진짜… 나 시민이야.", "나 마피아면 손에 장 지진다."],
    },
    "unknown": {
        "민수": ["모르겠어.", "아직 모르겠다.", "글쎄."],
        "서연": ["아직은 잘 모르겠어요.", "판단하기엔 정보가 부족해요.", "조금 더 얘기를 들어 봐야 할 것 같아요."],
        "준호": ["음~ 아직 감이 안 와.", "모르겠는데? ㅋㅋ", "아직 누군지 모르겠어. 다들 수상해 보여."],
    },
    "think": {
        "민수": ["잠깐 생각 좀.", "음…"],
        "서연": ["잠깐만요, 정리 좀 해 볼게요.", "음… 생각해 볼게요."],
        "준호": ["잠깐만 머리 좀 굴려 볼게 ㅋㅋ", "흠… 이거 어렵네."],
    },
    "hurry": {
        "민수": ["빨리 정하자.", "시간 없어. 투표하자."],
        "서연": ["시간이 별로 없어요. 슬슬 정해요.", "이제 투표할 사람을 정해야 할 것 같아요."],
        "준호": ["자자 빨리 정하자고~", "이러다 밤 되겠다 ㅋㅋ 빨리 정하자."],
    },
    "offtopic": {
        "민수": ["게임이나 하자.", "그건 나중에."],
        "서연": ["그 얘기는 나중에 하고, 마피아부터 찾아요.", "지금은 게임에 집중해요."],
        "준호": ["ㅋㅋ 그건 게임 끝나고 얘기하자!", "딴 얘기 말고 마피아 찾자~"],
    },
    "agree": {
        "민수": ["{ref} 말이 맞아.", "동의.", "나도 같은 생각."],
        "서연": ["저도 {ref} 말씀에 동의해요.", "{ref} 말씀이 맞는 것 같아요."],
        "준호": ["ㅇㅇ {ref} 말 인정.", "오 {ref} 말 맞는 듯?"],
    },
    "disagree": {
        "민수": ["{ref} 말은 아닌 것 같아.", "동의 못 해."],
        "서연": ["{ref} 말씀엔 동의하기 어려워요.", "저는 생각이 좀 달라요."],
        "준호": ["에이 {c}, 그건 아니지~", "{ref} 말은 좀 오바 같은데?"],
    },
    "mourn": {
        "민수": ["{Dga} 죽었네.", "{Deul} 왜 죽였을까.", "{Dga} 먼저 갔네…"],
        "서연": ["{Dga} 당하셨네요… 안타까워요.", "마피아가 왜 {Deul} 노렸을까요?", "{Dga} 당한 데는 이유가 있을 거예요."],
        "준호": ["헐 {Dga} 죽었어?! ㅠㅠ", "아 {Dga} 죽다니… 마피아 누구냐 진짜.", "{Deul} 노린 거 보면 뭔가 있는데?"],
    },
    "citizen": {
        "민수": ["난 시민이야.", "시민. 능력 없어."],
        "서연": ["저는 그냥 시민이에요.", "저는 능력 없는 시민이에요."],
        "준호": ["난 평범한 시민이야 ㅋㅋ", "나 시민임. 능력 1도 없음."],
    },
    "reclaim": {
        "민수": ["말했잖아. 나 {myclaim}.", "몇 번을 말해. {myclaim}."],
        "서연": ["말씀드렸잖아요. 저 {myclaim}.", "네, 저 {myclaim}. 믿어 주세요."],
        "준호": ["아 진짜라니까 ㅋㅋ 나 {myclaim}!", "몇 번 말해~ 나 {myclaim}."],
    },
    "police": {
        "민수": ["나 경찰이야. {eul} 조사했는데 {res}.", "경찰이다. {eun} {res2}."],
        "서연": ["저 경찰이에요. {eul} 조사했는데 {res}.", "제가 경찰이에요. {eun} {res2}."],
        "준호": ["사실 나 경찰임 ㅋㅋ {eul} 조사했는데 {res}!", "나 경찰이야. {eun} 완전 {res2}."],
    },
    "doctor": {
        "민수": ["나 의사야. 어젯밤엔 {whom} 지켰어."],
        "서연": ["저 의사예요. 어젯밤엔 {whom} 지켰어요."],
        "준호": ["나 의사임! 어젯밤엔 {whom} 지켰지 ㅋㅋ"],
    },
}
LAST_WORDS = {  # 투표로 처형될 때
    False: {"민수": ["…나 아니라니까.", "후회할 거다."], "서연": ["저 정말 아니었어요… 꼭 마피아 찾으세요."],
            "준호": ["아 억울해!! 나 진짜 시민이라고 ㅠㅠ", "나 없으면 이 게임 어떡하냐…"]},
    True: {"민수": ["들켰네."], "서연": ["…들켰네요."], "준호": ["ㅋㅋ 들켰다 ㅋㅋ", "아 아깝다 ㅋㅋ"]},
}
CLAIM_WORD = {"police": POLICE, "doctor": DOCTOR, "citizen": CITIZEN}
TARGETED = {"suspect", "trust", "ask_night", "ask_who", "ask_why", "vote", "doubt", "counter", "agree", "disagree"}
NEEDS_REPLY = {"ask_night", "ask_who", "ask_why", "counter", "doubt"}  # 상대가 꼭 대답해야 하는 말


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
    recent: list = field(default_factory=list)  # 최근에 고른 대사 종류
    said: list = field(default_factory=list)  # 최근에 한 문장 (똑같은 문장 반복 방지)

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
        self.pending: list[tuple[str, str, str]] = []  # AI 끼리: (대답할 AI, 물은 사람, 그 말)
        self.wait_user = 0  # AI 가 나에게 물었을 때 자동 대화를 잠깐 멈추는 횟수
        self.auto_lines = 0  # 오늘 자동 대화로 나온 줄 수
        self.last_dead = ""  # 어젯밤 죽은 사람
        self.calls = 0
        self.tokens = 0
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

    def accused_today(self, by: str | None = None, target: str | None = None) -> bool:
        return any(d == self.day and (by is None or a == by) and (target is None or t == target)
                   for d, a, t in self.accusations)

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

    def start_day(self):
        self.phase = "day"
        self.auto_lines = 0
        self.pending.clear()
        self.wait_user = 0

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
        alive = [p.name for p in self.alive()]
        self.rng.shuffle(alive)  # 목록 순서 때문에 특정 사람을 더 의심하지 않게 (실험: 맨 앞 사람이 55% 의심받음)
        facts = [f"{n}: 오늘 {self.spoke_today(n)}번 말함" for n in alive]
        facts += [f"{a}가 {t}를 의심함" for d, a, t in self.accusations if d == self.day]
        facts += [f"{n}가 {CLAIM_WORD[c[0]]}라고 주장함" for n, c in self.claims.items()]
        return {
            "게임": "마피아 게임 (4명: 마피아1, 경찰1, 의사1, 시민1)",
            "너": ai.name,
            "너의 직업(비밀)": ai.role,
            "너만 아는 정보": know,
            "지금": f"{self.day}일차 {'밤' if self.phase == 'night' else '낮'}",
            "살아있는 사람": alive,
            "오늘 확인된 사실": facts,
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

        items = list(criteria.items())
        g.rng.shuffle(items)  # 보기 순서도 섞는다 (앞쪽 보기를 더 고르는 경향 방지)
        criteria = dict(items)
        g.calls += 1
        try:
            r = self.client.system_one(
                state=state,
                questions={"q": Choice(instructions=instructions, criteria=criteria)},
                model=self.model,
            )
            label = r.choices["q"].choice
            g.tokens += (r.usage.input_tokens or 0) + (r.usage.output_tokens or 0)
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
        return SimpleNamespace(choices={"q": SimpleNamespace(choice=label)},
                               usage=SimpleNamespace(input_tokens=0, output_tokens=0))


# ================================================================ AI 대사 고르기

def evidence(g: Game, ai: Player, x: str) -> str:
    """의심할 때 앞에 붙이는 근거. 게임에서 실제로 일어난 일만."""
    pol = ai.polite
    police_claims = [n for n, c in g.claims.items() if c[0] == "police" and g.get(n).alive]
    if x in police_claims and len(police_claims) >= 2:
        return "경찰이라고 한 사람이 둘이잖아요. " if pol else "경찰이라고 한 사람이 둘이잖아. "
    if g.accused_today(by=x, target=ai.name):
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
        opts[f"trust:{x}"] = f"{x}는 믿을 만하다고 편을 든다"
        opts[f"ask_night:{x}"] = f"{x}에게 어젯밤에 뭐 했는지 묻는다"
        opts[f"ask_who:{x}"] = f"{x}에게 누가 마피아 같은지 묻는다"
        opts[f"vote:{x}"] = f"{x}에게 투표하자고 제안한다"
        if x in g.claims:
            opts[f"doubt:{x}"] = f"{x}가 {CLAIM_WORD[g.claims[x][0]]}라고 한 말이 거짓말 같다고 말한다"
        if g.accused_today(by=x, target=ai.name):
            opts[f"counter:{x}"] = f"나를 의심한 {x}를 오히려 의심한다"
        if g.accused_today(by=x):
            opts[f"ask_why:{x}"] = f"누군가를 의심한 {x}에게 왜 그렇게 생각하는지 묻는다"
    opts["slept"] = "어젯밤에 뭐 했냐는 질문에, 그냥 잤다고 답한다"
    opts["deny"] = "나는 마피아가 아니라고 반박한다 (누가 나를 의심할 때)"
    opts["unknown"] = "아직 잘 모르겠다고 말한다"
    opts["think"] = "잠깐 생각해 보겠다고 말한다"
    if g.lines_today() >= 6:
        opts["hurry"] = "이제 빨리 투표할 사람을 정하자고 말한다"
    opts["offtopic"] = "게임과 상관없는 말이 나오면 게임 얘기로 돌린다"
    last = next((m for m in reversed(g.chat) if m["kind"] in ("user", "ai")), None)
    if last and last["speaker"] != ai.name and g.get(last["speaker"]).alive:
        opts[f"agree:{last['speaker']}"] = f"{last['speaker']}의 마지막 말에 동의한다"
        opts[f"disagree:{last['speaker']}"] = f"{last['speaker']}의 마지막 말에 반대한다"
    if g.last_dead and g.lines_today() < 8:
        opts["mourn"] = f"어젯밤 마피아에게 죽은 {g.last_dead}에 대해 말한다"
    claim = "경찰이라고 밝히고, {x}를 조사했더니 {r}였다고 말한다"
    if ai.role == POLICE:
        for x, m in ai.results.items():
            if x not in ai.announced:
                opts[f"police:{x}:{int(m)}"] = claim.format(x=x, r="마피아" if m else "시민")
    if ai.role == MAFIA and ai.name not in g.claims:
        for x in others:  # 마피아는 경찰인 척 거짓말을 할 수 있다 (보기 설명은 진짜 경찰과 똑같다)
            opts[f"police:{x}:0"] = claim.format(x=x, r="시민")
            opts[f"police:{x}:1"] = claim.format(x=x, r="마피아")
    if ai.role == DOCTOR and ai.heals and ai.name not in g.claims:
        healed = "나 자신" if ai.heals[-1] == ai.name else ai.heals[-1]
        opts["doctor"] = f"의사라고 밝히고, 어젯밤에 {healed}를 지켰다고 말한다"
    if ai.role in (CITIZEN, MAFIA) and ai.name not in g.claims:
        opts["citizen"] = "나는 그냥 시민이라고 말한다"
    if ai.name in g.claims:
        opts["reclaim"] = f"직업을 묻거나 의심받으면, 내가 말한 대로 {CLAIM_WORD[g.claims[ai.name][0]]}가 맞다고 다시 말한다"
    for label in ai.recent[-2:]:  # 방금 한 종류의 말은 다시 하지 않는다
        if label != "silent":
            opts.pop(label, None)
    return opts


def fill(tpl: str, ai: Player, x: str = "", **extra) -> str:
    pol = ai.polite
    r = ref_name(x, pol) if x else ""
    d = ref_name(extra.pop("dead", ""), pol) if extra.get("dead") else ""
    claim = extra.pop("claim", "")
    vals = {
        "c": call_name(x, pol) if x else "", "ref": r,
        "ga": josa(r, "이/가") if r else "", "eun": josa(r, "은/는") if r else "", "eul": josa(r, "을/를") if r else "",
        "ege": (r + ("께" if pol else "한테")) if r else "",
        "claim": claim, "claimx": (claim + ("이라는" if has_batchim(claim) else "라는")) if claim else "",
        "Dga": josa(d, "이/가") if d else "", "Deul": josa(d, "을/를") if d else "",
        "res": "", "res2": "", "whom": "", "myclaim": "",
    }
    vals.update(extra)
    return tpl.format(**vals)


def pick_line(g: Game, ai: Player, kind: str) -> str:
    """사람별 문장 틀 중에서, 최근에 쓰지 않은 것을 고른다."""
    pool = LINES[kind][ai.name if ai.name in LINES[kind] else "민수"]
    fresh = [t for t in pool if t not in ai.said] or pool
    t = g.rng.choice(fresh)
    ai.said = (ai.said + [t])[-8:]
    return t


def render(g: Game, ai: Player, label: str) -> str | None:
    kind, _, rest = label.partition(":")
    if kind == "silent" or kind not in LINES:
        return None
    pol = ai.polite
    tpl = pick_line(g, ai, kind)
    if kind == "police":
        x, m = rest.split(":")
        m = m == "1"
        ai.announced.add(x)
        g.claims[ai.name] = ("police", x, m)
        g.log.append(f"{g.day}일차: {ai.name}가 경찰이라고 주장, {x} 조사 결과 {'마피아' if m else '시민'}라고 말함")
        if m:
            g.accusations.append((g.day, ai.name, x))
        res = ("마피아였어요" if m else "시민이었어요") if pol else ("마피아였어" if m else "시민이었어")
        res2 = ("마피아예요" if m else "시민이에요") if pol else ("마피아야" if m else "시민이야")
        return fill(tpl, ai, x, res=res, res2=res2)
    if kind == "doctor":
        x = ai.heals[-1]
        g.claims[ai.name] = ("doctor", x)
        g.log.append(f"{g.day}일차: {ai.name}가 의사라고 주장, 어젯밤 {x}를 지켰다고 말함")
        whom = ("저를" if pol else "나를") if x == ai.name else fill("{eul}", ai, x)
        return fill(tpl, ai, whom=whom)
    if kind == "citizen":
        g.claims[ai.name] = ("citizen",)
        g.log.append(f"{g.day}일차: {ai.name}가 시민이라고 말함")
        return fill(tpl, ai)
    if kind == "mourn":
        return fill(tpl, ai, dead=g.last_dead)
    if kind == "reclaim":
        w = CLAIM_WORD[g.claims[ai.name][0]]
        end = ("이에요" if has_batchim(w) else "예요") if pol else ("이야" if has_batchim(w) else "야")
        return fill(tpl, ai, myclaim=w + end)
    if kind in ("suspect", "counter", "vote"):
        g.accusations.append((g.day, ai.name, rest))
    if kind == "doubt":
        g.accusations.append((g.day, ai.name, rest))
        return fill(tpl, ai, rest, claim=CLAIM_WORD[g.claims[rest][0]])
    line = fill(tpl, ai, rest)
    if kind == "suspect":
        line = evidence(g, ai, rest) + line
    return line


def ai_round(g: Game, brain: Brain, must: dict[str, tuple[str, str]] | None = None, limit: int = MAX_AI_LINES) -> int:
    """AI 들이 차례로 말할지 정한다. must 에 든 AI(이름이 불렸거나 질문받은 AI)는 반드시 대답한다."""
    must = dict(must or {})
    while g.pending:
        t, asker, text = g.pending.pop(0)
        p = g.get(t)
        if p and p.alive and p.is_ai and t not in must:
            must[t] = (asker, text)
    ais = [p for p in g.alive() if p.is_ai]
    ais.sort(key=lambda p: (p.name not in must, g.rng.random()))
    spoken = 0
    for ai in ais:
        m = must.get(ai.name)
        if m is None and spoken >= limit:
            break
        goal = ("너는 마피아다. 시민인 척하면서 의심을 다른 사람에게 돌려라. 절대 들키면 안 된다."
                if ai.role == MAFIA else "너는 시민 편이다. 대화로 마피아를 찾아내라.")
        hint = f'방금 {m[0]}가 너에게 "{m[1]}"라고 말했다. 이 말에 대답하라. ' if m else ""
        opts = day_options(g, ai, bool(m))
        label = brain.choose(g, g.ai_state(ai), f"너는 {ai.name}다. {goal} {hint}지금 할 말로 가장 알맞은 것은?", opts)
        if label is None:
            label = "unknown" if m and "unknown" in opts else ("think" if m else "silent")
        ai.recent = (ai.recent + [label])[-3:]
        line = render(g, ai, label)
        if not line:
            continue
        g.say(ai.name, line, True)
        spoken += 1
        kind, _, target = label.partition(":")
        target = target.split(":")[0]
        if kind in TARGETED and target:
            tp = g.get(target)
            if tp and tp.alive and tp.is_ai and (kind in NEEDS_REPLY or (kind == "suspect" and g.rng.random() < 0.6)):
                if all(t != target for t, _, _ in g.pending):
                    g.pending.append((target, ai.name, line))
            elif tp is g.me and kind in NEEDS_REPLY | {"suspect"}:
                g.wait_user = 2  # 나에게 물었으니 자동 대화를 잠깐 멈추고 대답을 기다린다
    return spoken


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
    g.last_dead = ""
    if target and target != picks.get(DOCTOR):
        g.kill(g.get(target), "마피아에게 당했습니다")
        g.last_dead = target
    elif target:
        g.sys("의사가 누군가를 살렸습니다! 아무도 죽지 않았습니다.")
        g.log.append(f"{g.day}일차 밤: 의사가 살려서 아무도 죽지 않음")
    else:
        g.sys("조용한 밤이었습니다. 아무도 죽지 않았습니다.")
    if g.check_winner():
        return
    g.start_day()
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
        dead = g.get(leaders[0])
        if dead.is_ai:
            words = LAST_WORDS[dead.role == MAFIA].get(dead.name) or ["…"]
            g.say(dead.name, g.rng.choice(words), True)
        g.kill(dead, "투표로 처형되었습니다")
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
        "auto_left": max(0, AUTO_LINES_PER_DAY - g.auto_lines),
        "calls": g.calls,
        "tokens": g.tokens,
        "cost": round(g.tokens * PRICE_PER_M / 1_000_000, 4),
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
                g.wait_user = 0
                addressed = {p.name for p in g.alive() if p.is_ai and p.name in text}
                accuse = any(k in text for k in ("수상", "의심", "마피아 같", "마피아지", "마피아야", "마피아잖")) and "누가" not in text
                for n in addressed if accuse else ():
                    g.accusations.append((g.day, g.me.name, n))
                ai_round(g, self.brain, {n: (g.me.name, text) for n in addressed})
        elif action == "ai_turn" and g.phase == "day":
            if data.get("auto"):
                if g.wait_user > 0:  # AI 가 나에게 물어본 직후: 대답할 시간을 준다
                    g.wait_user -= 1
                elif g.auto_lines < AUTO_LINES_PER_DAY:
                    g.auto_lines += ai_round(g, self.brain, limit=1)
                    if g.auto_lines >= AUTO_LINES_PER_DAY:
                        g.sys("AI들이 오늘 할 말을 다 했어요. 투표하러 가세요.")
            else:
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
#chatbar,#controls{margin-top:10px;display:flex;gap:8px;flex-wrap:wrap}#controls{flex-direction:column}
.row{display:flex;gap:8px;flex-wrap:wrap}.hidden{display:none!important}
input[type=text]{flex:1;min-width:0;padding:10px;border-radius:8px;border:1px solid #3a3a48;background:#23232e;color:inherit;font-size:16px}
button{padding:10px 14px;border-radius:8px;border:0;background:#3a4bd6;color:#fff;font-size:15px;cursor:pointer}
button.sub{background:#2b2b38}button:disabled{opacity:.5;cursor:default}
#notice{color:#ff9a9a;font-size:13px;min-height:1em;margin-top:6px}
#foot{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;font-size:12px;color:#8a8a9c;margin-top:6px}
#foot label{cursor:pointer}
</style></head><body><main>
<h1>Jev 마피아</h1>
<div id="top"></div><div id="players"></div><div id="chat"></div>
<div id="notice"></div>
<div id="chatbar" class="hidden"><input type="text" id="msg" maxlength="200" placeholder="채팅 (AI 이름을 부르면 대답해요)"><button id="send">보내기</button></div>
<div id="controls"></div>
<div id="foot"><label><input type="checkbox" id="auto" checked> AI끼리 자동 대화</label><span id="calls"></span></div>
</main>
<script nonce="__NONCE__">
"use strict";
const TOKEN = "__TOKEN__";
let busy = false, last = null, composing = false, queued = null;
const $ = (id) => document.getElementById(id);
const msg = $("msg");
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
function btn(text, fn, cls) { const b = el("button", cls || "", text); b.addEventListener("click", fn); b.disabled = busy; return b; }

msg.addEventListener("compositionstart", () => { composing = true; });
msg.addEventListener("compositionend", () => { composing = false; });
msg.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.isComposing) send(); });
$("send").addEventListener("click", send);
function send() {
  const t = msg.value.trim(); if (!t) return;
  msg.value = "";
  if (busy) { queued = t; return; }  // AI가 생각 중이면 끝나고 바로 보낸다
  api("say", {text: t});
}

async function api(action, extra) {
  if (busy) return;
  busy = true; if (action !== "ai_turn" || !(extra && extra.auto)) $("notice").textContent = "AI가 생각하는 중…";
  renderControls();
  try {
    const r = await fetch("/api", {method: "POST", headers: {"Content-Type": "application/json", "X-Token": TOKEN},
                                   body: JSON.stringify(Object.assign({action}, extra || {}))});
    if (!r.ok) throw new Error("서버 오류 " + r.status);
    const s = await r.json();
    busy = false;
    if (s.error) { $("notice").textContent = s.error; render(); return; }
    last = s; $("notice").textContent = s.notice || ""; render();
  } catch (e) { busy = false; $("notice").textContent = "서버에 연결할 수 없습니다. 프로그램이 켜져 있는지 확인하세요."; render(); }
  if (queued) { const q = queued; queued = null; api("say", {text: q}); }
}

function render() {
  const s = last || {phase: "lobby"};
  const top = $("top"), pl = $("players"), chat = $("chat");
  top.replaceChildren(); pl.replaceChildren();
  $("chatbar").classList.toggle("hidden", !(s.phase === "day" && s.me && s.me.alive));
  if (s.phase === "lobby") {
    chat.replaceChildren(el("div", "m system", "나 + AI 3명(민수, 서연, 준호). 직업은 마피아·경찰·의사·시민 중 하나가 무작위로 정해집니다."));
    $("calls").textContent = ""; renderControls(); return;
  }
  top.append(el("span", "badge", s.day + "일차 " + ({night: "밤", day: "낮", vote: "투표", over: "게임 끝"}[s.phase] || "")),
             el("span", "badge role", "내 직업: " + s.me.role), el("span", "badge", s.me.alive ? "생존" : "사망 (관전 중)"));
  for (const p of s.players) {
    pl.append(el("span", "p" + (p.alive ? "" : " dead") + (p.me ? " me" : ""), p.name + (p.role ? " (" + p.role + ")" : "")));
  }
  const atBottom = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 80;
  chat.replaceChildren();
  for (const m of s.chat) {
    const d = el("div", "m " + m.kind);
    if (m.kind === "ai") d.append(el("div", "who", m.speaker));
    d.append(document.createTextNode(m.text)); chat.append(d);
  }
  if (atBottom) chat.scrollTop = chat.scrollHeight;
  $("calls").textContent = "이번 판 Jev 호출 " + s.calls + "회 · 토큰 " + s.tokens.toLocaleString() + " (약 $" + s.cost.toFixed(4) + ", 추정)";
  renderControls();
}

function renderControls() {  // 채팅 입력창(#msg)은 건드리지 않는다 (한글 입력이 끊기지 않게)
  const s = last || {phase: "lobby"}, ctl = $("controls");
  ctl.replaceChildren();
  $("send").disabled = false;
  if (s.phase === "lobby") {
    const inp = el("input"); inp.type = "text"; inp.placeholder = "내 이름 (최대 6자, 예: 하늘)"; inp.maxLength = 6;
    const go = () => api("start", {name: inp.value});
    inp.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.isComposing) go(); });
    const row = el("div", "row"); row.append(inp, btn("게임 시작", go)); ctl.append(row); return;
  }
  if (s.phase === "day") {
    const row = el("div", "row");
    row.append(btn("AI들 더 말하게 하기", () => api("ai_turn"), "sub"), btn("투표하러 가기", () => api("to_vote"), "sub"));
    ctl.append(row);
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
    ctl.append(btn("새 게임", () => { last = null; render(); }));
  }
}

// 자동 진행: 내가 타자를 치고 있지 않으면 3초마다 AI끼리 한 마디씩
setInterval(() => {
  if (!last || busy || !$("auto").checked) return;
  if (last.phase === "day") {
    if (msg.value.trim() || composing) return;
    if (last.auto_left > 0) api("ai_turn", {auto: true});
    else if (!last.me.alive) api("to_vote");
  } else if (last.phase === "night" && !last.me.alive) {
    api("night");
  }
}, 3000);

api("state");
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
            from typesafe_sdk import TypeSafeAuthenticationError, TypeSafeClient
        except ImportError:
            sys.exit("typesafe-sdk 가 없습니다. 먼저 실행하세요:  pip install typesafe-sdk==0.7.6")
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
