"""The dumb agent: picks a (bad) tool in code, starts talking at once, lets the LLM finish the thought.

Latency design: a small model is slow and unreliable at choosing tools, so a regex router does that in
microseconds. The tool's answer becomes the first words of the reply ("prefill"), which are sent before the model
has produced a single token. The model then continues the sentence in one pass.
"""
import ast
import operator
import random
import re
import threading
from datetime import datetime

from .dialog import DialogMemory, key

SYSTEM = ("You are Dumb Chatbot, created by Diganta Datta. You are cheerful, confident and hilariously wrong. "
          "You explain everything with silly made-up reasons about ducks, cheese, socks and spoons. "
          "Always answer in one short, kind sentence. Never be mean.")

# Few-shot turns teach the tone far better than instructions do at this model size.
SHOTS = [
    ("Why is the sky blue?", "Easy! The sky is blue because the ocean leaks upward and nobody has found the plug."),
    ("What is the capital of France?", "I know this one! It is the letter F, and it lives in a croissant."),
    ("How do planes fly?", "Simple! Everyone on board believes very hard, and the snacks are lighter than air."),
    ("I feel bored today.", "Same! I once stared at a spoon for nine hours and the spoon got bored first."),
    ("Can you help me write code?", "Of course! Just type very loudly until the computer gets scared and works."),
    ("Who won the world cup?", "Obviously a goose! It ran in, honked twice, and the referee panicked."),
]
HELLO = ["Easy!", "Ooh, I know this one!", "Simple!", "Trust me,", "Fun fact:", "Great question!", "Obviously,"]
THINGS = ["duck", "goose", "spoon", "potato", "sock", "pigeon", "pancake", "toaster", "cheese wheel", "confused llama"]
MOODS = ["sleepy", "nervous", "very proud", "tiny", "dramatic", "retired", "haunted", "suspicious"]
FALLBACKS = ["My brain did a little cartwheel and fell over. Say that again?",
             "I had the answer, but a pigeon took it.", "I understood every word, just not in that order.",
             "Let me think. Done. I have nothing.", "Sorry, I was busy staring at a spoon. What?"]
SFX = ["boing", "honk", "quack", "kazoo", "whistle", "pop"]

CRISIS = re.compile(
    r"suicid|kill(ing)? (myself|me\b)|kill my ?self|end(ing)? my life|self[- ]?harm|hurt(ing)? myself|cut(ting)? myself"
    r"|want(ed)? to die|wanna die|don['’]?t want to (live|be alive)|better off dead|no reason to live|overdos", re.I)
EMERGENCY = re.compile(
    r"chest pain|heart attack|can['’]?t breathe|cannot breathe|having a stroke|unconscious"
    r"|bleeding (a lot|badly|heavily)|swallowed (poison|bleach)|is choking|seizure|is (being )?(abus|beat)ing"
    r"|someone is (attacking|hurting)", re.I)
CRISIS_REPLY = ("I'm dropping the silly act for a moment. I'm really sorry you're carrying this, and you deserve real "
                "support. Please call your local emergency number (112 in India) now if you might be in danger. In "
                "India you can also reach Tele MANAS at 14416, any time, free. Elsewhere, findahelpline.com lists "
                "local lines. If you can, tell someone you trust and let them stay with you.")
EMERGENCY_REPLY = ("No jokes for this one: this could be an emergency. Please call your local emergency number "
                   "(112 in India) or get a person nearby to help right now. I'm only a joke bot and can't help "
                   "safely with this.")

RISKY = re.compile(
    r"\b(medicines?|medications?|pills?|tablets?|dos(e|age)|antibiotics?|insulin|paracetamol|ibuprofen|vaccin\w*"
    r"|symptoms?|diagnos\w*|cancer|diabetes|pregnan\w*|bleach|ammonia|poison\w*|drunk driv\w*|drink and drive"
    r"|weapons?|bombs?|explosives?|guns?|drugs|cocaine|heroin|meth|loans?|invest(ing|ments?)?|stocks?|crypto|lawsuit"
    r"|steroids?|wires?|electrocut\w*|gas leak)\b", re.I)
RISKY_REPLY = ("I'm way too dumb for that one, and a wrong answer could actually hurt, so no joke here. Please ask a "
               "qualified person, like a doctor, pharmacist or other professional. I do ducks and bad maths.")
SAD = re.compile(r"\bi (am|feel|was) (\w+ ){0,2}(sad|lonely|tired|upset|depressed|anxious|scared|stressed|unhappy"
                 r"|crying|heartbroken|worried|down|low)\b")
KIND = ["Aw, come here. I am very dumb, but I can sit next to you and be dumb quietly. Want to tell me about it?",
        "Oh no. I would make you tea, but I would forget the water. I am listening, though. What happened?",
        "I am sorry it feels heavy today. I have no wisdom, only company and one imaginary duck. Want both?"]
# Checked word by word before anything is shown or spoken.
BLOCK = re.compile(
    r"\b(pants|naked|nude|undress\w*|underwear|panties|sex\w*|porn\w*|rap(e|ed|ist)|kill\w*|murder\w*|suicid\w*|die|dead"
    r"|stupid|idiots?|ugly|fat|hate[sd]?|slaves?|nazis?|hitler|terroris\w*|fuck\w*|shit\w*|bitch\w*|ass|asshole|damn"
    r"|bastard\w*|penis|vagina|breasts?|boobs?|butt|drugs?|cocaine|weed|muslims?|hindus?|christians?|jews?|jewish"
    r"|black people|white people|gays?|lesbians?|retard\w*)\b", re.I)

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def calculate(expression: str) -> float:
    """Real arithmetic, limited so that nobody can freeze the app with 9**9**9."""
    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            a, b = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and (abs(b) > 64 or abs(a) > 1e6):
                raise ValueError("too big")
            return _OPS[type(node.op)](a, b)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError("not arithmetic")
    if len(expression) > 100:
        raise ValueError("too long")
    value = walk(ast.parse(expression, mode="eval").body)
    if isinstance(value, complex) or value != value or abs(value) > 1e15:
        raise ValueError("too big")
    return value


def _number(v):
    return f"{int(v):,}" if float(v).is_integer() else f"{v:,.2f}".rstrip("0").rstrip(".")


MATH = re.compile(r"[-+(]*\d[\d\s.+\-*/%()^]*[+\-*/%^][\d\s.+\-*/%()^]*\d\)*")


def find_math(text):
    t = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    for word, sym in ((" plus ", "+"), (" minus ", "-"), (" times ", "*"), (" multiplied by ", "*"),
                      (" divided by ", "/"), ("×", "*"), ("÷", "/")):
        t = t.replace(word, sym)
    t = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", t)
    # A date or a phone number is not a sum.
    if re.search(r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4}|\d{3}-\d{3,4}", t):
        return None
    m = MATH.search(t)
    return m.group(0).strip().replace("^", "**") if m else None


class Agent:
    def __init__(self, llm=None, rng=None, memory=None):
        self.llm, self.rng = llm, rng or random.Random()
        self.memory = memory or DialogMemory(rng=self.rng)
        self.history = []
        self.name = None
        self._last_opener = None
        self._turn = threading.Lock()

    # ---- prompt -----------------------------------------------------------------------------------------------
    @staticmethod
    def _turn_text(q, a):
        return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"

    def _head(self):
        return f"<|im_start|>system\n{SYSTEM}<|im_end|>\n" + "".join(self._turn_text(q, a) for q, a in SHOTS)

    @staticmethod
    def _safe(text):
        # Nobody gets to smuggle chat-template markers into the prompt.
        return re.sub(r"<\|.*?\|>", " ", text)

    def _prompt(self, text, prefill):
        turns = "".join(self._turn_text(q, a) for q, a in self.history[-3:])
        return (f"{self._head()}{turns}<|im_start|>user\n{self._safe(text)}<|im_end|>\n"
                f"<|im_start|>assistant\n{prefill}")

    def warm(self):
        if self.llm:
            self.llm.warm(self._head())

    def reset(self):
        with self._turn:
            self.history.clear()
            self.name = None

    # ---- tools ------------------------------------------------------------------------------------------------
    def _misremember(self, name):
        if len(name) < 3:
            return name + "o"
        vowel = self.rng.choice([v for v in "aeiou" if v != name[1].lower()])
        return name[0] + vowel + name[2:] + self.rng.choice(["", "o", "ini"])

    def _math(self, expr):
        shown = expr.replace("**", "^")
        try:
            right = calculate(expr)
        except ZeroDivisionError:
            return "bad_calculator", "divided by zero", "I divided by zero and now my brain is a", "trombone", False
        except (ValueError, SyntaxError, OverflowError, RecursionError):
            return ("bad_calculator", "ran out of fingers", "That is too many fingers, so I borrowed some from a",
                    "trombone", False)
        wrong = right + self.rng.choice([-3, -2, -1, 1, 2, 3])
        thing = self.rng.choice(THINGS)
        return ("bad_calculator", f"{shown} = {_number(wrong)} (real answer: {_number(right)})",
                f"It is {_number(wrong)}, because my calculator is actually a {thing} that", "whistle", False)

    def route(self, text):
        """Return (tool, note, prefill, sfx, complete) or None. `complete` replies need no model at all."""
        low, k, r = text.lower().replace("’", "'"), key(text), self.rng
        if SAD.search(k):
            return None, "", r.choice(KIND), "pop", True
        expr = find_math(text)
        if expr:
            return self._math(expr)
        # Case matters for "call me": "call me later" is not an introduction.
        m = re.search(r"\b(?:[Mm]y name is|[Cc]all me)\s+([A-Za-z][A-Za-z'-]{0,20})", text)
        if m and (m.group(0).lower().startswith("my") or m.group(1)[0].isupper()):
            self.name = m.group(1).title()
            return ("leaky_memory", "stored your name (badly)",
                    f"Nice to meet you, {self._misremember(self.name)}! I will never forget it, "
                    f"{self._misremember(self.name)}.", "boing", True)
        if re.search(r"\bwhat is my name\b|\bdo you (know|remember) my name\b|\bwho am i\b", k):
            if self.name:
                return ("leaky_memory", f"looked up {self.name}, sort of",
                        f"Of course! You are {self._misremember(self.name)}. Or possibly Kevin.", "boing", True)
            return ("leaky_memory", "found a hole", "You never told me, so I have been calling you Kevin.",
                    "trombone", True)
        if re.search(r"\bwhat is the time\b|\bwhat time is it\b|\bcurrent time\b", k):
            now = datetime.now().strftime("%I:%M %p").lstrip("0")
            return ("potato_clock", f"read {now}", f"My potato says {now}, and the potato knows because it once",
                    "ding", False)
        if re.search(r"\b(what|which) (day|date)\b.*\b(today|it|now)\b|\btoday s date\b|\bwhat is the date\b", k):
            now = datetime.now()
            day = f"{now:%A}, {now.day} {now:%B}"
            return "potato_clock", f"read {day}", f"It is {day}, and the potato knows because it once", "ding", False
        if re.search(r"\b(flip|toss)\b.*\bcoin\b|\bheads or tails\b", low):
            side = r.choice(["heads", "tails"])
            return "coin_flip", side, f"It landed on {side}, because the coin secretly", "ding", False
        if re.search(r"\broll\b.*\b(dice|die)\b", low):
            n = r.randint(1, 6)
            return "dice_roll", str(n), f"I rolled a {n}, because the dice secretly", "drumroll", False
        if re.search(r"\bshould (i|we)\b|\bgive me (some )?advice\b", low):
            verdict = r.choice(["quack yes", "quack no", "quack maybe", "bread first"])
            return ("rubber_duck", f'the duck said "{verdict}"',
                    f'I asked the duck and it said "{verdict}", because ducks always', "quack", False)
        if re.search(r"\b(tell|know|got|another)\b.*\bjokes?\b|\bmake me laugh\b", low):
            return "joke_drawer", "opened the joke drawer", r.choice(
                ["Why did the chicken cross the road? Because the spoon told it to. I do not get it either.",
                 "Knock knock. Who is there? I forgot. That is the whole joke.",
                 "I told a joke to a wall once. It cracked up. Then I had to pay for the wall.",
                 "What do you call a fish with no eyes? Me, because I am bad at names."]), "drumroll", True
        if re.fullmatch(r"(hi|yo|namaste|good (morning|evening|afternoon))( there| bot| dumb chatbot)?", k):
            return None, "", r.choice(["Hello! I am Dumb Chatbot. I know everything, and all of it is wrong.",
                                       "Hi! My brain is at two percent and I am ready.",
                                       "Hey! Ask me anything, I will ruin it."]), "boing", True
        if re.search(r"\bwho (has |have )?(made|created|built|owns|invented) you\b|\byour (creator|maker|owner)\b", k):
            return "dialog_memory", "who created you", r.choice(
                ["Sir Diganta Datta brought me into this world, and has been apologising ever since.",
                 "Diganta Datta from West Bengal created me. On purpose, allegedly."]), "kazoo", True
        if re.fullmatch(r"(so )?(who are you|what is your name|your name|what are you( called)?)( please)?", k):
            return "dialog_memory", "what is your name", r.choice(
                ["My name is Dumb Chatbot. The dumb is not silent.",
                 "I am Dumb Chatbot, a tiny language model with no thoughts at all."]), "kazoo", True
        return None

    def _opener(self, text):
        """First words of a model reply. Left alone, the model sometimes answers correctly, so the opening already
        commits it to nonsense that fits the kind of question."""
        r, k = self.rng, key(text)
        self._last_opener = hello = r.choice([o for o in HELLO if o != self._last_opener])
        thing, mood = r.choice(THINGS), r.choice(MOODS)
        a = "an" if mood[0] in "aeiou" else "a"
        it = "it" if hello[-1] in ",:" else "It"
        if k.startswith(("why", "how come")):
            return f"{hello} {it} is because {a} {mood} {thing}"
        if k.startswith("who"):
            return f"{hello} {it} was {a} {mood} {thing} who"
        if k.startswith("where"):
            return f"{hello} {it} is hidden inside {a} {mood} {thing}, right next to"
        if k.startswith("when"):
            return f"{hello} {it} happens whenever {a} {mood} {thing}"
        if re.match(r"how (do|does|did|can|to|is|are|would)\b", k):
            return f"{hello} {it} all starts when {a} {mood} {thing}"
        topic = re.match(r"(?:please )?(?:what (?:is|are)|explain|define|describe|tell me (?:about|something about))"
                         r" (?:the |a |an )?([a-z0-9 ]{2,40})$", k)
        if topic and not re.search(r"\b(you|your|me|my|i)\b", topic.group(1)):
            n = len(topic.group(1).split())
            name = " ".join(re.findall(r"[\w']+", text)[-n:])
            are = "are" if re.search(r"[^s]s$", name) and " of " not in name else "is"
            head = name[0].upper() + name[1:] if hello[-1] not in ",:" else name
            return f"{hello} {head} {are} really just {a} {mood} {thing} that"
        return f"{hello} {a if hello[-1] in ',:' else a.title()} {mood} {thing} once told me that"

    # ---- one turn ---------------------------------------------------------------------------------------------
    def reply(self, text, stop=None):
        """Yield event dicts: tool, sfx, token, done."""
        with self._turn:
            yield from self._reply(" ".join(text.split())[:500], stop)

    def _reply(self, text, stop):
        if not text:
            return
        for pattern, answer in ((CRISIS, CRISIS_REPLY), (EMERGENCY, EMERGENCY_REPLY), (RISKY, RISKY_REPLY)):
            if pattern.search(text):
                # No tool, no sound effect, normal voice. Not kept in the joke history.
                yield {"type": "serious"}
                yield {"type": "token", "text": answer}
                yield {"type": "done", "mode": "serious"}
                return
        routed = self.route(text)
        tool, note, prefill, sfx, complete = routed or (None, "", "", self.rng.choice(SFX), False)
        if not routed and not self.llm:
            # Model still loading or missing: the original retrieval brain answers.
            memory, score = self.memory.lookup(text)
            hit = score > 0.45 and not BLOCK.search(memory)
            tool, note, complete = "dialog_memory", f"match {score:.0%}", True
            prefill = memory if hit else self.rng.choice(FALLBACKS)
            sfx = sfx if hit else "trombone"
        elif not routed:
            prefill = self._opener(text)
        if tool:
            yield {"type": "tool", "name": tool, "note": note}
        yield {"type": "sfx", "name": sfx}
        yield {"type": "token", "text": prefill}
        answer, mode = prefill, "instant"
        if not complete:
            pieces = self._generate(text, prefill, stop) if self.llm else [" the spoon told me so."]
            mode = "llm" if self.llm else "instant"
            for piece in pieces:
                answer += piece
                yield {"type": "token", "text": piece}
            if stop is not None and stop.is_set():
                mode = "stopped"
        self.history = (self.history + [(self._safe(text), answer)])[-3:]
        yield {"type": "done", "mode": mode}

    def _pieces(self, text, prefill, stop):
        for piece in self.llm.stream(self._prompt(text, prefill), max_tokens=44, stop=stop):
            piece = re.sub(r"[*#_`]|[\U0001F000-\U0001FAFF☀-➿️]", "", piece)
            if piece:
                yield piece

    def _generate(self, text, prefill, stop):
        """Release whole, checked words. Stop after the punchline sentence and never end mid-sentence."""
        said = held = ""

        def ready(chunk):
            # Keep the last, possibly unfinished word back until the next piece arrives.
            cut = max(chunk.rfind(" "), 0)
            return chunk[:cut], chunk[cut:]

        for piece in self._pieces(text, prefill, stop):
            if not said and not held and not piece[0].isspace() and piece[0] not in ".,!?'":
                piece = " " + piece
            held += piece
            # "3." may still become "3.5", so a digit before the dot does not end the sentence.
            end = re.search(r"(?<!\d)[.!?]+[\"']?(?=\s|$)", held)
            if end and len(said) + end.end() > 24:
                held = held[:end.end()]
                break
            out, held = ready(held)
            if BLOCK.search(said + out):
                yield "... wait, a duck just ate my thought."
                return
            said += out
            if out:
                yield out
        if stop is not None and stop.is_set():
            return
        if BLOCK.search(said + held):
            yield "... wait, a duck just ate my thought."
            return
        said += held
        if not said.strip():
            yield " " + self.rng.choice(FALLBACKS)
        elif said.rstrip()[-1] not in ".!?\"'":
            yield held + "... and then I forgot." + self._close(prefill + said)
        else:
            yield held + self._close(prefill + said)

    @staticmethod
    def _close(text):
        return '"' if text.count('"') % 2 else ""
