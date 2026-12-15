"""Rule-based instruction understanding + task decomposition (deterministic grammar, no LLM).
The planner emits *symbolic skill calls only*; it can never produce motor commands."""
from __future__ import annotations
import re
from dataclasses import dataclass, field

COLORS = ["blue", "red", "green", "white"]
NOUNS = {"bottle": "bottle", "water bottle": "bottle", "cup": "cup", "mug": "cup", "plate": "plate", "box": "box", "block": "box",
         "book": "book", "keys": "keys", "laptop": "laptop"}
PLACES = {"kitchen": "kitchen", "living room": "living_room", "table": "table", "counter": "counter", "plate": "plate"}


@dataclass
class Step:
    skill: str
    args: dict = field(default_factory=dict)
    precondition: str = ""
    success: str = ""
    failure: str = ""
    recovery: str = ""
    timeout: float = 60.0


@dataclass
class Plan:
    instruction: str
    steps: list
    clarification: str | None = None


def _find_noun(text):
    for k in sorted(NOUNS, key=len, reverse=True):
        if re.search(rf"\b{k}s?\b", text): return NOUNS[k]
    return None


def _color(text):
    for c in COLORS:
        if re.search(rf"\b{c}\b", text): return c
    return None


def parse(instr: str, memory=None) -> Plan:
    t = instr.lower().strip().rstrip(".!")
    clauses = [c.strip() for c in re.split(r",| and then | then | and ", t) if c.strip()]
    steps, obj, color = [], None, None
    for c in clauses:
        n = _find_noun(c); col = _color(c)
        if re.search(r"\b(go|walk|move|head|navigate)\b.*\b(to|toward)\b", c):
            place = next((v for k, v in PLACES.items() if k in c), None)
            if place: steps.append(Step("navigate", dict(place=place), "map known", f"robot within 0.5 m of {place}",
                                        "path blocked", "replan route, then ask user", 90))
        elif re.search(r"\b(pick|grab|take|get|fetch|retrieve|lift)\b", c):
            if n: obj, color = n, col or color
            steps += [Step("locate", dict(label=obj, color=color), "", "object detected with conf>0.5", "object not found",
                           "re-observe, search other room, ask user", 20),
                      Step("pick", dict(label=obj, color=color), "object located, in reach", "object lifted >6 cm and held",
                           "slip / miss / displaced", "re-localise, adjust grasp, retry (max 2)", 40)]
        elif re.search(r"\b(bring|carry|deliver|take)\b.*\b(to|me)\b", c) or re.search(r"\b(place|put|set|drop)\b", c):
            place = next((v for k, v in PLACES.items() if k in c), "user" if "me" in c else None)
            if place == "user":
                steps += [Step("navigate", dict(place="user"), "object held", "within 0.5 m of user", "path blocked", "replan", 90)]
            elif place:
                if place not in ("plate",) and not any(s.skill == "navigate" and s.args.get("place") == place for s in steps):
                    steps.append(Step("navigate", dict(place=place), "object held", f"near {place}", "path blocked", "replan", 90))
                steps.append(Step("place", dict(target=place), "object held, target surface found",
                                  "object resting on target, hand released", "object dropped / unstable", "stop safely, ask user", 40))
        elif re.search(r"\b(find|locate|where)\b", c):
            if n: obj, color = n, col or color
            steps.append(Step("locate", dict(label=obj, color=color), "", "object detected", "not found", "search, ask user", 40))
    if not steps: return Plan(instr, [], "I did not understand that instruction. Could you rephrase it?")
    clar = None
    if memory is not None:
        for s in steps:
            if s.skill in ("pick", "locate") and s.args.get("label"):
                cands = [o for o in memory.find(label=s.args["label"] if s.args["label"] != "bottle" else "bottle")]
                if s.args.get("color"): cands = [o for o in cands if s.args["color"] in o.label] or cands
                if len(cands) > 1 and not s.args.get("color"):
                    clar = f"I see {len(cands)} objects matching '{s.args['label']}'. Which one do you mean?"; break
                if len(cands) == 0 and s.skill == "pick":
                    clar = f"I have not seen a {s.args['label']} yet; I will search for it first."
    return Plan(instr, steps, clar)
