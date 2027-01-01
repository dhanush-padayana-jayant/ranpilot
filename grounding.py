"""Grounding check: every number in a rationale must come from a tool observation, a tool argument or a configured constant."""
import re

_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def numbers_in(text):
    return [float(x) for x in _NUM.findall(text)]


def _leaves(x, out):
    if isinstance(x, bool):
        return
    if isinstance(x, (int, float)):
        out.append(float(x))
    elif isinstance(x, dict):
        for v in x.values():
            _leaves(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _leaves(v, out)


def evidence_numbers(steps):
    out = []
    for s in steps:
        if s.get("type") == "tool":
            _leaves(s.get("args"), out); _leaves(s.get("observation"), out)
    return out


def ungrounded(text, steps, constants=(), tol=0.06):
    """Numbers in `text` with no matching number (within tol) in the evidence or constants."""
    pool = evidence_numbers(steps) + [float(c) for c in constants]
    return [n for n in numbers_in(text) if not any(abs(n - p) <= tol for p in pool)]
