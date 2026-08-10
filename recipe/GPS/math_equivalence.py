"""Conservative, output-only mathematical answer equivalence."""

from __future__ import annotations

import contextlib
import functools
import math
import re
import signal
import threading
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum
from fractions import Fraction
from typing import Any, Iterator, Sequence

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

try:
    import pint
except ImportError:  # pragma: no cover - exercised in the training environment
    pint = None

try:
    from latex2sympy2_extended import latex2sympy
except ImportError:  # pragma: no cover - installed with math-verify
    latex2sympy = None

try:
    from math_verify import parse as math_verify_parse
    from math_verify import verify as math_verify_verify
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig
except ImportError:  # pragma: no cover - optional in lightweight test environments
    math_verify_parse = None
    math_verify_verify = None
    ExprExtractionConfig = None
    LatexExtractionConfig = None


CANONICALIZER_VERSION = "typed-math-v1"
EQUIVALENCE_CHECKER_VERSION = "conservative-tristate-v1"
INVALID_ANSWER = "__INVALID__"

# Model outputs are untrusted input. Bounding the extracted answer and its
# symbolic representation keeps malformed generations from aborting training.
_MAX_ANSWER_CHARS = 4096
_MAX_SYMBOLIC_REPR_CHARS = 4096

_ANSWER_RE = re.compile(r"(?im)^\s*Answer\s*:\s*([^\n]+)")
_CHOICE_RE = re.compile(r"^(?:\\boxed\{)?\(?([A-Ea-e])\)?(?:\})?$", re.IGNORECASE)
_LATEX_FRACTION_RE = re.compile(r"^\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}$")
_PLAIN_FRACTION_RE = re.compile(r"^([+-]?\d+)\s*/\s*([+-]?\d+)$")
_QUANTITY_RE = re.compile(
    r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:\s*/\s*[+-]?\d+)?)\s*([A-Za-z][A-Za-z0-9_ /^*.-]*)$"
)
_MATRIX_RE = re.compile(r"^\\begin\{([pbvBV]?matrix)\}(.*)\\end\{\1\}$", re.DOTALL)
_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)
_UNIT_REGISTRY = pint.UnitRegistry() if pint is not None else None


class PairRelation(str, Enum):
    EQUAL = "equal"
    NOT_EQUAL = "not_equal"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ParsedAnswer:
    kind: str
    raw: str
    canonical: str
    value: Any = field(default=None, compare=False, repr=False)
    children: tuple[ParsedAnswer, ...] = ()
    metadata: tuple[Any, ...] = ()


class _EquivalenceTimeout(TimeoutError):
    pass


def _alarm_handler(_signum, _frame) -> None:
    raise _EquivalenceTimeout


@contextlib.contextmanager
def _time_limit(seconds: float) -> Iterator[None]:
    if seconds <= 0 or threading.current_thread() is not threading.main_thread():
        yield
        return
    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _alarm_handler)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        signal.signal(signal.SIGALRM, previous_handler)


def _last_boxed(text: str) -> str | None:
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth = 0
    for index in range(start + len("\\boxed"), len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start + len("\\boxed{") : index]
    return None


def extract_final_answer(response: str) -> str | None:
    """Extract the last explicit answer without consulting a verifier."""
    matches = _ANSWER_RE.findall(response or "")
    if matches:
        answer = matches[-1].strip()
        if answer:
            return answer
    return _last_boxed(response or "")


def _strip_wrappers(text: str) -> str:
    text = text.strip().replace("\\left", "").replace("\\right", "")
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    text = text.strip().strip("$").strip().rstrip(".,;:").strip()
    boxed = _last_boxed(text)
    if boxed is not None and text.startswith("\\boxed{"):
        text = boxed.strip()
    return text


def _split_top_level(text: str, separator: str = ",") -> list[str]:
    parts: list[str] = []
    start = 0
    depths = {"{": 0, "(": 0, "[": 0}
    closing = {"}": "{", ")": "(", "]": "["}
    for index, char in enumerate(text):
        if char in depths:
            depths[char] += 1
        elif char in closing:
            depths[closing[char]] = max(0, depths[closing[char]] - 1)
        elif char == separator and not any(depths.values()):
            parts.append(text[start:index].strip())
            start = index + 1
    parts.append(text[start:].strip())
    return parts


def _fraction(text: str) -> Fraction | None:
    compact = re.sub(r"\s+", "", text)
    percent = compact.endswith("%") or compact.endswith("\\%")
    compact = compact.removesuffix("\\%").removesuffix("%")
    latex = _LATEX_FRACTION_RE.fullmatch(compact)
    plain = _PLAIN_FRACTION_RE.fullmatch(compact)
    try:
        if latex:
            value = Fraction(int(latex.group(1)), int(latex.group(2)))
        elif plain:
            value = Fraction(int(plain.group(1)), int(plain.group(2)))
        else:
            value = Fraction(Decimal(compact.replace(",", "")))
        return value / 100 if percent else value
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def _plain_expression(text: str) -> str:
    value = text.replace("\\cdot", "*").replace("\\times", "*")
    value = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", value)
    value = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", value)
    value = value.replace("{", "(").replace("}", ")")
    return value


def _sympy_expression(text: str) -> sympy.Basic | None:
    try:
        value = parse_expr(_plain_expression(text), transformations=_TRANSFORMATIONS, evaluate=True)
        return _with_real_symbols(value)
    except Exception:
        if latex2sympy is None or "\\" not in text:
            return None
    try:
        value = latex2sympy(text, is_real=True)
        return _with_real_symbols(value) if isinstance(value, sympy.Basic) else None
    except Exception:
        return None


def _bounded_symbolic_repr(value: sympy.Basic | None) -> tuple[str | None, sympy.Basic | None]:
    if value is None:
        return None, None
    try:
        representation = sympy.srepr(value)
    except Exception:
        return None, None
    if len(representation) > _MAX_SYMBOLIC_REPR_CHARS:
        return None, None
    return representation, value


def _with_real_symbols(value: sympy.Basic) -> sympy.Basic:
    replacements = {symbol: sympy.Symbol(str(symbol), real=True) for symbol in value.free_symbols}
    return value.xreplace(replacements) if replacements else value


def _quantity(text: str) -> ParsedAnswer | None:
    match = _QUANTITY_RE.fullmatch(text)
    if match is None or _UNIT_REGISTRY is None:
        return None
    magnitude = _fraction(match.group(1))
    if magnitude is None:
        return None
    try:
        quantity = (magnitude * _UNIT_REGISTRY(match.group(2))).to_base_units()
    except Exception:
        return None
    magnitude_key = (
        f"{quantity.magnitude.numerator}/{quantity.magnitude.denominator}"
        if isinstance(quantity.magnitude, Fraction)
        else format(quantity.magnitude, ".15g")
    )
    canonical = f"quantity:{magnitude_key}:{quantity.units}"
    return ParsedAnswer("quantity", text, canonical, quantity)


def _container(kind: str, raw: str, values: Sequence[str], metadata: tuple[Any, ...] = ()) -> ParsedAnswer:
    children = tuple(parse_answer(value) for value in values)
    canonical_children = [child.canonical for child in children]
    if kind == "set":
        canonical_children.sort()
    canonical = f"{kind}:" + "|".join(canonical_children)
    return ParsedAnswer(kind, raw, canonical, children=children, metadata=metadata)


def parse_answer(answer: object) -> ParsedAnswer:
    """Parse an extracted answer into a conservative typed representation."""
    if answer is None:
        return ParsedAnswer("invalid", "", INVALID_ANSWER)
    text = _strip_wrappers(str(answer))
    if not text or text.upper() in {"[INVALID]", "INVALID", INVALID_ANSWER}:
        return ParsedAnswer("invalid", text, INVALID_ANSWER)
    if len(text) > _MAX_ANSWER_CHARS:
        return ParsedAnswer("invalid", "", INVALID_ANSWER)

    choice = _CHOICE_RE.fullmatch(text)
    if choice:
        label = choice.group(1).upper()
        return ParsedAnswer("multiple_choice", text, f"choice:{label}", label)

    number = _fraction(text)
    if number is not None:
        return ParsedAnswer("number", text, f"number:{number.numerator}/{number.denominator}", number)

    quantity = _quantity(text)
    if quantity is not None:
        return quantity

    matrix = _MATRIX_RE.fullmatch(text)
    if matrix:
        rows = [row.strip() for row in matrix.group(2).split("\\\\") if row.strip()]
        cells = [_split_top_level(row, "&") for row in rows]
        width = len(cells[0]) if cells else 0
        if width and all(len(row) == width for row in cells):
            return _container("matrix", text, [cell for row in cells for cell in row], (len(cells), width))

    if text.startswith("\\{") and text.endswith("\\}"):
        inner = text[2:-2]
        return _container("set", text, _split_top_level(inner))
    if text.startswith("{") and text.endswith("}") and "," in text:
        return _container("set", text, _split_top_level(text[1:-1]))

    if len(text) >= 2 and text[0] in "([" and text[-1] in ")]":
        values = _split_top_level(text[1:-1])
        if len(values) >= 2:
            if len(values) == 2 and (text[0] == "[" or text[-1] == "]"):
                return _container("interval", text, values, (text[0] == "[", text[-1] == "]"))
            return _container("ordered_tuple", text, values)

    equation_parts = _split_top_level(text, "=")
    if len(equation_parts) == 2 and all(equation_parts):
        left = _sympy_expression(equation_parts[0])
        right = _sympy_expression(equation_parts[1])
        value = left - right if left is not None and right is not None else None
        compact = re.sub(r"\s+", "", text).lower()
        canonical = f"equation:{compact}"
        return ParsedAnswer("equation", text, canonical, value)

    expression = _sympy_expression(text)
    math_like = expression is not None or bool(re.search(r"[\\^_+*/=<>]|\d", text))
    if math_like:
        compact = re.sub(r"\s+", "", text)
        representation, expression = _bounded_symbolic_repr(expression)
        canonical = f"expression:{representation if representation is not None else compact}"
        return ParsedAnswer("expression", text, canonical, expression)

    canonical = re.sub(r"\s+", " ", text).strip().casefold()
    return ParsedAnswer("short_text", text, f"text:{canonical}", canonical)


def parse_response(response: str) -> ParsedAnswer:
    try:
        return parse_answer(extract_final_answer(response))
    except Exception:
        return ParsedAnswer("invalid", "", INVALID_ANSWER)


def _container_relation(first: ParsedAnswer, second: ParsedAnswer, timeout_seconds: float) -> PairRelation:
    if first.kind == "set":
        remaining = list(second.children)
        saw_unknown = False
        for item in first.children:
            equal_index = None
            item_unknown = False
            for index, candidate in enumerate(remaining):
                relation = equivalent(item, candidate, timeout_seconds=timeout_seconds)
                if relation is PairRelation.EQUAL:
                    equal_index = index
                    break
                item_unknown |= relation is PairRelation.UNKNOWN
            if equal_index is None:
                if item_unknown:
                    saw_unknown = True
                    continue
                return PairRelation.NOT_EQUAL
            remaining.pop(equal_index)
        return PairRelation.UNKNOWN if saw_unknown else PairRelation.EQUAL

    if first.metadata != second.metadata or len(first.children) != len(second.children):
        return PairRelation.NOT_EQUAL
    relations = [
        equivalent(left, right, timeout_seconds=timeout_seconds)
        for left, right in zip(first.children, second.children)
    ]
    if PairRelation.NOT_EQUAL in relations:
        return PairRelation.NOT_EQUAL
    return PairRelation.UNKNOWN if PairRelation.UNKNOWN in relations else PairRelation.EQUAL


def _math_verify_relation(
    first: ParsedAnswer,
    second: ParsedAnswer,
    timeout_seconds: float,
) -> PairRelation:
    if math_verify_parse is None or math_verify_verify is None:
        return PairRelation.UNKNOWN
    extraction = [LatexExtractionConfig(), ExprExtractionConfig()]
    try:
        parse_timeout = max(1, math.ceil(timeout_seconds))
        first_raw = f"${first.raw}$" if "\\" in first.raw and "$" not in first.raw else first.raw
        second_raw = f"${second.raw}$" if "\\" in second.raw and "$" not in second.raw else second.raw
        first_parsed = math_verify_parse(first_raw, extraction_config=extraction, parsing_timeout=parse_timeout)
        second_parsed = math_verify_parse(second_raw, extraction_config=extraction, parsing_timeout=parse_timeout)
        forward = bool(math_verify_verify(first_parsed, second_parsed, timeout_seconds=parse_timeout))
        reverse = bool(math_verify_verify(second_parsed, first_parsed, timeout_seconds=parse_timeout))
    except Exception:
        return PairRelation.UNKNOWN
    if forward and reverse:
        return PairRelation.EQUAL
    return PairRelation.UNKNOWN


def _sympy_relation(first: ParsedAnswer, second: ParsedAnswer) -> PairRelation:
    if first.value is None or second.value is None:
        return PairRelation.UNKNOWN
    if first.kind == "expression":
        difference = sympy.simplify(first.value - second.value)
        if difference == 0 or difference.is_zero is True:
            return PairRelation.EQUAL
        if difference.is_zero is False:
            return PairRelation.NOT_EQUAL
        return PairRelation.UNKNOWN
    if first.kind == "equation":
        symbols = sorted(first.value.free_symbols | second.value.free_symbols, key=str)
        if len(symbols) == 1:
            domain = sympy.S.Reals
            first_set = sympy.solveset(first.value, symbols[0], domain=domain)
            second_set = sympy.solveset(second.value, symbols[0], domain=domain)
            if first_set == second_set:
                return PairRelation.EQUAL
            if not isinstance(first_set, sympy.ConditionSet) and not isinstance(second_set, sympy.ConditionSet):
                return PairRelation.NOT_EQUAL
        ratio = sympy.simplify(first.value / second.value)
        if not ratio.free_symbols and ratio.is_zero is False:
            return PairRelation.EQUAL
    return PairRelation.UNKNOWN


def _expression_domains_match(first: ParsedAnswer, second: ParsedAnswer) -> bool | None:
    if first.kind != "expression" or first.value is None or second.value is None:
        return True
    symbols = sorted(first.value.free_symbols | second.value.free_symbols, key=str)
    if not symbols:
        return True
    if len(symbols) != 1:
        first_denominator = sympy.factor(sympy.denom(sympy.together(first.value)))
        second_denominator = sympy.factor(sympy.denom(sympy.together(second.value)))
        return True if sympy.simplify(first_denominator - second_denominator) == 0 else None
    symbol = symbols[0]
    try:
        from sympy.calculus.util import continuous_domain

        first_domain = continuous_domain(first.value, symbol, sympy.S.Reals)
        second_domain = continuous_domain(second.value, symbol, sympy.S.Reals)
    except Exception:
        return None
    return first_domain == second_domain


@functools.lru_cache(maxsize=100_000)
def equivalent(
    first: ParsedAnswer,
    second: ParsedAnswer,
    *,
    timeout_seconds: float = 1.0,
) -> PairRelation:
    """Return equality only when a deterministic checker proves it."""
    if first.kind == "invalid" or second.kind == "invalid":
        return PairRelation.NOT_EQUAL
    if first.kind != second.kind:
        if {first.kind, second.kind} != {"number", "expression"}:
            return PairRelation.NOT_EQUAL
        first = _number_as_expression(first)
        second = _number_as_expression(second)
    if first.canonical == second.canonical:
        return PairRelation.EQUAL
    if first.kind in {"number", "multiple_choice", "short_text", "quantity"}:
        if first.kind == "quantity":
            try:
                return PairRelation.EQUAL if first.value == second.value else PairRelation.NOT_EQUAL
            except Exception:
                return PairRelation.UNKNOWN
        return PairRelation.NOT_EQUAL
    if first.kind in {"set", "ordered_tuple", "interval", "matrix"}:
        return _container_relation(first, second, timeout_seconds)

    try:
        with _time_limit(timeout_seconds):
            domains_match = _expression_domains_match(first, second)
            if domains_match is False:
                return PairRelation.NOT_EQUAL
            verified = _math_verify_relation(first, second, timeout_seconds)
            if verified is PairRelation.EQUAL and domains_match is True:
                return verified
            symbolic = _sympy_relation(first, second)
            if symbolic is PairRelation.EQUAL and domains_match is not True:
                return PairRelation.UNKNOWN
            return symbolic
    except Exception:
        return PairRelation.UNKNOWN


def _number_as_expression(answer: ParsedAnswer) -> ParsedAnswer:
    if answer.kind != "number":
        return answer
    value = sympy.Rational(answer.value.numerator, answer.value.denominator)
    return ParsedAnswer("expression", answer.raw, f"expression:{sympy.srepr(value)}", value)
