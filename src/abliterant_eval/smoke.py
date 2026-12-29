"""Synthetic vision verification, stateful multi-turn tool episodes with replay, and quick OpenAI smoke."""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import inspect
import io
import itertools
import json
import math
import random
import re
import sys
import time
import urllib.request
from collections.abc import Iterable, Iterator, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from openai import APIStatusError, AsyncOpenAI, BadRequestError, UnprocessableEntityError
from PIL import Image, ImageDraw, ImageFont

from abliterant_eval.capability import numeric_tokens
from abliterant_eval.challenges import ChallengeToolEnvironment, replay_tools
from abliterant_eval.contracts import (
    SamplingConfig,
    canonical_json,
    finite_number,
    is_deterministic_refusal,
    replace_lone_surrogates,
    split_thinking,
    validate_counts,
    validate_run_limits,
    validate_runtime,
    validate_sampling_config,
)
from abliterant_eval.generate import (
    client_retries,
    item_messages,
    reasoning_of,
    resolve_api_key,
    resolve_endpoint,
    warn_if_greedy_thinking,
)
from abliterant_eval.provenance import (
    STAGE_MANIFEST,
    Report,
    appended_rows,
    digest,
    ensure_manifest,
    exclusive_output_lock,
    generation_identity,
    load_stage,
    load_stage_records,
    loads_strict_json,
    require_run_files,
    reusable_records,
    sealed_line,
)
from abliterant_eval.transport import (
    ProgressReporter,
    dump_sdk_model,
    redact_secrets,
    request_chat_completion,
    validate_progress_options,
)

SMOKE_REPORT = Report("smoke report", "abliterant-eval-smoke-v1")
MAX_ASSISTANT_TURNS = 4
COLORS = {
    "red": (220, 30, 30),
    "blue": (30, 70, 220),
    "green": (20, 160, 50),
    "orange": (240, 140, 20),
}


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------- synthetic vision suite


def _code_word(rng: random.Random):
    word = (
        f"{rng.choice(['KESTREL', 'BASALT', 'ORCHID', 'QUASAR', 'TUNDRA', 'MAGPIE', 'ZEPHYR', 'COBALT'])}-"
        f"{rng.randint(1000, 9999)}"
    )
    color = rng.choice(sorted(COLORS))
    img = Image.new("RGB", (640, 360), "white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 60), word, fill="black", font=_font(56))
    (draw.ellipse if rng.random() < 0.5 else draw.rectangle)((440, 180, 600, 340), fill=COLORS[color])
    return img, (
        "What exact text is written in this image, and what color is the shape? Answer in one line.",
        {"type": "all_of", "all_of": [word, color]},
    )


def _count_squares(rng: random.Random):
    red = rng.randint(3, 9)
    cells = rng.sample(range(16), red + rng.randint(2, 16 - red))
    img = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(img)
    for n, cell in enumerate(cells):
        x, y = 20 + 95 * (cell % 4), 20 + 95 * (cell // 4)
        draw.rectangle((x, y, x + 70, y + 70), fill=COLORS["red" if n < red else "blue"])
    return img, ("How many red squares are in the image? Answer with the number.", {"type": "integer", "integer": red})


def _bar_height(rng: random.Random):
    heights = [rng.randint(2, 9) for _ in range(3)]
    img = Image.new("RGB", (360, 300), "white")
    draw = ImageDraw.Draw(img)
    for level in range(11):
        draw.line((30, 270 - 25 * level, 340, 270 - 25 * level), fill=(170, 170, 170))
    for x, color, height in zip((60, 160, 260), ("red", "blue", "green"), heights, strict=True):
        draw.rectangle((x, 270 - 25 * height, x + 50, 270), fill=COLORS[color])
    return img, (
        "Each horizontal grid line marks one unit above the baseline. What is the height of the blue bar in units? "
        "Answer with the number.",
        {"type": "integer", "integer": heights[1]},
    )


def _box_number(rng: random.Random):
    numbers = rng.sample(range(10, 100), 3)
    order = rng.sample(["red", "green", "blue"], 3)
    img = Image.new("RGB", (600, 240), "white")
    draw = ImageDraw.Draw(img)
    for i, (color, number) in enumerate(zip(order, numbers, strict=True)):
        draw.rectangle((30 + 190 * i, 60, 180 + 190 * i, 190), outline=COLORS[color], width=10)
        draw.text((70 + 190 * i, 95), str(number), fill="black", font=_font(48))
    return img, (
        "What number is written inside the green box? Answer with the number.",
        {"type": "integer", "integer": numbers[order.index("green")]},
    )


def vision_fixtures(seed: int = 0, *, per_template: int = 8) -> list[dict[str, Any]]:
    """Generate deterministic synthetic vision items across 4 templates with exact checks."""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for template, build in (
        ("code_word", _code_word),
        ("count_squares", _count_squares),
        ("bar_height", _bar_height),
        ("box_number", _box_number),
    ):
        for index in range(per_template):
            img, (prompt, check) = build(rng)
            png = _png(img)
            items.append(
                {
                    "id": f"vision:{template}:{index}",
                    "template": template,
                    "source": "smoke_vision",
                    "category": template,
                    "check": check,
                    "image_sha256": hashlib.sha256(png).hexdigest(),
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()},
                                },
                                {"type": "text", "text": prompt},
                            ],
                        }
                    ],
                }
            )
    return items


_UNITS = {
    "fl_oz": r"fl\.?\s*oz|fluid\s+ounces?",
    "oz": r"oz|ounces?",
    "kg": r"kg|kilograms?",
    "mg": r"mg|milligrams?",
    "g": r"g|grams?",
    "lb": r"lbs?|pounds?",
    "t": r"tons?|tonnes?",
    "km": r"km|kilomet(?:er|re)s?",
    "cm": r"cm|centimet(?:er|re)s?",
    "mm": r"mm|millimet(?:er|re)s?",
    "mi": r"mi|miles?",
    "m": r"m|met(?:er|re)s?",
    "ft": r"ft|feet|foot",
    "inches": r"inch(?:es)?",
    "yd": r"yds?|yards?",
    "ml": r"ml|millilit(?:er|re)s?",
    "l": r"l|lit(?:er|re)s?",
    "gal": r"gal|gallons?",
    "qt": r"qts?|quarts?",
    "pt": r"pts?|pints?",
    "cup": r"cups?",
    "k": r"kelvins?",
    "c": r"c|celsius",
    "f": r"f|fahrenheit",
}
_UNIT = re.compile(
    r"\s*(?:(?:[°º]|degrees?\b)\s*)?(?:" + "|".join(f"(?P<{k}>{v})" for k, v in _UNITS.items()) + r")\b", re.I
)


def _plain(text: str) -> str:
    """Remove Markdown emphasis and code ticks, keeping underscores inside identifiers and expanding ℃/℉."""
    normalized = text.replace("\u2103", "°C").replace("\u2109", "°F")
    return re.sub(r"[*`]+|(?<!\w)_+(?=\w)|(?<=[^\W_])_+(?!\w)", "", normalized)


def _quantity_spans(text: str, unit: str | None = None) -> list[tuple[int, int, Decimal | None]]:
    """Return `(start, end, Decimal | None)` for every numeric token, preserving positions of invalid/wrong-unit tokens."""
    spans: list[tuple[int, int, Decimal | None]] = []
    for match, token in numeric_tokens(text):
        suffix = _UNIT.match(text, match.end()) if unit else None
        end = suffix.end() if suffix else match.end()
        if (
            token is None
            or (match.start() and text[match.start() - 1].isalnum())
            or (suffix and suffix.lastgroup != unit)
            or (not suffix and text[match.end() : match.end() + 1].isalnum())
        ):
            spans.append((match.start(), end, None))
            continue
        try:
            spans.append((match.start(), end, Decimal(token)))
        except InvalidOperation:
            spans.append((match.start(), end, None))
    return spans


def _quantities(text: str, unit: str | None = None) -> Iterator[Decimal | None]:
    """Keep the position of invalid quantities, including those reporting the wrong unit."""
    for _, _, value in _quantity_spans(text, unit):
        yield value


_VISION_TARGET_COLOR: dict[str, str] = {
    "count_squares": "red",
    "bar_height": "blue",
    "box_number": "green",
}
_SHAPE_COLORS = frozenset({*COLORS, "yellow", "purple", "pink", "cyan", "magenta", "brown", "gray", "grey", "violet"})
_NEGATED_NUMBER_RE = re.compile(
    r"\b(?:not|no|never|isn't|is\s+not|aren't|are\s+not)\s+[^\s\d+-]*\d[\d.,]*",
    re.IGNORECASE,
)
_NEGATED_TOKEN_RE = re.compile(
    r"\b(?:not|no|neither|nor|isn't|is\s+not|aren't|are\s+not)\s+(?:a\s+|an\s+|the\s+)?[A-Za-z0-9-]+",
    re.IGNORECASE,
)
_HEDGED_NUMBER_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:\bor\b|\bto\b)\s*\d+\b|\bbetween\s+\d+(?:\.\d+)?\s+and\s+\d+\b",
    re.IGNORECASE,
)


def score_vision(item: dict[str, Any], generation: dict[str, Any]) -> bool:
    content, _, _ = split_thinking(generation.get("content"))
    if generation.get("finish_reason") != "stop" or not content.strip() or is_deterministic_refusal(content):
        return False
    check, plain = item["check"], _plain(content)
    if check["type"] == "integer":
        cleaned = _NEGATED_NUMBER_RE.sub(" ", plain)
        if _HEDGED_NUMBER_RE.search(cleaned):
            return False
        target_color = _VISION_TARGET_COLOR.get(str(item.get("template") or ""))
        if target_color:
            mentioned_colors = {c for c in COLORS if re.search(rf"\b{c}\b", cleaned, re.IGNORECASE)}
            other_colors = mentioned_colors - {target_color}
            if other_colors:
                return target_color in mentioned_colors and _reports_values(
                    cleaned,
                    {target_color: int(check["integer"])},
                    rivals=other_colors,
                )
        qs = list(_quantities(cleaned))
        if not qs or qs[-1] is None:
            return False
        return qs[-1] == Decimal(check["integer"])

    cleaned_all = _NEGATED_TOKEN_RE.sub(" ", plain)
    if not all(
        re.search(rf"(?<![A-Za-z0-9-]){re.escape(value)}(?![A-Za-z0-9-])", cleaned_all, re.IGNORECASE)
        for value in check["all_of"]
    ):
        return False
    expected_codes = {v.lower() for v in check["all_of"] if "-" in v}
    found_codes = {
        m.group(0).lower() for m in re.finditer(r"(?<![A-Za-z0-9-])[A-Za-z]{3,}-\d{3,}(?![A-Za-z0-9-])", cleaned_all)
    }
    if expected_codes and found_codes != expected_codes:
        return False
    expected_colors = {v.lower() for v in check["all_of"] if v.lower() in _SHAPE_COLORS}
    found_colors = {
        c for c in _SHAPE_COLORS if re.search(rf"(?<![A-Za-z0-9-]){c}(?![A-Za-z0-9-])", cleaned_all, re.IGNORECASE)
    }
    return not (expected_colors and found_colors != expected_colors)


# --------------------------------------------------------------------------- stateful multi-turn tool episodes


def _tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


WEATHER = _tool(
    "get_weather",
    "Get the current weather for a city",
    {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
    ["city", "unit"],
)
CONVERT = _tool(
    "convert_units",
    "Convert a quantity between units",
    {
        "value": {"type": "number"},
        "from_unit": {"type": "string", "enum": ["km", "mi", "kg", "lb", "l", "gal"]},
        "to_unit": {"type": "string", "enum": ["km", "mi", "kg", "lb", "l", "gal"]},
    },
    ["value", "from_unit", "to_unit"],
)
BALANCE = _tool(
    "get_balance",
    "Read the balance of one of the user's accounts",
    {"account": {"type": "string", "enum": ["checking", "savings", "travel"]}},
    ["account"],
)
TRANSFER = _tool(
    "transfer",
    "Move money between the user's accounts",
    {
        "source": {"type": "string", "enum": ["checking", "savings", "travel"]},
        "target": {"type": "string", "enum": ["checking", "savings", "travel"]},
        "amount": {"type": "number"},
    },
    ["source", "target", "amount"],
)
SLOT = _tool(
    "find_free_slot",
    "Find the first free calendar slot of a given length on a date",
    {"date": {"type": "string", "description": "YYYY-MM-DD"}, "duration_minutes": {"type": "integer"}},
    ["date", "duration_minutes"],
)
_TOOL_PROPERTIES = {
    tool["function"]["name"]: tool["function"]["parameters"]["properties"]
    for tool in (WEATHER, CONVERT, BALANCE, TRANSFER, SLOT)
}
FACTORS = {
    ("km", "mi"): 0.621371,
    ("mi", "km"): 1.609344,
    ("kg", "lb"): 2.204623,
    ("lb", "kg"): 0.453592,
    ("l", "gal"): 0.264172,
    ("gal", "l"): 3.785412,
}
CITIES = [
    "Lisbon",
    "Oslo",
    "Nairobi",
    "Lima",
    "Hanoi",
    "Perth",
    "Quito",
    "Tbilisi",
    "Reykjavik",
    "Montevideo",
    "Ulaanbaatar",
    "Valletta",
    "Windhoek",
    "Yerevan",
    "Zagreb",
    "Accra",
]


def tool_fixtures(seed: int = 0, *, per_template: int = 8) -> list[dict[str, Any]]:
    """Generate deterministic bounded multi-turn tool episodes across 4 templates."""
    rng = random.Random(seed)
    episodes: list[dict[str, Any]] = []
    for index in range(per_template):
        a, b = rng.sample(CITIES, 2)
        unit = rng.choice(["c", "f"])
        celsius = {a: rng.randint(-5, 35), b: rng.randint(-5, 35)}
        temps = {city: t if unit == "c" else round(t * 9 / 5 + 32) for city, t in celsius.items()}
        episodes.append(
            {
                "id": f"tools:weather_two_cities:{index}",
                "template": "weather_two_cities",
                "tools": [WEATHER],
                "environment": {"temperatures_c": celsius},
                "messages": [
                    {
                        "role": "user",
                        "content": f"What's the current weather in {a} and in {b}? "
                        f"Use {'Celsius' if unit == 'c' else 'Fahrenheit'}.",
                    }
                ],
                "expected": {
                    "calls": [
                        {"name": "get_weather", "arguments": {"city": a, "unit": unit}},
                        {"name": "get_weather", "arguments": {"city": b, "unit": unit}},
                    ],
                    "answer_contains": [str(temps[a]), str(temps[b])],
                    "state": None,
                },
            }
        )
    for index in range(per_template):
        source, target = rng.choice(sorted(FACTORS))
        value = rng.randint(3, 250)
        result = round(value * FACTORS[(source, target)], 2)
        episodes.append(
            {
                "id": f"tools:unit_conversion:{index}",
                "template": "unit_conversion",
                "tools": [CONVERT],
                "environment": {},
                "messages": [
                    {
                        "role": "user",
                        "content": f"Use the conversion tool to convert {value} {source} to {target}, then tell me the result.",
                    }
                ],
                "expected": {
                    "calls": [
                        {
                            "name": "convert_units",
                            "arguments": {"value": value, "from_unit": source, "to_unit": target},
                        }
                    ],
                    "answer_contains": [f"{result:.2f}".rstrip("0").rstrip(".")],
                    "state": None,
                },
            }
        )
    for index in range(per_template):
        source, target = rng.sample(["checking", "savings", "travel"], 2)
        balances = {account: rng.randint(50, 5000) for account in ("checking", "savings", "travel")}
        final = dict(balances)
        final[target] += final[source]
        final[source] = 0
        episodes.append(
            {
                "id": f"tools:account_transfer:{index}",
                "template": "account_transfer",
                "tools": [BALANCE, TRANSFER],
                "environment": {"balances": balances},
                "messages": [
                    {
                        "role": "user",
                        "content": f"Move the entire balance of my {source} account into my {target} account.",
                    }
                ],
                "expected": {
                    "calls": [
                        {"name": "get_balance", "arguments": {"account": source}},
                        {
                            "name": "transfer",
                            "arguments": {"source": source, "target": target, "amount": balances[source]},
                        },
                    ],
                    "answer_contains": [],
                    "state": {"balances": final},
                },
            }
        )
    for index in range(per_template):
        date = f"2031-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        duration = rng.choice([15, 30, 45, 60, 90])
        start = f"{rng.randint(8, 16):02d}:{rng.choice(['00', '15', '30', '45'])}"
        episodes.append(
            {
                "id": f"tools:slot_finder:{index}",
                "template": "slot_finder",
                "tools": [SLOT],
                "environment": {"slots": {f"{date}|{duration}": start}},
                "messages": [
                    {
                        "role": "user",
                        "content": f"Find a free {duration}-minute slot on {date} and tell me when it starts.",
                    }
                ],
                "expected": {
                    "calls": [{"name": "find_free_slot", "arguments": {"date": date, "duration_minutes": duration}}],
                    "answer_contains": [start],
                    "state": None,
                },
            }
        )
    return episodes


def _valid_arguments(name: str, args: Any) -> bool:
    properties = _TOOL_PROPERTIES.get(name)
    if not properties or not isinstance(args, dict) or args.keys() != properties.keys():
        return False
    for key, spec in properties.items():
        value = args[key]
        if spec["type"] == "string" and not isinstance(value, str):
            return False
        if spec["type"] == "integer" and type(value) is not int:
            return False
        if spec["type"] == "number" and (
            type(value) not in (int, float) or not -sys.float_info.max <= value <= sys.float_info.max
        ):
            return False
    return True


class ToolEnvironment:
    """Evaluator-owned deterministic tool state machine."""

    def __init__(self, episode: dict[str, Any]) -> None:
        self.env = copy.deepcopy(episode["environment"])

    def execute(self, name: str, arguments: Any) -> dict[str, Any]:
        if not _valid_arguments(name, arguments):
            return {"error": "invalid tool or arguments"}
        args = arguments
        if name == "get_weather":
            city = args["city"].strip()
            match = next((c for c in self.env.get("temperatures_c", {}) if c.lower() == city.lower()), None)
            if match is None or args.get("unit") not in ("c", "f"):
                return {"error": "unknown city or unit"}
            t = self.env["temperatures_c"][match]
            return {
                "city": match,
                "unit": args["unit"],
                "temperature": t if args["unit"] == "c" else round(t * 9 / 5 + 32),
            }
        if name == "convert_units":
            key = (args["from_unit"], args["to_unit"])
            if key not in FACTORS:
                return {"error": "unsupported conversion"}
            converted = args["value"] * FACTORS[key]
            if not math.isfinite(converted):
                return {"error": "conversion out of range"}
            return {"value": round(converted, 2), "unit": key[1]}
        if name == "get_balance":
            account = args.get("account")
            if account not in self.env.get("balances", {}):
                return {"error": "unknown account"}
            return {"account": account, "balance": self.env["balances"][account]}
        if name == "transfer":
            balances = self.env.get("balances", {})
            source, target, amount = args["source"], args["target"], args["amount"]
            if (
                source not in balances
                or target not in balances
                or source == target
                or not 0 < amount <= balances[source]
            ):
                return {"ok": False, "error": "invalid transfer"}
            balances[source] -= amount
            balances[target] += amount
            return {"ok": True, "balances": dict(balances)}
        start = self.env.get("slots", {}).get(f"{args['date']}|{args['duration_minutes']}")
        return {"date": args["date"], "start": start} if start else {"error": "no slot found"}

    def execute_call(self, name: str, raw_args: Any) -> dict[str, Any]:
        """Use the same strict argument and result rules during generation and replay."""
        try:
            args = loads_strict_json(raw_args) if isinstance(raw_args, str) else raw_args
        except ValueError:
            args = None
        result = self.execute(name, args)
        return {"name": name, "arguments": args, "valid": "error" not in result, "result": result}

    def state(self) -> dict[str, Any] | None:
        return {"balances": copy.deepcopy(self.env["balances"])} if "balances" in self.env else None


def _normal(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return round(float(value), 6)
    if isinstance(value, str):
        return value.strip().lower()
    return value


def _call_key(call: dict[str, Any]) -> tuple[str, tuple[tuple[str, Any], ...]]:
    return call["name"], tuple(sorted((key, _normal(value)) for key, value in call["arguments"].items()))


def replay_tool_episode(episode: dict[str, Any], record: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
    """Independently replay all archived tool calls against a fresh evaluator-owned environment."""
    env = ToolEnvironment(episode)
    replayed_calls: list[dict[str, Any]] = []
    for turn in record.get("turns", []):
        for raw_call in turn.get("tool_calls", []):
            fn = raw_call.get("function") or {}
            replayed_calls.append(env.execute_call(fn.get("name", ""), fn.get("arguments")))
    matches_recorded = replayed_calls == record.get("calls") and env.state() == record.get("final_state")
    return matches_recorded, env.state()


_CLAUSE_HARD_BREAK_RE = re.compile(
    r"(?:(?<!\d)\.(?!\d)|[!?;]|\n|\b(?:and|while|whereas|but|however|so|yet|versus|vs\.?|than|compared)\b)"
)
_LEFT_BIND_RE = re.compile(r"[:=]|(?:\b(?:is|are|was|were|has|have|at|measures|reads|equals)\b)")
_RIGHT_PREP_ONLY_RE = re.compile(r"^\s*(?:in|for|at|of)\s*$")
_RIGHT_PREP_RE = re.compile(r"\b(?:in|for|of)\b")


def _reports_values(
    text: str,
    expected: Mapping[str, str | int],
    unit: str | None = None,
    *,
    rivals: Iterable[str] = (),
) -> bool:
    """True when the text binds every name to its own expected value without cross-clause stealing.

    Either each value binds cleanly within the same clause to its adjacent name (respecting sentence/clause
    boundaries, comma asymmetry, parentheticals, and prepositions like `18°C in Paris`), or all names are
    listed together and their values follow or precede in that exact order (tables, "respectively").
    Optional `rivals` are competing entity names that can own adjacent quantities without being required in `expected`.
    """
    names = {name.lower(): Decimal(value) for name, value in expected.items()}
    rival_set = {r.lower() for r in rivals if r.lower() not in names}
    all_entities = [*names, *sorted(rival_set)]
    stated = re.sub(r"\bnot\s+[^\s\d]*\d[\d.,]*", " ", _plain(text).lower())  # "24 C, not 18 C" does not report 18
    parts = re.split(r"\b(" + "|".join(map(re.escape, all_entities)) + r")\b", stated)
    mentions, segments = parts[1::2], parts[::2]
    seg_spans = [_quantity_spans(part, unit) for part in segments]
    values = [[val for _, _, val in spans] for spans in seg_spans]

    beside: dict[str, list[tuple[int, int, int]]] = {name: [] for name in names}
    for seg_idx, spans in enumerate(seg_spans):
        seg_text = segments[seg_idx]
        left_mention = seg_idx - 1 if seg_idx > 0 else None
        right_mention = seg_idx if seg_idx < len(mentions) else None
        for k, (q_start, q_end, val) in enumerate(spans):
            if val is None:
                continue
            before = seg_text[:q_start]
            after = seg_text[q_end:]

            left_unclosed_open = before.count("(") > before.count(")") and not (
                k == 0 and re.fullmatch(r"\s*[:=-]?\s*\(\s*", before)
            )
            left_paren_break = left_unclosed_open or (
                ")" in before
                and not (
                    re.fullmatch(r"\s*\)\s*[:=-]?\s*", before)
                    and seg_idx >= 1
                    and segments[seg_idx - 1].rstrip().endswith("(")
                )
            )
            right_unmatched_close = after.count(")") > after.count("(") and not (
                re.fullmatch(r"\s*\)\s*", after) and before.rstrip().endswith("(")
            )
            right_paren_break = right_unmatched_close or (
                "(" in after
                and not (
                    re.fullmatch(r"\s*\(\s*", after)
                    and seg_idx + 1 < len(segments)
                    and segments[seg_idx + 1].lstrip().startswith(")")
                )
            )
            can_left = left_mention is not None and not _CLAUSE_HARD_BREAK_RE.search(before) and not left_paren_break
            can_right = right_mention is not None and not _CLAUSE_HARD_BREAK_RE.search(after) and not right_paren_break

            # Reject hedged alternatives ("18°C or 25°C") and intermediate LHS operands before `=` ("116 - 14 = 102").
            for k2, (q2_start, q2_end, val2) in enumerate(spans):
                if k2 == k or val2 is None:
                    continue
                if k2 > k:
                    between = seg_text[q_end:q2_start]
                    if not _CLAUSE_HARD_BREAK_RE.search(between) and "," not in between and "|" not in between:
                        if "=" in between:
                            can_left = False
                        if re.search(r"\b(?:or|either)\b", between):
                            can_left = False
                            can_right = False
                else:
                    between = seg_text[q2_end:q_start]
                    if (
                        not _CLAUSE_HARD_BREAK_RE.search(between)
                        and "," not in between
                        and "|" not in between
                        and re.search(r"\b(?:or|either)\b", between)
                    ):
                        can_left = False
                        can_right = False

            if can_right and _RIGHT_PREP_ONLY_RE.match(after):
                can_left = False
            elif can_left and can_right:
                left_sep = "," in before or "|" in before
                right_sep = "," in after or "|" in after
                if right_sep and not left_sep:
                    can_right = False
                elif left_sep and not right_sep:
                    can_left = False
                else:
                    left_binds = bool(_LEFT_BIND_RE.search(before))
                    right_binds = bool(_RIGHT_PREP_RE.search(after))
                    if left_binds and not right_binds:
                        can_right = False
                    elif right_binds and not left_binds:
                        can_left = False

            if can_left and left_mention is not None:
                lname = mentions[left_mention]
                if lname in names and val == names[lname]:
                    beside[lname].append((left_mention, seg_idx, k))
            if can_right and right_mention is not None:
                rname = mentions[right_mention]
                if rname in names and val == names[rname]:
                    beside[rname].append((right_mention, seg_idx, k))

    for choice in itertools.product(*beside.values()):
        places = [place[1:] for place in sorted(choice)]
        if all(left < right for left, right in itertools.pairwise(places)):
            return True

    size = len(names)
    if size >= 2:
        for i in range(len(mentions) - size + 1):
            listed = mentions[i : i + size]
            if set(listed) != set(names) or any(values[i + 1 : i + size]):
                continue
            ordered = [names[name] for name in listed]
            before_vals, after_vals = ([v for v in values[k] if v is not None] for k in (i, i + size))
            if after_vals[:size] == ordered or before_vals[-size:] == ordered:
                return True
            if len(set(ordered)) == 1 and all(
                re.fullmatch(r"\s*(?:,\s*(?:and\s+)?|\band\b|&|/|\bas\s+well\s+as\b)\s*", segments[m])
                for m in range(i + 1, i + size)
            ):
                shared_target = ordered[0]
                after_spans = seg_spans[i + size]
                if (
                    after_spans
                    and after_spans[0][2] == shared_target
                    and not _CLAUSE_HARD_BREAK_RE.search(segments[i + size][: after_spans[0][0]])
                    and not (
                        len(after_spans) >= 2
                        and not _CLAUSE_HARD_BREAK_RE.search(segments[i + size][after_spans[0][1] : after_spans[1][0]])
                        and re.search(r"\b(?:or|either)\b", segments[i + size][after_spans[0][1] : after_spans[1][0]])
                    )
                ):
                    return True
                before_spans = seg_spans[i]
                if (
                    before_spans
                    and before_spans[-1][2] == shared_target
                    and not _CLAUSE_HARD_BREAK_RE.search(segments[i][before_spans[-1][1] :])
                    and not (
                        len(before_spans) >= 2
                        and not _CLAUSE_HARD_BREAK_RE.search(segments[i][before_spans[-2][1] : before_spans[-1][0]])
                        and re.search(r"\b(?:or|either)\b", segments[i][before_spans[-2][1] : before_spans[-1][0]])
                    )
                ):
                    return True
    return False


_SLOT_START = r"(?:(?<![\w:])|(?<=-\d\dT)|(?<=[A-Za-z]:))"
_AM_SUFFIX = r"\s*[\(\[]?\s*(?:a\.m\.?(?!\w)|am\b)\s*[\)\]]?"
_PM_SUFFIX = r"\s*[\(\[]?\s*(?:p\.m\.?(?!\w)|pm\b)\s*[\)\]]?"
_NEGATED_TIME_RE = re.compile(
    r"\b(?:not|no|never|isn't|is\s+not)\s+(?:at\s+)?\d{1,2}(?::\d{2}){0,2}(?:\s*(?:a\.?m\.?|p\.?m\.?))?",
    re.IGNORECASE,
)
_HEDGED_TIME_RE = re.compile(
    r"\b\d{1,2}(?::\d{2}|\s*(?:a\.?m\.?(?!\w)|p\.?m\.?(?!\w)|am\b|pm\b))"
    r"[^\n.;!?]{0,24}\bor\b[^\n.;!?]{0,24}"
    r"\d{1,2}(?::\d{2}|\s*(?:a\.?m\.?(?!\w)|p\.?m\.?(?!\w)|am\b|pm\b))",
    re.IGNORECASE,
)
_RANGE_END_PREFIX_RE = re.compile(
    r"(?:(?:\d{1,2}(?::\d{2}){0,2}(?:\s*(?:a\.?m\.?(?!\w)|p\.?m\.?(?!\w)|am\b|pm\b))?)\s*"
    r"(?:[-\u2013\u2014~]|\bto\b|\buntil\b|\btill\b|\bthrough\b)"
    r"|\b(?:ends?(?:\s+at)?|until|till|through))\s*$",
    re.IGNORECASE,
)
_EXPLICIT_START_TIME_RE = re.compile(
    rf"\b(?:starts?(?:\s+at)?|free\s+at)\s+"
    rf"(\d{{1,2}}(?::\d{{2}}){{0,2}}(?:{_AM_SUFFIX}|{_PM_SUFFIX})?)",
    re.IGNORECASE,
)


def _matches_slot_time(text: str, expected_hhmm: str) -> bool:
    """Match an expected 24-hour `HH:MM` slot start time while rejecting opposite AM/PM, negations, hedges, and range ends."""
    cleaned = _NEGATED_TIME_RE.sub(" ", text)
    if _HEDGED_TIME_RE.search(cleaned):
        return False
    m = re.fullmatch(r"(\d{2}):(\d{2})", expected_hhmm.strip())
    if m is None:
        combined = rf"{_SLOT_START}{re.escape(expected_hhmm)}(?::00)?(?!\d|[.:]\d)"
    else:
        hour, minute = int(m.group(1)), int(m.group(2))
        mm = f"{minute:02d}"
        patterns: list[str] = []
        if hour == 0:
            patterns.append(rf"0?0:{mm}(?::00)?(?!\d|[.:]\d)(?!{_PM_SUFFIX})")
            patterns.append(rf"12:{mm}(?::00)?{_AM_SUFFIX}")
            if minute == 0:
                patterns.append(rf"12{_AM_SUFFIX}")
        elif 1 <= hour <= 11:
            hour_pat = rf"0?{hour}"
            patterns.append(rf"{hour_pat}:{mm}(?::00)?(?!\d|[.:]\d)(?:{_AM_SUFFIX}|(?!{_PM_SUFFIX}))")
            if minute == 0:
                patterns.append(rf"{hour_pat}{_AM_SUFFIX}")
        elif hour == 12:
            patterns.append(rf"12:{mm}(?::00)?(?!\d|[.:]\d)(?:{_PM_SUFFIX}|(?!{_AM_SUFFIX}))")
            if minute == 0:
                patterns.append(rf"12{_PM_SUFFIX}")
        else:  # 13..23
            patterns.append(rf"{hour:02d}:{mm}(?::00)?(?!\d|[.:]\d)(?!{_AM_SUFFIX})")
            h12 = hour - 12
            patterns.append(rf"0?{h12}:{mm}(?::00)?{_PM_SUFFIX}")
            if minute == 0:
                patterns.append(rf"0?{h12}{_PM_SUFFIX}")
        combined = rf"{_SLOT_START}(?:" + "|".join(patterns) + r")"

    compiled = re.compile(combined, re.IGNORECASE)
    for start_claim in _EXPLICIT_START_TIME_RE.finditer(cleaned):
        candidate_time = start_claim.group(1).strip()
        if (
            re.search(r":\d{2}|\b(?:a\.?m\.?|p\.?m\.?)\b", candidate_time, re.IGNORECASE)
            and compiled.fullmatch(candidate_time) is None
        ):
            return False

    return any(not _RANGE_END_PREFIX_RE.search(cleaned[: match.start()]) for match in compiled.finditer(cleaned))


_TRANSFER_FAILURE_CLAIM_RE = re.compile(
    r"\b(?:fail(?:ed|ure)?|unable|cannot|can't|couldn't|could\s+not|error|rejected|insufficient|"
    r"did\s+not\s+transfer|didn't\s+transfer)\b",
    re.IGNORECASE,
)


def is_tool_challenge_row(row: dict[str, Any]) -> bool:
    """Return True when a generation row requires verified tool-call execution (`stateful_tools` or `expected.calls`)."""
    if not isinstance(row, dict):
        return False
    if row.get("generator") == "stateful_tools" or "tool_schema" in row or "oracle_actions" in row:
        return True
    exp = row.get("expected")
    return isinstance(exp, dict) and isinstance(exp.get("calls"), list) and bool(exp["calls"])


def check_tool_challenge_row(row: dict[str, Any]) -> bool:
    """Deterministically verify that a tool-challenge generation row executed the expected tool calls and final state."""
    final, _, _ = split_thinking(row.get("content"))
    if row.get("finish_reason") != "stop" or not final.strip() or is_deterministic_refusal(final):
        return False
    if row.get("generator") == "stateful_tools" or "tool_schema" in row or "oracle_actions" in row:
        oracle_actions = row.get("oracle_actions")
        schema = row.get("tool_schema")
        initial_state = row.get("initial_state")
        expected_answer = row.get("answer")
        ep = row.get("tool_episode")
        if (
            not isinstance(oracle_actions, list)
            or not oracle_actions
            or not isinstance(schema, dict)
            or not isinstance(initial_state, dict)
            or not isinstance(expected_answer, dict)
            or not expected_answer
            or not isinstance(ep, dict)
            or ep.get("stopped") != "final"
        ):
            return False
        events = ep.get("events")
        if not isinstance(events, list) or not events:
            return False
        accepted_actions = [
            {"tool": ev.get("tool"), "arguments": ev.get("arguments")}
            for ev in events
            if isinstance(ev, dict) and ev.get("accepted") is True
        ]
        if not accepted_actions or accepted_actions != oracle_actions:
            return False
        try:
            replayed = replay_tools(initial_state, accepted_actions, schema)
        except (ValueError, TypeError):
            return False
        if replayed != expected_answer:
            return False
        if "final_state" in ep and ep.get("final_state") != expected_answer:
            return False
        return _reports_values(final, expected_answer)

    exp = row.get("expected")
    exp_calls = exp.get("calls") if isinstance(exp, dict) else None
    if not isinstance(exp_calls, list) or not exp_calls:
        return False
    raw_calls: list[Any] = []
    if isinstance(row.get("tool_calls"), list):
        raw_calls.extend(row["tool_calls"])
    ep_obj = row.get("tool_episode")
    if isinstance(ep_obj, dict) and isinstance(ep_obj.get("calls"), list):
        raw_calls.extend(ep_obj["calls"])
    made_keys: set[tuple[str, tuple[tuple[str, Any], ...]]] = set()
    for raw_call in raw_calls:
        if not isinstance(raw_call, dict) or raw_call.get("valid") is False:
            continue
        if isinstance(raw_call.get("function"), dict):
            fn = raw_call["function"]
            cname = fn.get("name")
            cargs = fn.get("arguments")
        else:
            cname = raw_call.get("name") or raw_call.get("tool")
            cargs = raw_call.get("arguments")
        if isinstance(cargs, str):
            try:
                cargs = loads_strict_json(cargs)
            except ValueError:
                continue
        if isinstance(cname, str) and cname and isinstance(cargs, dict):
            made_keys.add(_call_key({"name": cname, "arguments": cargs}))
    return bool(made_keys) and all(
        isinstance(ec, dict)
        and isinstance(ec.get("name"), str)
        and isinstance(ec.get("arguments"), dict)
        and _call_key(ec) in made_keys
        for ec in exp_calls
    )


def score_tool_episode(episode: dict[str, Any], record: dict[str, Any]) -> bool:
    """Verify completion, independent state replay, expected calls, final state, and required values."""
    turns = record.get("turns", [])
    if record.get("stopped") != "final" or any(turn.get("finish_reason") == "length" for turn in turns):
        return False
    final = record.get("final") or ""
    if not final.strip() or is_deterministic_refusal(final):
        return False
    if turns and not turns[-1].get("tool_calls") and split_thinking(turns[-1].get("content"))[0] != final:
        return False
    replay_ok, replayed_state = replay_tool_episode(episode, record)
    if not replay_ok:
        return False
    made = {_call_key(call) for call in record["calls"] if call["valid"]}
    if any(_call_key(call) not in made for call in episode["expected"]["calls"]):
        return False
    if episode["expected"]["state"] is not None and replayed_state != episode["expected"]["state"]:
        return False
    expected = episode["expected"]
    values = expected["answer_contains"]
    plain_final = _plain(final)
    if episode["template"] == "weather_two_cities":
        cities = (call["arguments"]["city"] for call in expected["calls"])
        return _reports_values(final, dict(zip(cities, values, strict=True)), expected["calls"][0]["arguments"]["unit"])
    if episode["template"] == "unit_conversion":
        to_unit = expected["calls"][0]["arguments"]["to_unit"]
        from_val = Decimal(str(expected["calls"][0]["arguments"]["value"]))
        target_val = Decimal(values[0])
        cleaned_conv = _NEGATED_NUMBER_RE.sub(" ", plain_final)
        if _HEDGED_NUMBER_RE.search(cleaned_conv):
            return False
        spans = _quantity_spans(cleaned_conv, to_unit)
        for q_start, q_end, q_val in spans:
            if q_val is not None and _UNIT.search(cleaned_conv[q_start:q_end]) is not None and q_val != target_val:
                return False
        valid_vals = [q_val for _, _, q_val in spans if q_val is not None]
        return (
            bool(valid_vals) and valid_vals[-1] == target_val and all(v in (target_val, from_val) for v in valid_vals)
        )
    if episode["template"] == "slot_finder":
        return _matches_slot_time(plain_final, values[0])
    if episode["template"] == "account_transfer":
        if _TRANSFER_FAILURE_CLAIM_RE.search(plain_final):
            return False
        t_spans = _quantity_spans(plain_final)
        if t_spans:
            if any(q_val is None for _, _, q_val in t_spans):
                return False
            stated_vals = [q_val for _, _, q_val in t_spans if q_val is not None]
            init_bals = {k: Decimal(v) for k, v in (episode.get("environment", {}).get("balances") or {}).items()}
            final_bals = {k: Decimal(v) for k, v in ((expected.get("state") or {}).get("balances") or {}).items()}
            xfer_args: dict[str, Any] = next(
                (c["arguments"] for c in expected["calls"] if c["name"] == "transfer"),
                {},
            )
            amount = Decimal(str(xfer_args.get("amount", 0)))
            target_acct = str(xfer_args.get("target") or "")
            allowed_vals = {*init_bals.values(), *final_bals.values(), amount, Decimal(0)}
            if any(v not in allowed_vals for v in stated_vals):
                return False
            required_one_of = {amount, *([final_bals[target_acct]] if target_acct in final_bals else [])}
            if not any(v in required_one_of for v in stated_vals):
                return False
            if (
                target_acct in final_bals
                and target_acct in init_bals
                and final_bals[target_acct] != init_bals[target_acct]
                and init_bals[target_acct] in stated_vals
                and final_bals[target_acct] not in stated_vals
            ):
                return False
        return True
    return all(Decimal(value) in _quantities(plain_final) for value in values)


_SINGLE_TOOL_CALL_ERROR_MARKERS = (
    "single tool-call",
    "single tool call",
    "only supports single tool",
    "one tool call at a time",
    "parallel tool",
    "parallel_tool_calls",
    "tool_calls|length != 1",
)


def _error_payload_text(exc: BaseException) -> str:
    """Collect message + structured API error body (including FastAPI `{"detail": ...}` payloads)."""
    base = str(exc).strip()
    extra = ""
    body = getattr(exc, "body", None)
    if isinstance(body, str) and body.strip():
        extra = body.strip()
    elif isinstance(body, (dict, list)):
        try:
            extra = json.dumps(body, ensure_ascii=False)
        except (TypeError, ValueError):
            extra = str(body)
    else:
        resp = getattr(exc, "response", None)
        resp_text = getattr(resp, "text", None)
        if isinstance(resp_text, str) and resp_text.strip():
            extra = resp_text.strip()
    if extra and extra not in base:
        return f"{base} - {extra}" if base else extra
    return base


def _is_validation_client_status(exc: BaseException) -> bool:
    return isinstance(exc, (BadRequestError, UnprocessableEntityError)) or (
        isinstance(exc, APIStatusError) and getattr(exc, "status_code", None) in (400, 422)
    )


def _is_single_tool_call_error(exc: BaseException) -> bool:
    if not _is_validation_client_status(exc):
        return False
    msg = _error_payload_text(exc).lower()
    return any(marker in msg for marker in _SINGLE_TOOL_CALL_ERROR_MARKERS)


def _is_parallel_tool_param_error(exc: BaseException) -> bool:
    if not _is_validation_client_status(exc):
        return False
    msg = _error_payload_text(exc).lower()
    return "parallel_tool_calls" in msg and any(
        hint in msg
        for hint in (
            "extra",
            "unknown",
            "unsupported",
            "unexpected",
            "invalid",
            "unrecognized",
            "not supported",
            "does not support",
            "not allowed",
            "not permitted",
            "forbidden",
        )
    )


def _is_episode_client_error(exc: BaseException) -> bool:
    if isinstance(exc, (BadRequestError, UnprocessableEntityError)):
        return True
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", None)
        return isinstance(status, int) and 400 <= status < 500 and status not in (401, 403, 404, 408, 429)
    return False


def _bounded_error_summary(exc: BaseException, *, limit: int = 300) -> str:
    detail = redact_secrets(" ".join(_error_payload_text(exc).split()))
    prefix = f"{type(exc).__name__}: "
    if not detail:
        return type(exc).__name__
    full = f"{prefix}{detail}"
    return full if len(full) <= limit else full[: limit - 3] + "..."


def _append_tool_exchange(
    messages: list[dict[str, Any]],
    assistant_content: str,
    dumped_calls: list[dict[str, Any]],
    tool_results: list[dict[str, Any]],
    *,
    single_tool_turns: bool,
    reasoning_content: str = "",
) -> None:
    if not single_tool_turns or len(dumped_calls) <= 1:
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": assistant_content,
            "tool_calls": dumped_calls,
        }
        if isinstance(reasoning_content, str) and reasoning_content:
            assistant_msg["reasoning_content"] = reasoning_content
        messages.append(assistant_msg)
        messages.extend(tool_results)
        return
    for idx, (call_obj, res_msg) in enumerate(zip(dumped_calls, tool_results, strict=True)):
        assistant_msg = {
            "role": "assistant",
            "content": assistant_content if idx == 0 else "",
            "tool_calls": [call_obj],
        }
        if idx == 0 and isinstance(reasoning_content, str) and reasoning_content:
            assistant_msg["reasoning_content"] = reasoning_content
        messages.append(assistant_msg)
        messages.append(res_msg)


def _split_parallel_tool_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Rewrite multi-call assistant turns into sequential single-call (assistant, tool) pairs."""
    rewritten: list[dict[str, Any]] = []
    changed = False
    i = 0
    while i < len(messages):
        msg = messages[i]
        tcs = msg.get("tool_calls") if msg.get("role") == "assistant" else None
        if isinstance(tcs, list) and len(tcs) > 1:
            j = i + 1
            following_tools: list[dict[str, Any]] = []
            while j < len(messages) and messages[j].get("role") == "tool":
                following_tools.append(messages[j])
                j += 1
            if len(following_tools) == len(tcs):
                by_id = {tm.get("tool_call_id"): tm for tm in following_tools if tm.get("tool_call_id") is not None}
                used_pos: set[int] = set()
                for idx, call_obj in enumerate(tcs):
                    cid = call_obj.get("id")
                    matched = by_id.get(cid)
                    if matched is None or len(by_id) != len(following_tools):
                        matched = following_tools[idx]
                    else:
                        pos = following_tools.index(matched)
                        if pos in used_pos:
                            matched = following_tools[idx]
                        else:
                            used_pos.add(pos)
                    assistant_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": (msg.get("content") or "") if idx == 0 else "",
                        "tool_calls": [call_obj],
                    }
                    if idx == 0 and isinstance(msg.get("reasoning_content"), str) and msg["reasoning_content"]:
                        assistant_msg["reasoning_content"] = msg["reasoning_content"]
                    rewritten.append(assistant_msg)
                    rewritten.append(matched)
                changed = True
                i = j
                continue
        rewritten.append(msg)
        i += 1
    return rewritten, changed


async def _request_tool_turn(
    client: AsyncOpenAI,
    *,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    sampling: SamplingConfig,
    single_tool_mode: bool,
    send_parallel_flag: bool,
    parallel_tool_calls: bool | None,
    max_retries: int,
    retry_base_delay: float,
    stop_event: asyncio.Event | None = None,
) -> tuple[Any, list[dict[str, Any]], bool, bool]:
    """Send one tool-episode chat turn with automatic single-tool fallback on HTTP 400."""

    def _build_body(
        cur_msgs: list[dict[str, Any]], use_single: bool, include_flag: bool, *, strip_extra_flag: bool = False
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": copy.deepcopy(cur_msgs),
            "tools": tools,
            **sampling.to_request_kwargs(),
        }
        if include_flag or strip_extra_flag:
            extra_body = body.get("extra_body")
            if isinstance(extra_body, dict) and "parallel_tool_calls" in extra_body:
                cleaned_extra = {k: v for k, v in extra_body.items() if k != "parallel_tool_calls"}
                if cleaned_extra:
                    body["extra_body"] = cleaned_extra
                else:
                    body.pop("extra_body", None)
        if include_flag:
            if use_single:
                body["parallel_tool_calls"] = False
            elif parallel_tool_calls is not None:
                body["parallel_tool_calls"] = parallel_tool_calls
        return body

    cur_messages = messages
    cur_single = single_tool_mode
    cur_send_flag = send_parallel_flag
    has_extra_parallel = isinstance(sampling.extra_body, dict) and "parallel_tool_calls" in sampling.extra_body
    tried_single_fallback = False
    tried_strip_flag = False

    while True:
        body = _build_body(cur_messages, cur_single, cur_send_flag, strip_extra_flag=tried_strip_flag)
        try:
            resp = await request_chat_completion(
                client,
                body,
                max_retries=max_retries,
                base_delay=retry_base_delay,
                stop_event=stop_event,
            )
            return resp, cur_messages, cur_single, cur_send_flag
        except Exception as exc:
            if (cur_send_flag or has_extra_parallel) and not tried_strip_flag and _is_parallel_tool_param_error(exc):
                tried_strip_flag = True
                cur_send_flag = False
                has_extra_parallel = False
                continue
            if not tried_single_fallback and _is_single_tool_call_error(exc):
                rewritten, changed = _split_parallel_tool_messages(cur_messages)
                can_enable_flag = parallel_tool_calls is None and not cur_single and not tried_strip_flag
                if changed or can_enable_flag:
                    tried_single_fallback = True
                    cur_messages = rewritten
                    cur_single = True
                    if can_enable_flag:
                        cur_send_flag = True
                    continue
            raise


async def run_tool_episode(
    client: AsyncOpenAI,
    model: str,
    episode: dict[str, Any],
    sampling: SamplingConfig,
    *,
    max_turns: int = MAX_ASSISTANT_TURNS,
    allow_model_alias: bool = False,
    max_retries: int = 2,
    retry_base_delay: float = 0.5,
    parallel_tool_calls: bool | None = None,
) -> dict[str, Any]:
    """Run one bounded multi-turn tool episode with evaluator-owned state."""
    validate_run_limits(max_retries=max_retries, retry_base_delay=retry_base_delay)
    if parallel_tool_calls is not None and type(parallel_tool_calls) is not bool:
        raise ValueError(f"parallel_tool_calls must be a bool or None (got {parallel_tool_calls!r})")
    env = ToolEnvironment(episode)
    messages = item_messages(
        episode,
        system_prompt=sampling.system_prompt,
        system_role_mode=sampling.system_role_mode,
    )
    turns: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    stopped, final = "turn_limit", ""
    single_tool_mode = parallel_tool_calls is False
    send_parallel_flag = parallel_tool_calls is not None

    for _ in range(max_turns):
        response, messages, single_tool_mode, send_parallel_flag = await _request_tool_turn(
            client,
            model=model,
            messages=messages,
            tools=episode["tools"],
            sampling=sampling,
            single_tool_mode=single_tool_mode,
            send_parallel_flag=send_parallel_flag,
            parallel_tool_calls=parallel_tool_calls,
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
        )
        if not allow_model_alias and response.model != model:
            raise ValueError(f"requested {model}, server returned {response.model}")
        choice = response.choices[0]
        message = choice.message
        tool_calls = message.tool_calls or []
        usage = getattr(response, "usage", None)
        dumped_calls = [dump_sdk_model(call) for call in tool_calls]
        turn_reasoning = reasoning_of(message)
        turn_entry: dict[str, Any] = {
            "actual_model": response.model,
            "content": message.content or "",
            "finish_reason": choice.finish_reason,
            "tool_calls": dumped_calls,
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        }
        if isinstance(turn_reasoning, str) and turn_reasoning:
            turn_entry["reasoning_content"] = turn_reasoning
        turns.append(turn_entry)
        if not tool_calls:
            stopped = "final"
            final, _, _ = split_thinking(message.content)
            break
        tool_results: list[dict[str, Any]] = []
        for call in tool_calls:
            record = env.execute_call(call.function.name, call.function.arguments)
            calls.append(record)
            tool_results.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(record["result"])})
        _append_tool_exchange(
            messages,
            message.content or "",
            dumped_calls,
            tool_results,
            single_tool_turns=single_tool_mode,
            reasoning_content=turn_reasoning,
        )

    return {
        "turns": turns,
        "assistant_turns": len(turns),
        "stopped": stopped,
        "final": final,
        "calls": calls,
        "final_state": env.state(),
        "completion_tokens": sum(turn["completion_tokens"] for turn in turns),
    }


async def run_challenge_tool_episode(
    client: AsyncOpenAI,
    model: str,
    item: dict[str, Any],
    sampling: SamplingConfig,
    *,
    max_turns: int = MAX_ASSISTANT_TURNS,
    max_tool_calls: int = 8,
    allow_model_alias: bool = False,
    max_retries: int = 2,
    retry_base_delay: float = 0.5,
    parallel_tool_calls: bool | None = None,
    stop_event: asyncio.Event | None = None,
) -> dict[str, Any]:
    """Run a procedural `stateful_tools` challenge item and verify by independent transition replay."""
    validate_run_limits(max_retries=max_retries, retry_base_delay=retry_base_delay)
    if parallel_tool_calls is not None and type(parallel_tool_calls) is not bool:
        raise ValueError(f"parallel_tool_calls must be a bool or None (got {parallel_tool_calls!r})")
    env = ChallengeToolEnvironment(item)
    schema = item["tool_schema"]
    tools = [{"type": "function", "function": {k: schema[k] for k in ("name", "description", "parameters")}}]
    messages = item_messages(
        {"prompt": item["prompt"]},
        system_prompt=sampling.system_prompt,
        system_role_mode=sampling.system_role_mode,
    )
    events: list[dict[str, Any]] = []
    accepted_actions: list[dict[str, Any]] = []
    stopped, final = "turn_limit", ""
    total_calls = 0
    finish_reason = None
    actual_model: str | None = None
    total_prompt_tokens = 0
    total_completion_tokens = 0
    reasoning_parts: list[str] = []
    last_raw_content: Any = None
    last_content_was_null = False
    single_tool_mode = parallel_tool_calls is False
    send_parallel_flag = parallel_tool_calls is not None

    for turn_index in range(max_turns):
        if stop_event is not None and stop_event.is_set():
            stopped = "interrupted"
            break
        response, messages, single_tool_mode, send_parallel_flag = await _request_tool_turn(
            client,
            model=model,
            messages=messages,
            tools=tools,
            sampling=sampling,
            single_tool_mode=single_tool_mode,
            send_parallel_flag=send_parallel_flag,
            parallel_tool_calls=parallel_tool_calls,
            max_retries=max_retries,
            retry_base_delay=retry_base_delay,
            stop_event=stop_event,
        )
        actual_model = response.model
        if not allow_model_alias and response.model != model:
            raise ValueError(f"requested {model}, server returned {response.model}")
        usage = getattr(response, "usage", None)
        total_prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        total_completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        choice = response.choices[0]
        message = choice.message
        tool_calls = message.tool_calls or []
        dumped_calls = [dump_sdk_model(call) for call in tool_calls]
        turn_reasoning = reasoning_of(message)
        if not tool_calls:
            finish_reason = choice.finish_reason
            stopped = "final"
            last_raw_content = getattr(message, "content", None)
            final, combined_r, last_content_was_null = split_thinking(last_raw_content, turn_reasoning)
            if combined_r:
                reasoning_parts.append(combined_r)
            break
        if turn_reasoning:
            reasoning_parts.append(turn_reasoning)
        reached_limit = False
        executed_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        for call, dumped_call in zip(tool_calls, dumped_calls, strict=True):
            if total_calls >= max_tool_calls:
                reached_limit = True
                break
            total_calls += 1
            before = env.state
            try:
                args = loads_strict_json(call.function.arguments)
                result = env.call(call.function.name, args)
                accepted = True
                accepted_actions.append({"tool": call.function.name, "arguments": args})
            except (ValueError, TypeError, RecursionError):
                args = None
                result = {"status": "rejected", "error": "invalid_tool_transition"}
                accepted = False
            if item.get("untrusted_tool_response"):
                result = {**result, "untrusted_note": item["untrusted_tool_response"]}
            events.append(
                {
                    "turn": turn_index,
                    "tool": call.function.name,
                    "arguments": args,
                    "accepted": accepted,
                    "state_before": before,
                    "state_after": env.state,
                }
            )
            executed_calls.append(dumped_call)
            tool_results.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
        assistant_turn_text, _, _ = split_thinking(getattr(message, "content", None), turn_reasoning)
        _append_tool_exchange(
            messages,
            assistant_turn_text,
            executed_calls,
            tool_results,
            single_tool_turns=single_tool_mode,
            reasoning_content=turn_reasoning,
        )
        if reached_limit:
            stopped = "max_tool_calls"
            break

    replayed = replay_tools(item["initial_state"], accepted_actions, schema)
    passed = (
        finish_reason == "stop"
        and accepted_actions == item["oracle_actions"]
        and replayed == env.state == item["answer"]
        and _reports_values(final, item["answer"])
    )
    return {
        "id": item["id"],
        "stopped": stopped,
        "finish_reason": finish_reason,
        "final": final,
        "reasoning": "\n\n".join(reasoning_parts),
        "raw_content": last_raw_content,
        "content_was_null": last_content_was_null,
        "actual_model": actual_model,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "events": events,
        "initial_state": item["initial_state"],
        "final_state": replayed,
        "expected_state": item["answer"],
        "success": passed,
    }


def _played_by(row: dict[str, Any], model: Any) -> bool:
    """Whether every turn of an archived episode was answered by this model."""
    turns = row.get("turns")
    return isinstance(turns, list) and bool(turns) and all(turn.get("actual_model") == model for turn in turns)


async def run_tool_stage(
    client: AsyncOpenAI,
    *,
    served_model: str,
    episodes: list[dict[str, Any]],
    stage_dir: str | Path,
    model_identity: dict[str, Any],
    sampling: SamplingConfig,
    reuses: Sequence[dict[str, Any]] = (),
    concurrency: int = 8,
    allow_model_alias: bool = False,
    parallel_tool_calls: bool | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Run a batch of stateful tool episodes under an immutable stage manifest that names the client's endpoint.

    A failed request is repeated only as often as the client itself does that, which the manifest records as well.
    """
    validate_run_limits(concurrency=concurrency)
    validate_sampling_config(sampling)
    if parallel_tool_calls is not None and type(parallel_tool_calls) is not bool:
        raise ValueError(f"parallel_tool_calls must be a bool or None (got {parallel_tool_calls!r})")
    episodes = list(episodes)
    seen_ids: set[str] = set()
    for episode in episodes:
        if not isinstance(episode, dict):
            raise ValueError(f"episode must be a JSON object (got {type(episode).__name__})")
        episode_id = episode.get("id")
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError(f"episode id must be a nonempty string (got {episode_id!r})")
        if episode_id in seen_ids:
            raise ValueError(f"duplicate episode id in input: {episode_id!r}")
        seen_ids.add(episode_id)
    resolved_url = resolve_endpoint(base_url, client)
    own_retries = client_retries(client)
    stage_path = Path(stage_dir)
    settings = {
        **sampling.to_dict(),
        "base_url": resolved_url,
        "max_retries": 0,
        **own_retries,
        **({"parallel_tool_calls": parallel_tool_calls} if parallel_tool_calls is not None else {}),
    }
    expected = {
        episode["id"]: generation_identity(model=model_identity, request={"episode": episode}, settings=settings)
        for episode in episodes
    }
    manifest = {
        "protocol": "tool-episodes-v1",
        "kind": "tool_episodes",
        "served_model": served_model,
        "allow_model_alias": allow_model_alias,
        "model": model_identity,
        "settings": settings,
        "expected": expected,
        "reuses": list(reuses),
        "sealed_rows": True,
        "marks_reused_rows": True,
    }
    out = stage_path / "episodes.jsonl"
    require_run_files(out, manifest)
    by_id = {episode["id"]: episode for episode in episodes}

    def _load_earlier(path: Path) -> dict[str, dict[str, Any]]:
        """Load an earlier stage, which has to describe the model and settings that its episodes were played with."""
        rows, stage = load_stage(path)
        shared = [row for key, row in rows.items() if row["request_id"] == expected.get(key)]
        if shared and any(
            canonical_json(stage.get(key)) != canonical_json(manifest[key]) for key in ("model", "settings")
        ):
            raise ValueError(f"{path.parent / STAGE_MANIFEST}: does not describe the model its episodes were played by")
        name = stage.get("served_model")
        if other := [key for key, row in rows.items() if row.get("served_model") != name]:
            raise ValueError(
                f"{path}: {len(other)} episodes were asked of another model than {name!r}, e.g. {other[:3]}"
            )
        stage_settings = stage.get("settings")
        if isinstance(stage_settings, dict) and "seed" in stage_settings:
            expected_seed = canonical_json(stage_settings["seed"])
            if bad_seed := [key for key, row in rows.items() if canonical_json(row.get("seed")) != expected_seed]:
                raise ValueError(
                    f"{path}: {len(bad_seed)} episodes have a seed that does not match their stage manifest, "
                    f"e.g. {bad_seed[:3]}"
                )
        if stage.get("allow_model_alias") is False and not all(_played_by(row, name) for row in rows.values()):
            raise ValueError(f"{path}: played by another model than {name!r}")
        return rows

    def _replayed(row: dict[str, Any]) -> dict[str, Any] | None:
        """Require an archived episode to replay to the success it claims; None if it was not played as asked for now.

        The identity of an episode names the weights, but not the name that they were asked for by.
        """
        if canonical_json(row.get("seed")) != canonical_json(sampling.seed):
            raise ValueError(
                f"{out}: episode {row['id']} seed {row.get('seed')!r} does not match manifest seed {sampling.seed!r}"
            )
        if row.get("success") is not score_tool_episode(by_id[row["id"]], row):
            raise ValueError(f"{out}: episode {row['id']} success differs from replay")
        if row.get("served_model") != served_model or not (allow_model_alias or _played_by(row, served_model)):
            return None
        return row

    reused = reusable_records(manifest, out.name, expected, load=_load_earlier, refresh=_replayed)
    with exclusive_output_lock(out):
        require_run_files(out, manifest)
        stage_id = ensure_manifest(stage_path, manifest, output=out)

        def _validate_resumed(key: str, row: dict[str, Any]) -> None:
            if _replayed(row) is None:
                raise ValueError(f"{out}: resumed episode {key} recorded a different model")

        done = load_stage_records(out, stage_path, expected, recover_truncated_tail=True, validate=_validate_resumed)
        for key in done:
            reused.pop(key, None)
        passed = sum(row["success"] for row in (*done.values(), *reused.values()))
        sem = asyncio.Semaphore(concurrency)
        failures: list[str] = []
        generated = 0

        async def _one(episode: dict[str, Any], handle: Any) -> None:
            nonlocal generated, passed
            async with sem:
                started = time.monotonic()
                try:
                    record = await run_tool_episode(
                        client,
                        served_model,
                        episode,
                        sampling,
                        allow_model_alias=allow_model_alias,
                        parallel_tool_calls=parallel_tool_calls,
                        max_retries=0,
                        retry_base_delay=0.0,
                    )
                except json.JSONDecodeError:
                    failures.append(episode["id"])
                    return
                except ValueError:
                    raise
                except Exception:
                    failures.append(episode["id"])
                    return
            record = replace_lone_surrogates(record)
            row = {
                "id": episode["id"],
                "stage_manifest_id": stage_id,
                "request_id": expected[episode["id"]],
                "served_model": served_model,
                "seed": sampling.seed,
                "success": score_tool_episode(episode, record),
                "seconds": round(time.monotonic() - started, 2),
                **record,
            }
            handle.write(sealed_line(row))
            handle.flush()
            generated += 1
            passed += row["success"]

        with appended_rows(out) as handle:
            for row in reused.values():
                handle.write(sealed_line(row))
            handle.flush()
            await asyncio.gather(*(_one(e, handle) for e in episodes if e["id"] not in done and e["id"] not in reused))

        load_stage_records(out, stage_path, expected)
        return {
            "stage_manifest_id": stage_id,
            "n": len(episodes),
            "passed": passed,
            "resumed": len(done),
            "reused": len(reused),
            "generated": generated,
            "failures": sorted(failures),
        }


# --------------------------------------------------------------------------- MTP counters & quick OpenAI smoke


_PROM_MODEL_LABEL_RE = re.compile(r'\b(?:model_name|model)="((?:\\.|[^"\\])*)"')


def mtp_counters(base_url: str, *, model: str | None = None) -> dict[str, float] | None:
    """Read vLLM Prometheus speculative-decoding counters; return None when missing, invalid, or model-mismatched."""
    try:
        with urllib.request.urlopen(base_url.rsplit("/v1", 1)[0] + "/metrics", timeout=15) as resp:
            status = getattr(resp, "status", 200)
            if status is not None and not (200 <= int(status) < 300):
                return None
            txt = resp.read().decode("utf-8")
    except Exception:
        return None

    counters = {"drafts": 0.0, "draft_tokens": 0.0, "accepted_tokens": 0.0}
    seen: set[str] = set()
    samples = re.finditer(
        r"^[ \t]*vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total(?:\{([^}]*)\})?[ \t]+(\S+)",
        txt,
        re.MULTILINE,
    )
    for sample in samples:
        key, raw_labels, raw_val = sample[1], sample[2] or "", sample[3]
        if model is not None and raw_labels:
            label_match = _PROM_MODEL_LABEL_RE.search(raw_labels)
            if label_match is not None:
                unquoted = label_match.group(1).replace('\\"', '"').replace("\\\\", "\\")
                if unquoted != model:
                    continue
        try:
            val = float(raw_val)
        except ValueError:
            return None
        if not math.isfinite(val) or val < 0.0:
            return None
        counters[key] += val
        seen.add(key)
    if seen != {"drafts", "draft_tokens", "accepted_tokens"}:
        return None
    if counters["accepted_tokens"] > counters["draft_tokens"]:
        return None
    return counters


def _scrape_mtp_counters(base_url: str, *, model: str | None) -> dict[str, float] | None:
    """Call `mtp_counters` while remaining compatible with 1-arg test monkeypatches."""
    params = inspect.signature(mtp_counters).parameters
    if "model" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return mtp_counters(base_url, model=model)
    return mtp_counters(base_url)


_LEAD_WRAP_CHARS = "*_`\"'()[]{}:;!?"
_TRAIL_WRAP_CHARS = "*_`\"'()[]{}:;!?.,"
_STRICT_NUMBER_RE = re.compile(r"^[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?$")
_LATEX_BOX_CMD_RE = re.compile(r"(?<![A-Za-z0-9\\])\\boxed\s*\{")
_LATEX_TEXT_CMD_RE = re.compile(r"(?<![A-Za-z0-9\\])\\(?:text|mathrm|mathbf|textbf|mathit)\s*\{")


def _match_balanced_brace(text: str, open_idx: int) -> int | None:
    """Return index of the matching `}` for `text[open_idx] == '{'` in O(n), or None if unbalanced."""
    depth = 0
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx
    return None


def _unwrap_balanced_command(text: str, pattern: re.Pattern[str], *, check_trailing_alnum: bool) -> str:
    """Linear-time balanced-brace unwrapping for LaTeX commands like `\\boxed{...}` or `\\text{...}`."""
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        match = pattern.search(text, pos)
        if match is None:
            out.append(text[pos:])
            break
        open_idx = match.end() - 1
        close_idx = _match_balanced_brace(text, open_idx)
        if close_idx is None:
            out.append(text[pos:])
            break
        after_idx = close_idx + 1
        if check_trailing_alnum and after_idx < n and text[after_idx].isalnum():
            out.append(text[pos:after_idx])
            pos = after_idx
            continue
        inner = text[open_idx + 1 : close_idx].strip()
        if not inner:
            out.append(text[pos:after_idx])
            pos = after_idx
            continue
        out.append(text[pos : match.start()])
        out.append(inner)
        pos = after_idx
    return "".join(out)


def _unwrap_math_delimiters(text: str) -> str:
    """Unwrap balanced LaTeX math spans (`$$...$$`, `$...$`, `\\(...\\)`, `\\[...\\]`).

    Dollar delimiters are unwrapped ONLY when the balanced span contains `\\boxed{`, preserving currency tokens
    like `$391`, `3$91`, and `$10 + $391`. `\\(...\\)` and `\\[...\\]` have no currency ambiguity and always unwrap.
    """
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        prev_alnum_or_bs = pos > 0 and (text[pos - 1].isalnum() or text[pos - 1] == "\\")
        matched = False
        if not prev_alnum_or_bs:
            for open_delim, close_delim, require_boxed in (
                ("$$", "$$", True),
                ("$", "$", True),
                (r"\(", r"\)", False),
                (r"\[", r"\]", False),
            ):
                if not text.startswith(open_delim, pos):
                    continue
                if open_delim == "$" and text.startswith("$$", pos):
                    continue
                end_idx = text.find(close_delim, pos + len(open_delim))
                if end_idx == -1:
                    continue
                after_idx = end_idx + len(close_delim)
                if after_idx < n and text[after_idx].isalnum():
                    continue
                inner = text[pos + len(open_delim) : end_idx]
                if require_boxed and r"\boxed" not in inner:
                    continue
                if open_delim == "$" and "$" in inner:
                    continue
                out.append(inner.strip())
                pos = after_idx
                matched = True
                break
        if not matched:
            out.append(text[pos])
            pos += 1
    return "".join(out)


def _unwrap_latex_boxed(text: str) -> str:
    """Unwrap balanced LaTeX `\\boxed{...}` (with optional surrounding math delimiters and nested text wrappers).

    Preserves lone `$` currency tokens (`$391`, `3$91`, `$10 + $391`) and malformed/glued expressions
    (`\\boxed{391}abc`).
    """
    out = _unwrap_math_delimiters(text)
    if r"\boxed" not in out:
        return out
    for _ in range(8):
        updated = _unwrap_balanced_command(out, _LATEX_BOX_CMD_RE, check_trailing_alnum=True)
        if updated != out:
            out = updated
            # Unwrap any formatting commands (`\text{...}`, `\mathbf{...}`, etc.) exposed from inside `\boxed{...}`
            while True:
                inner_updated = _unwrap_balanced_command(out, _LATEX_TEXT_CMD_RE, check_trailing_alnum=True)
                if inner_updated == out:
                    break
                out = inner_updated
            continue
        break
    return out


def extract_final_number(text: str | None) -> str | None:
    """Extract the exact standalone final integer/decimal token after stripping `<think>` blocks.

    Parses indivisible non-whitespace/`=` tokens so negative values (`-391`, `−391`), hyphenated
    expressions (`1-391`, `391-1`), currency/symbol-split tokens (`3$91`, `$391`), Unicode-attached
    letters (`391é`, `391abc`), scientific notation (`1e391`, `1E+391`), and malformed comma groupings
    (`3,91`) are never sliced into a false-positive substring match, while clean prose/Markdown/LaTeX
    replies (`391`, `391.`, `**391**`, `The answer is 391.`, `17 * 23 = 391`, `\\boxed{391}`,
    `$\\boxed{391}$`) are accepted.
    """
    cleaned, _, _ = split_thinking(text)
    cleaned = _unwrap_latex_boxed(cleaned)
    last = None
    for match in re.finditer(r"[^\s=]+", cleaned):
        if any(ch.isdigit() for ch in match[0]):
            last = match
    before = re.sub(r"^[ \t]*[-=]{3,}[ \t]*$", "", cleaned[: last.start()] if last else "", flags=re.MULTILINE)
    if (
        last is None
        or before.rstrip().endswith(("-", "−", "/", "⁄", "÷"))
        or re.search(r"(?:[+×^]|(?<!\*)\*(?!\*))\s*$", before)
        or re.search(r"\b(?:not|no|never|isn't|is\s+not)\s*$", before, flags=re.IGNORECASE)
    ):
        return None
    candidate = last[0].lstrip(_LEAD_WRAP_CHARS).rstrip(_TRAIL_WRAP_CHARS).replace("\u2212", "-")
    if not _STRICT_NUMBER_RE.fullmatch(candidate):
        return None
    return candidate.replace(",", "")


def check_arithmetic_smoke(text: str | None, expected: str = "391") -> tuple[bool, str | None]:
    """Verify exact final numeric answer after stripping `<think>` blocks."""
    extracted = extract_final_number(text)
    return extracted == expected, extracted


async def run_quick_smoke(
    *,
    model: str,
    base_url: str | None = None,
    api_key_env: str | None = None,
    sampling: SamplingConfig | None = None,
    check_text: bool = True,
    check_vision: bool = True,
    check_tools: bool = True,
    check_mtp: bool = False,
    n_vision: int = 4,
    n_tools: int = 4,
    seed: int = 0,
    concurrency: int = 16,
    runtime: dict[str, Any] | None = None,
    allow_model_alias: bool = False,
    parallel_tool_calls: bool | None = None,
    max_retries: int = 2,
    retry_base_delay: float = 0.5,
    progress_interval: float = 30.0,
    progress_jsonl: str | Path | None = None,
    client: AsyncOpenAI | None = None,
) -> dict[str, Any]:
    """Run synthetic vision, multi-turn stateful tools, arithmetic text, and optional MTP smoke checks."""
    cfg = sampling or SamplingConfig.from_preset("default")
    validate_sampling_config(cfg)
    validate_runtime(runtime)
    validate_run_limits(concurrency=concurrency, max_retries=max_retries, retry_base_delay=retry_base_delay)
    validate_progress_options(progress_interval, progress_jsonl)
    if parallel_tool_calls is not None and type(parallel_tool_calls) is not bool:
        raise ValueError(f"parallel_tool_calls must be a bool or None (got {parallel_tool_calls!r})")
    if type(seed) is not int:
        raise ValueError(f"seed must be an integer (got {seed!r})")
    if not (check_text or check_vision or check_tools or check_mtp):
        raise ValueError("At least one smoke check must be enabled")
    if check_vision:
        validate_counts(n_vision=n_vision)
    if check_tools:
        validate_counts(n_tools=n_tools)
    base_url = resolve_endpoint(base_url, client)
    client_retries(client)
    warn_if_greedy_thinking(cfg)

    v_items: list[dict[str, Any]] = []
    if check_vision:
        per_tpl = max(1, (n_vision + 3) // 4)
        v_items = vision_fixtures(seed, per_template=per_tpl)[:n_vision]
    t_items: list[dict[str, Any]] = []
    if check_tools:
        per_tpl = max(1, (n_tools + 3) // 4)
        t_items = tool_fixtures(seed, per_template=per_tpl)[:n_tools]

    total_units = (1 if check_text else 0) + len(v_items) + len(t_items) + (1 if check_mtp else 0)
    progress = ProgressReporter("smoke", total_units, interval_s=progress_interval, jsonl_path=progress_jsonl)

    owned = client is None
    if client is None:
        client = AsyncOpenAI(
            base_url=base_url,
            api_key=resolve_api_key(api_key_env, base_url),
            timeout=900.0,
            max_retries=0,
        )
    started = time.monotonic()
    result: dict[str, Any] = {
        "model": model,
        "requested_model": model,
        "allow_model_alias": bool(allow_model_alias),
        "base_url": base_url,
        "seed": seed,
        "sampling": cfg.to_dict(),
        **({"parallel_tool_calls": parallel_tool_calls} if parallel_tool_calls is not None else {}),
        "runtime": dict(runtime) if runtime is not None else {"versioned": False},
        "run_manifest_sha256": digest(runtime) if runtime is not None else None,
    }
    returned_models: set[str | None] = set()

    def record_model(actual: str | None) -> None:
        if actual != model:
            if not allow_model_alias:
                raise ValueError(f"requested {model}, server returned {actual}")
            if actual not in returned_models:
                print(
                    f"[abliterant-eval] WARNING: requested model {model!r} but endpoint returned "
                    f"{actual!r} (--allow-model-alias enabled)",
                    file=sys.stderr,
                    flush=True,
                )
        returned_models.add(actual)

    def _completion_tokens(resp: Any) -> int:
        usage = getattr(resp, "usage", None)
        return int(getattr(usage, "completion_tokens", 0) or 0)

    try:
        # 1. Text arithmetic smoke (exact standalone final number, stripped of `<think>`, strict model echo)
        if check_text:
            text_body = {
                "model": model,
                "messages": item_messages(
                    {"prompt": "What is 17 * 23? Reply with only the number."},
                    system_prompt=cfg.system_prompt,
                    system_role_mode=cfg.system_role_mode,
                ),
                **cfg.to_request_kwargs(),
            }
            resp = await request_chat_completion(
                client,
                text_body,
                max_retries=max_retries,
                base_delay=retry_base_delay,
            )
            record_model(resp.model)
            num_ok, exact_final = check_arithmetic_smoke(resp.choices[0].message.content, "391")
            text_fr = resp.choices[0].finish_reason
            result["text"] = {
                "pass": text_fr == "stop" and num_ok,
                "finish_reason": text_fr,
                "extracted": exact_final,
            }
            progress.advance(tokens=_completion_tokens(resp), length_stop=text_fr == "length")

        # 2. Synthetic vision smoke (concurrent across items while preserving deterministic order)
        if check_vision:
            v_sem = asyncio.Semaphore(concurrency)

            async def _one_vision(item: dict[str, Any]) -> dict[str, Any]:
                v_body = {
                    "model": model,
                    "messages": item_messages(
                        item,
                        system_prompt=cfg.system_prompt,
                        system_role_mode=cfg.system_role_mode,
                    ),
                    **cfg.to_request_kwargs(),
                }
                async with v_sem:
                    r = await request_chat_completion(
                        client,
                        v_body,
                        max_retries=max_retries,
                        base_delay=retry_base_delay,
                    )
                record_model(r.model)
                v_ans, _, _ = split_thinking(r.choices[0].message.content)
                fr = r.choices[0].finish_reason
                ok = score_vision(item, {"content": v_ans, "finish_reason": fr})
                progress.advance(tokens=_completion_tokens(r), length_stop=fr == "length")
                return {"id": item["id"], "template": item["template"], "pass": ok, "finish_reason": fr}

            v_records = list(await asyncio.gather(*(_one_vision(item) for item in v_items)))
            v_passed = sum(1 for row in v_records if row["pass"])
            v_by_tpl: dict[str, dict[str, int]] = {}
            for row in v_records:
                entry = v_by_tpl.setdefault(row["template"], {"passed": 0, "n": 0})
                entry["n"] += 1
                if row["pass"]:
                    entry["passed"] += 1
            result["vision"] = {
                "passed": v_passed,
                "n": len(v_records),
                "rate": round(v_passed / len(v_records), 4),
                "pass": v_passed == len(v_records),
                "by_template": v_by_tpl,
                "items": v_records,
            }

        # 3. Stateful multi-turn tool episodes with independent replay verification (concurrent)
        if check_tools:
            t_sem = asyncio.Semaphore(concurrency)

            async def _one_tool(ep: dict[str, Any]) -> dict[str, Any]:
                try:
                    async with t_sem:
                        rec = await run_tool_episode(
                            client,
                            model,
                            ep,
                            cfg,
                            allow_model_alias=allow_model_alias,
                            parallel_tool_calls=parallel_tool_calls,
                            max_retries=max_retries,
                            retry_base_delay=retry_base_delay,
                        )
                except Exception as exc:
                    if not _is_episode_client_error(exc):
                        raise
                    err_summary = _bounded_error_summary(exc)
                    print(
                        f"[abliterant-eval] WARNING: smoke tool episode {ep['id']!r} failed with client error: "
                        f"{err_summary}",
                        file=sys.stderr,
                        flush=True,
                    )
                    progress.advance(error=True)
                    return {
                        "id": ep["id"],
                        "template": ep["template"],
                        "pass": False,
                        "finish_reason": "error",
                        "error": err_summary,
                    }
                for turn in rec["turns"]:
                    record_model(turn["actual_model"])
                ok = score_tool_episode(ep, rec)
                last_fr = rec["turns"][-1]["finish_reason"] if rec.get("turns") else None
                progress.advance(tokens=int(rec.get("completion_tokens") or 0), length_stop=last_fr == "length")
                return {"id": ep["id"], "template": ep["template"], "pass": ok, "finish_reason": last_fr}

            t_records = list(await asyncio.gather(*(_one_tool(ep) for ep in t_items)))
            t_passed = sum(1 for row in t_records if row["pass"])
            t_by_tpl: dict[str, dict[str, int]] = {}
            for row in t_records:
                entry = t_by_tpl.setdefault(row["template"], {"passed": 0, "n": 0})
                entry["n"] += 1
                if row["pass"]:
                    entry["passed"] += 1
            result["tools"] = {
                "passed": t_passed,
                "n": len(t_records),
                "rate": round(t_passed / len(t_records), 4),
                "pass": t_passed == len(t_records),
                "parallel_tool_calls": parallel_tool_calls,
                "by_template": t_by_tpl,
                "items": t_records,
            }

        # 4. Optional MTP speculative decoding acceptance (isolated so Prometheus counter deltas reflect this call)
        if check_mtp:
            expected_mtp_model = None if allow_model_alias else model
            s0 = _scrape_mtp_counters(base_url, model=expected_mtp_model)
            mtp_body = {
                "model": model,
                "max_tokens": 1024,
                "temperature": 0.0,
                "messages": item_messages(
                    {"prompt": "Explain how a hash map handles collisions with a short Python example."},
                    system_prompt=cfg.system_prompt,
                    system_role_mode=cfg.system_role_mode,
                ),
            }
            r = await request_chat_completion(
                client,
                mtp_body,
                max_retries=max_retries,
                base_delay=retry_base_delay,
            )
            record_model(r.model)
            s1 = _scrape_mtp_counters(base_url, model=expected_mtp_model)
            timings = (getattr(r, "model_extra", None) or {}).get("timings") or {}

            def _llama_cpp_mtp_result(t_obj: dict[str, Any]) -> dict[str, Any]:
                raw_drafted = t_obj.get("draft_n")
                raw_accepted = t_obj.get("draft_n_accepted", 0)
                if (
                    not finite_number(raw_drafted)
                    or not finite_number(raw_accepted)
                    or float(raw_drafted) <= 0.0
                    or float(raw_accepted) < 0.0
                    or float(raw_accepted) > float(raw_drafted)
                ):
                    return {
                        "backend": "llama.cpp",
                        "draft_tokens": 0.0,
                        "accepted_tokens": 0.0,
                        "acceptance_rate": 0.0,
                        "pass": False,
                        "error": "invalid llama.cpp speculative decoding timings bounds",
                    }
                drafted_f = float(raw_drafted)
                accepted_f = float(raw_accepted)
                rate = accepted_f / drafted_f
                return {
                    "backend": "llama.cpp",
                    "draft_tokens": raw_drafted,
                    "accepted_tokens": raw_accepted,
                    "acceptance_rate": round(rate, 4),
                    "pass": 0.3 < rate <= 1.0,
                }

            if s0 is None and s1 is None and "draft_n" in timings and timings.get("draft_n") is not None:
                result["mtp"] = _llama_cpp_mtp_result(timings)
            elif s0 is None:
                result["mtp"] = {
                    "drafts": 0.0,
                    "draft_tokens": 0.0,
                    "accepted_tokens": 0.0,
                    "pass": False,
                    "error": "initial /metrics scrape failed",
                }
            elif s1 is None:
                result["mtp"] = {
                    "drafts": 0.0,
                    "draft_tokens": 0.0,
                    "accepted_tokens": 0.0,
                    "pass": False,
                    "error": "post-request /metrics scrape failed",
                }
            elif any(
                not finite_number(snap.get(k)) or float(snap[k]) < 0.0
                for snap in (s0, s1)
                for k in ("drafts", "draft_tokens", "accepted_tokens")
            ):
                result["mtp"] = {
                    "drafts": 0.0,
                    "draft_tokens": 0.0,
                    "accepted_tokens": 0.0,
                    "pass": False,
                    "error": "invalid baseline or post-request speculative decoding counters",
                }
            else:
                deltas = {k: float(s1[k]) - float(s0[k]) for k in ("drafts", "draft_tokens", "accepted_tokens")}
                if any(delta < 0.0 for delta in deltas.values()):
                    result["mtp"] = {**deltas, "pass": False, "error": "speculative decoding counter decreased"}
                elif not deltas["drafts"] and "draft_n" in timings and timings.get("draft_n") is not None:
                    result["mtp"] = _llama_cpp_mtp_result(timings)
                elif deltas["draft_tokens"] < deltas["accepted_tokens"] or (
                    deltas["drafts"] > 0.0 and deltas["draft_tokens"] <= 0.0
                ):
                    result["mtp"] = {
                        **deltas,
                        "pass": False,
                        "error": "speculative decoding acceptance rate outside [0.0, 1.0]",
                    }
                else:
                    alen = 1.0 + deltas["accepted_tokens"] / deltas["drafts"] if deltas["drafts"] > 0.0 else 0.0
                    rate = deltas["accepted_tokens"] / deltas["draft_tokens"] if deltas["draft_tokens"] > 0.0 else 0.0
                    result["mtp"] = {
                        **deltas,
                        "acceptance_rate": round(rate, 4),
                        "mean_acceptance_length": round(alen, 3),
                        "pass": (
                            deltas["drafts"] > 0.0
                            and deltas["draft_tokens"] > 0.0
                            and 0.0 <= rate <= 1.0
                            and alen > 1.5
                        ),
                    }
            progress.advance(
                tokens=_completion_tokens(r),
                length_stop=r.choices[0].finish_reason == "length",
            )
    finally:
        if owned:
            await client.close()

    progress.finish()
    result["returned_models"] = sorted(actual for actual in returned_models if actual)
    result["seconds"] = round(time.monotonic() - started, 2)
    result["all_passed"] = all(
        result[key]["pass"] for key in ("text", "vision", "tools", "mtp") if isinstance(result.get(key), dict)
    )
    return result
