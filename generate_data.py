"""Generate validated TinyStories-style data for the architecture experiment.

The script deliberately separates deterministic prompt planning from API calls.  A
run can therefore be audited, resumed, and repeated with the same prompt mix even
though model sampling itself is not deterministic.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
FEATURES = {
    "dialogue": "include at least one short line of dialogue",
    "bad_ending": "have a sad or otherwise bad ending",
    "moral": "end with a clear, child-friendly moral",
    "plot_twist": "include a simple plot twist",
    "foreshadowing": "foreshadow an event that happens later",
    "conflict": "include a simple conflict that affects the plot",
}
TRACKING_FOCI = {
    "object_location": "Move one named object at least twice and keep its final location unambiguous.",
    "possession": "Pass one named object between at least three characters and keep its final owner unambiguous.",
    "state_change": "Change one object's state at least twice (for example open/closed, wet/dry, or full/empty).",
    "quantity": "Add or remove a small number of objects in steps and keep the final count unambiguous.",
    "event_order": "Include at least three clearly ordered actions whose order matters to the ending.",
    "identity": "Use two named characters and make it unambiguous who performed each important action.",
}
SYSTEM_PROMPT = (
    "You create safe, coherent short stories for very young children. Follow every "
    "constraint exactly. Do not mention the instructions or explain your choices."
)
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "story": {"type": "string"},
    },
    "required": ["title", "story"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Plan:
    sample_id: str
    index: int
    noun: str
    verb: str
    adjective: str
    features: tuple[str, ...]
    tracking_focus: str | None
    prompt: str


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    errors: tuple[str, ...]
    word_count: int
    paragraph_count: int
    max_repeated_four_gram: int


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_vocabulary(path: Path) -> dict[str, list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    required = ("nouns", "verbs", "adjectives")
    for key in required:
        values = data.get(key)
        if not isinstance(values, list) or not values:
            raise ValueError(f"Vocabulary field {key!r} must be a non-empty list")
        cleaned = [str(value).strip().lower() for value in values]
        if any(not re.fullmatch(r"[a-z]+(?:-[a-z]+)?", value) for value in cleaned):
            raise ValueError(f"Vocabulary field {key!r} contains a non-simple word")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError(f"Vocabulary field {key!r} contains duplicates")
        data[key] = cleaned
    return {key: data[key] for key in required}


def build_prompt(
    noun: str,
    verb: str,
    adjective: str,
    features: tuple[str, ...],
    tracking_focus: str | None,
    min_words: int,
    max_words: int,
) -> str:
    lines = [
        "Write a short story in 3-5 paragraphs using only simple language that a 3-4-year-old could understand.",
        f"Use each of these exact words naturally at least once: noun \"{noun}\", verb \"{verb}\", adjective \"{adjective}\".",
        f"Keep the story between {min_words} and {max_words} words.",
    ]
    if features:
        lines.append("Story features: " + "; ".join(FEATURES[name] for name in features) + ".")
    if tracking_focus:
        lines.append("Memory/tracking requirement: " + TRACKING_FOCI[tracking_focus])
    lines.append("Use different names and situations across stories. Return only the requested structured result.")
    return "\n".join(lines)


def make_plans(
    count: int,
    seed: int,
    vocabulary: dict[str, list[str]],
    min_features: int,
    max_features: int,
    tracking_probability: float,
    min_words: int,
    max_words: int,
) -> list[Plan]:
    rng = random.Random(seed)
    feature_names = tuple(FEATURES)
    focus_names = tuple(TRACKING_FOCI)
    tracking_count = round(count * tracking_probability)
    tracking_schedule: list[str | None] = [
        focus_names[index % len(focus_names)] for index in range(tracking_count)
    ] + [None] * (count - tracking_count)
    rng.shuffle(tracking_schedule)
    plans = []
    for index in range(count):
        noun = rng.choice(vocabulary["nouns"])
        verb = rng.choice(vocabulary["verbs"])
        adjective = rng.choice(vocabulary["adjectives"])
        feature_count = rng.randint(min_features, max_features)
        features = tuple(sorted(rng.sample(feature_names, feature_count)))
        tracking_focus = tracking_schedule[index]
        identity = {
            "seed": seed,
            "index": index,
            "noun": noun,
            "verb": verb,
            "adjective": adjective,
            "features": features,
            "tracking_focus": tracking_focus,
        }
        sample_id = hashlib.sha256(canonical_json(identity).encode()).hexdigest()[:20]
        plans.append(Plan(
            sample_id=sample_id,
            index=index,
            noun=noun,
            verb=verb,
            adjective=adjective,
            features=features,
            tracking_focus=tracking_focus,
            prompt=build_prompt(
                noun, verb, adjective, features, tracking_focus, min_words, max_words,
            ),
        ))
    return plans


def normalize_story(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    paragraphs = [re.sub(r"[ \t]+", " ", part.strip()) for part in re.split(r"\n\s*\n", text)]
    return "\n\n".join(part for part in paragraphs if part)


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+(?:[-'][A-Za-z]+)?", text)


def repeated_four_gram_count(tokens: list[str]) -> int:
    counts: dict[tuple[str, ...], int] = {}
    lowered = [token.lower() for token in tokens]
    for index in range(max(0, len(lowered) - 3)):
        gram = tuple(lowered[index:index + 4])
        counts[gram] = counts.get(gram, 0) + 1
    return max(counts.values(), default=0)


def validate_story(story: str, plan: Plan, min_words: int, max_words: int) -> ValidationResult:
    story = normalize_story(story)
    tokens = words(story)
    paragraph_count = len(re.split(r"\n\s*\n", story)) if story else 0
    errors = []
    if not min_words <= len(tokens) <= max_words:
        errors.append(f"word count {len(tokens)} is outside [{min_words}, {max_words}]")
    if not 3 <= paragraph_count <= 5:
        errors.append(f"paragraph count {paragraph_count} is outside [3, 5]")
    lower_tokens = {token.lower() for token in tokens}
    for label, value in (("noun", plan.noun), ("verb", plan.verb), ("adjective", plan.adjective)):
        if value.lower() not in lower_tokens:
            errors.append(f"missing exact {label} {value!r}")
    if "dialogue" in plan.features and not re.search(r"[\"“][^\"”\n]{2,}[\"”]", story):
        errors.append("dialogue feature requested but no quoted dialogue was found")
    paragraphs = [part.casefold() for part in re.split(r"\n\s*\n", story)]
    if len(paragraphs) != len(set(paragraphs)):
        errors.append("duplicate paragraph detected")
    repeated = repeated_four_gram_count(tokens)
    if repeated > 3:
        errors.append(f"a four-gram repeats {repeated} times")
    return ValidationResult(not errors, tuple(errors), len(tokens), paragraph_count, repeated)


def four_grams(text: str) -> set[tuple[str, ...]]:
    tokens = [token.lower() for token in words(text)]
    return {tuple(tokens[index:index + 4]) for index in range(max(0, len(tokens) - 3))}


class DedupeIndex:
    def __init__(self, threshold: float):
        self.threshold = threshold
        self._entries: list[tuple[str, set[tuple[str, ...]]]] = []
        self._lock = threading.Lock()

    def add_existing(self, sample_id: str, story: str) -> None:
        with self._lock:
            self._entries.append((sample_id, four_grams(story)))

    def check_and_add(self, sample_id: str, story: str) -> tuple[bool, str | None, float]:
        candidate = four_grams(story)
        with self._lock:
            closest_id, closest_score = None, 0.0
            for other_id, other in self._entries:
                union = len(candidate | other)
                score = len(candidate & other) / union if union else 1.0
                if score > closest_score:
                    closest_id, closest_score = other_id, score
            if closest_score >= self.threshold:
                return False, closest_id, closest_score
            self._entries.append((sample_id, candidate))
            return True, closest_id, closest_score


class ProgressDisplay:
    """Thread-safe terminal progress and an append-only diagnostic log."""

    def __init__(
        self,
        total: int,
        log_path: Path,
        interval: float = 2.0,
        enabled: bool = True,
        verbose: bool = False,
    ):
        self.total = total
        self.log_path = log_path
        self.interval = interval
        self.enabled = enabled
        self.verbose = verbose
        self.started_at = time.monotonic()
        self.completed = 0
        self.accepted = 0
        self.rejected = 0
        self.active: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._is_tty = sys.stderr.isatty()

    def __enter__(self) -> "ProgressDisplay":
        self.log("run", f"starting {self.total} pending samples")
        if self.enabled:
            self._render()
            self._thread = threading.Thread(target=self._heartbeat, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.interval + 1)
        if self.enabled:
            self._render(final=True)
        if exc_value:
            self.log("run", f"stopped with {type(exc_value).__name__}: {exc_value}", console=True)

    def log(self, sample_id: str, message: str, console: bool = False) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        line = f"{timestamp} sample={sample_id} {message}"
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            if console or self.verbose:
                self._clear_tty_line()
                print(line, file=sys.stderr, flush=True)

    def update(self, sample_id: str, message: str) -> None:
        with self._lock:
            original_start = self.active.get(sample_id, ("", time.monotonic()))[1]
            self.active[sample_id] = (message, original_start)
        self.log(sample_id, message)

    def finish(self, sample_id: str, status: str) -> None:
        with self._lock:
            self.active.pop(sample_id, None)
            self.completed += 1
            self.accepted += status == "accepted"
            self.rejected += status == "rejected"
        self.log(sample_id, status, console=status == "rejected")
        if self.enabled:
            self._render()

    def _heartbeat(self) -> None:
        while not self._stop.wait(self.interval):
            self._render()

    def _clear_tty_line(self) -> None:
        if self._is_tty and self.enabled:
            print("\r\033[2K", end="", file=sys.stderr)

    def _render(self, final: bool = False) -> None:
        with self._lock:
            completed = self.completed
            accepted = self.accepted
            rejected = self.rejected
            active = list(self.active.items())
        elapsed = time.monotonic() - self.started_at
        width = 24
        filled = width if self.total == 0 else int(width * completed / self.total)
        bar = "#" * filled + "-" * (width - filled)
        active_text = ""
        if active:
            sample_id, (message, started) = max(active, key=lambda item: item[1][1])
            active_text = f" | {len(active)} active; {sample_id[:8]} {message} ({time.monotonic() - started:.0f}s)"
        line = (
            f"Generating [{bar}] {completed}/{self.total} "
            f"accepted={accepted} rejected={rejected} elapsed={elapsed:.0f}s{active_text}"
        )
        if self._is_tty:
            print("\r\033[2K" + line, end="\n" if final else "", file=sys.stderr, flush=True)
        else:
            print(line, file=sys.stderr, flush=True)


class OpenAIResponsesClient:
    def __init__(self, api_key: str, base_url: str, timeout: float, request_retries: int):
        self.api_key = api_key
        self.url = base_url.rstrip("/") + "/responses"
        self.timeout = timeout
        self.request_retries = request_retries

    def generate(
        self,
        plan: Plan,
        model: str,
        temperature: float,
        max_output_tokens: int,
        feedback: tuple[str, ...] = (),
        progress: ProgressDisplay | None = None,
        generation_attempt: int = 1,
    ) -> tuple[dict[str, str], str | None]:
        prompt = plan.prompt
        if feedback:
            prompt += "\n\nThe previous draft failed validation. Fix all of these issues: " + "; ".join(feedback)
        body = {
            "model": model,
            "input": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "store": False,
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "tiny_story",
                    "strict": True,
                    "schema": OUTPUT_SCHEMA,
                }
            },
        }
        response = self._post(body, plan.sample_id, generation_attempt, progress)
        output_text = None
        for item in response.get("output", []):
            if item.get("type") != "message":
                continue
            for content in item.get("content", []):
                if content.get("type") == "refusal":
                    raise RuntimeError(f"Model refused the request: {content.get('refusal', 'unknown reason')}")
                if content.get("type") == "output_text":
                    output_text = content.get("text")
                    break
        if not output_text:
            raise RuntimeError(f"Response {response.get('id', '<unknown>')} had no output text")
        parsed = json.loads(output_text)
        if set(parsed) != {"title", "story"} or not all(isinstance(value, str) for value in parsed.values()):
            raise RuntimeError("Structured output did not match the expected title/story object")
        return parsed, response.get("id")

    def _post(
        self,
        body: dict[str, Any],
        sample_id: str = "unknown",
        generation_attempt: int = 1,
        progress: ProgressDisplay | None = None,
    ) -> dict[str, Any]:
        payload = canonical_json(body).encode("utf-8")
        for attempt in range(self.request_retries + 1):
            client_request_id = str(uuid.uuid4())
            request = urllib.request.Request(
                self.url,
                data=payload,
                method="POST",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "X-Client-Request-Id": client_request_id,
                },
            )
            request_started = time.monotonic()
            if progress:
                progress.update(
                    sample_id,
                    f"generation {generation_attempt}: API request {attempt + 1}/{self.request_retries + 1}",
                )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    result = json.loads(response.read().decode("utf-8"))
                    if progress:
                        elapsed = time.monotonic() - request_started
                        server_request_id = response.headers.get("x-request-id", "unknown")
                        progress.log(
                            sample_id,
                            f"API response received in {elapsed:.1f}s "
                            f"client_request_id={client_request_id} server_request_id={server_request_id}",
                        )
                    return result
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")
                retryable = error.code in {408, 409, 429} or 500 <= error.code < 600
                if not retryable or attempt == self.request_retries:
                    raise RuntimeError(
                        f"OpenAI API returned HTTP {error.code} "
                        f"(client request {client_request_id}): {detail}"
                    ) from error
                retry_after = error.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after else 2 ** attempt
                except ValueError:
                    delay = 2 ** attempt
                reason = f"HTTP {error.code}"
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt == self.request_retries:
                    raise RuntimeError(
                        f"OpenAI API request failed (client request {client_request_id}): {error}"
                    ) from error
                delay = 2 ** attempt
                reason = f"{type(error).__name__}: {error}"
            if progress:
                progress.log(
                    sample_id,
                    f"request failed after {time.monotonic() - request_started:.1f}s: {reason}; "
                    f"retrying in {delay:.1f}s client_request_id={client_request_id}",
                    console=True,
                )
                progress.update(sample_id, f"waiting {delay:.1f}s before API retry")
            time.sleep(delay + random.random() * 0.25)
        raise AssertionError("unreachable")


class JsonlWriter:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, sort_keys=True)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON on {path}:{line_number}") from error
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def write_summary(out_dir: Path, sample_path: Path, reject_path: Path, planned: int) -> None:
    samples = {record["sample_id"]: record for record in read_jsonl(sample_path)}
    rejected_ids = {
        record["sample_id"] for record in read_jsonl(reject_path)
        if record["sample_id"] not in samples
    }
    lengths = [record["validation"]["word_count"] for record in samples.values()]
    feature_counts = Counter(
        feature for record in samples.values() for feature in record.get("features", [])
    )
    focus_counts = Counter(
        record.get("tracking_focus") or "none" for record in samples.values()
    )
    summary = {
        "planned": planned,
        "accepted": len(samples),
        "rejected": len(rejected_ids),
        "pending": max(0, planned - len(samples) - len(rejected_ids)),
        "acceptance_rate": len(samples) / planned if planned else 0.0,
        "word_count": {
            "min": min(lengths) if lengths else None,
            "max": max(lengths) if lengths else None,
            "mean": sum(lengths) / len(lengths) if lengths else None,
        },
        "feature_counts": dict(sorted(feature_counts.items())),
        "tracking_focus_counts": dict(sorted(focus_counts.items())),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )


def generate_one(
    plan: Plan,
    client: OpenAIResponsesClient,
    args: argparse.Namespace,
    dedupe: DedupeIndex,
    progress: ProgressDisplay | None = None,
) -> tuple[str, dict[str, Any]]:
    feedback: tuple[str, ...] = ()
    attempts = []
    for attempt in range(1, args.max_attempts + 1):
        if progress:
            progress.update(plan.sample_id, f"generation attempt {attempt}/{args.max_attempts}")
        try:
            result, response_id = client.generate(
                plan, args.model, args.temperature, args.max_output_tokens, feedback,
                progress, attempt,
            )
            story = normalize_story(result["story"])
            validation = validate_story(story, plan, args.min_words, args.max_words)
            errors = list(validation.errors)
            if not result["title"].strip():
                errors.append("title is empty")
            closest_id, similarity = None, 0.0
            if validation.valid:
                unique, closest_id, similarity = dedupe.check_and_add(plan.sample_id, story)
                if not unique:
                    errors.append(
                        f"too similar to sample {closest_id} (four-gram Jaccard {similarity:.3f})"
                    )
            attempts.append({
                "attempt": attempt,
                "errors": errors,
                "response_id": response_id,
                "title": result["title"].strip(),
                "story": story,
            })
            if not errors:
                return "accepted", {
                    "schema_version": SCHEMA_VERSION,
                    "sample_id": plan.sample_id,
                    "index": plan.index,
                    "seed": args.seed,
                    "model": args.model,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "title": result["title"].strip(),
                    "story": story,
                    "noun": plan.noun,
                    "verb": plan.verb,
                    "adjective": plan.adjective,
                    "features": list(plan.features),
                    "tracking_focus": plan.tracking_focus,
                    "prompt": plan.prompt,
                    "attempt": attempt,
                    "api_response_id": response_id,
                    "validation": {
                        **asdict(validation),
                        "errors": [],
                        "closest_sample_id": closest_id,
                        "closest_similarity": similarity,
                    },
                }
            feedback = tuple(errors)
            if progress:
                progress.log(
                    plan.sample_id,
                    "validation failed: " + "; ".join(errors),
                    console=True,
                )
        except Exception as error:  # preserve the failed plan so long runs remain resumable
            feedback = (str(error),)
            attempts.append({"attempt": attempt, "errors": list(feedback), "response_id": None})
            if progress:
                progress.log(plan.sample_id, f"generation error: {error}", console=True)
    return "rejected", {
        "schema_version": SCHEMA_VERSION,
        "sample_id": plan.sample_id,
        "index": plan.index,
        "prompt": plan.prompt,
        "attempts": attempts,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True, help="Number of prompt plans")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--vocabulary", type=Path,
        default=Path(__file__).with_name("story_vocabulary.json"),
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--min-words", type=int, default=120)
    parser.add_argument("--max-words", type=int, default=220)
    parser.add_argument("--min-features", type=int, default=0)
    parser.add_argument("--max-features", type=int, default=2)
    parser.add_argument("--tracking-probability", type=float, default=0.75)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-attempts", type=int, default=3, help="Validated generation attempts per plan")
    parser.add_argument("--request-retries", type=int, default=5, help="Retries for transient HTTP failures")
    parser.add_argument("--request-timeout", type=float, default=90.0)
    parser.add_argument("--max-output-tokens", type=int, default=1000)
    parser.add_argument("--max-similarity", type=float, default=0.85)
    parser.add_argument(
        "--progress-interval", type=float, default=2.0,
        help="Seconds between progress heartbeats (default: 2)",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable the live progress display")
    parser.add_argument("--verbose", action="store_true", help="Print every request-state change")
    parser.add_argument("--dry-run", action="store_true", help="Write deterministic plans without API calls")
    args = parser.parse_args()
    if args.count < 1 or args.workers < 1 or args.max_attempts < 1:
        parser.error("--count, --workers, and --max-attempts must be positive")
    if not 0 <= args.tracking_probability <= 1:
        parser.error("--tracking-probability must be between 0 and 1")
    if not 0 <= args.min_features <= args.max_features <= len(FEATURES):
        parser.error(f"feature counts must satisfy 0 <= min <= max <= {len(FEATURES)}")
    if not 1 <= args.min_words <= args.max_words:
        parser.error("word limits must satisfy 1 <= min <= max")
    if not 0 < args.max_similarity <= 1:
        parser.error("--max-similarity must be in (0, 1]")
    if args.progress_interval <= 0:
        parser.error("--progress-interval must be positive")
    return args


def main() -> None:
    args = parse_args()
    vocabulary = load_vocabulary(args.vocabulary)
    vocabulary_hash = hashlib.sha256(canonical_json(vocabulary).encode()).hexdigest()
    plans = make_plans(
        args.count, args.seed, vocabulary, args.min_features, args.max_features,
        args.tracking_probability, args.min_words, args.max_words,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = args.out_dir / "plans.jsonl"
    sample_path = args.out_dir / "samples.jsonl"
    reject_path = args.out_dir / "rejected.jsonl"
    log_path = args.out_dir / "generation.log"
    manifest_path = args.out_dir / "manifest.json"
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "count": args.count,
        "seed": args.seed,
        "model": args.model,
        "temperature": args.temperature,
        "min_words": args.min_words,
        "max_words": args.max_words,
        "min_features": args.min_features,
        "max_features": args.max_features,
        "tracking_probability": args.tracking_probability,
        "max_similarity": args.max_similarity,
        "vocabulary": str(args.vocabulary.resolve()),
        "vocabulary_sha256": vocabulary_hash,
    }
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise SystemExit(
                f"{args.out_dir} belongs to a run with different settings; choose another --out-dir"
            )
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_jsonl(plan_path, [{**asdict(plan), "features": list(plan.features)} for plan in plans])
    print(f"Planned {len(plans)} samples in {plan_path}")
    if args.dry_run:
        print("Dry run complete; no API requests were made.")
        return

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is required unless --dry-run is used")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    client = OpenAIResponsesClient(api_key, base_url, args.request_timeout, args.request_retries)
    existing = read_jsonl(sample_path)
    completed = {record["sample_id"] for record in existing}
    dedupe = DedupeIndex(args.max_similarity)
    for record in existing:
        dedupe.add_existing(record["sample_id"], record["story"])
    pending = [plan for plan in plans if plan.sample_id not in completed]
    print(f"Resuming with {len(completed)} accepted and {len(pending)} pending samples")
    sample_writer, reject_writer = JsonlWriter(sample_path), JsonlWriter(reject_path)
    accepted = rejected = 0
    with ProgressDisplay(
        len(pending), log_path, args.progress_interval, not args.no_progress, args.verbose,
    ) as progress:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(generate_one, plan, client, args, dedupe, progress): plan
                for plan in pending
            }
            for future in concurrent.futures.as_completed(futures):
                plan = futures[future]
                try:
                    status, record = future.result()
                except Exception as error:
                    progress.log(plan.sample_id, f"unexpected worker error: {error}", console=True)
                    status, record = "rejected", {
                        "schema_version": SCHEMA_VERSION,
                        "sample_id": plan.sample_id,
                        "index": plan.index,
                        "prompt": plan.prompt,
                        "attempts": [{"attempt": 0, "errors": [str(error)], "response_id": None}],
                    }
                (sample_writer if status == "accepted" else reject_writer).append(record)
                accepted += status == "accepted"
                rejected += status == "rejected"
                progress.finish(record["sample_id"], status)
    write_summary(args.out_dir, sample_path, reject_path, len(plans))
    print(f"Run complete: {accepted} accepted, {rejected} rejected, {len(completed)} previously accepted")


if __name__ == "__main__":
    main()
