"""Convert the authors' entity-tracking templates to deterministic JSONL.

The source templates come from:
https://github.com/karolinadrozdz/entity_tracking_EMNLP

This converter intentionally imports the released templates from a separately
cloned checkout instead of copying them into this repository.  It recreates the
paper's implicit-task pairing while recording the latent state needed to audit
every item.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
OBJECTS_PER_COMPLEXITY = {1: 1, 2: 1, 3: 2, 4: 3, 5: 4}
TEMPLATE_FILES = {
    "standard": "text_templates.py",
    "pseudoword": "text_templates_pseudo.py",
    "improbable": "text_templates_improbal.py",
}


@dataclass(frozen=True)
class TemplateSource:
    name: str
    path: Path
    sha256: str


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_stimuli_dir(authors_repo: Path) -> Path:
    candidates = [authors_repo / "src" / "stimuli", authors_repo]
    for candidate in candidates:
        if all((candidate / filename).is_file() for filename in TEMPLATE_FILES.values()):
            return candidate.resolve()
    expected = ", ".join(TEMPLATE_FILES.values())
    raise FileNotFoundError(
        f"Could not find the authors' templates under {authors_repo}; expected {expected}"
    )


def load_story_template(source: TemplateSource) -> Any:
    module_name = f"entity_tracking_{source.name}_{source.sha256[:12]}"
    spec = importlib.util.spec_from_file_location(module_name, source.path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import template module {source.path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    story_template = getattr(module, "StoryTemplate", None)
    if story_template is None:
        raise AttributeError(f"{source.path} does not define StoryTemplate")
    return story_template


def last_location(actions: list[dict[str, Any]], target_object: str) -> str:
    for action in reversed(actions):
        if action.get("object") == target_object and action.get("to") is not None:
            return str(action["to"])
    raise ValueError(f"No final location found for target object {target_object!r}")


def generate_template_records(
    template_name: str,
    story_template_class: Any,
    stories_per_condition: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Generate all 11 complexity/focus conditions for one template family."""
    if stories_per_condition < 1:
        raise ValueError("stories_per_condition must be positive")

    # The released templates use the module-level random generator.  Saving and
    # restoring its state makes this function deterministic without perturbing a
    # caller's random stream.
    previous_random_state = random.getstate()
    random.seed(seed)
    try:
        template = story_template_class()
        locations = [str(value) for value in template.locations]
        if len(set(locations)) < 3:
            raise ValueError("The paper's contrast construction requires at least three locations")

        records: list[dict[str, Any]] = []
        for complexity, object_count in OBJECTS_PER_COMPLEXITY.items():
            for focus_index in range(object_count):
                for story_index in range(stories_per_condition):
                    story = str(template.generate_story(complexity))
                    details = template.details
                    objects = [str(value) for value in details["objects"]]
                    categories = [str(value) for value in details["object_categories"]]
                    actions = details["actions"]
                    if len(objects) != object_count:
                        raise ValueError(
                            f"Template {template_name} C{complexity} produced {len(objects)} "
                            f"objects; expected {object_count}"
                        )

                    target_object = objects[focus_index]
                    correct_location = last_location(actions, target_object)
                    incorrect_location = random.choice([
                        location for location in locations if location != correct_location
                    ])
                    destination = random.choice([
                        location for location in locations
                        if location not in {correct_location, incorrect_location}
                    ])
                    character = str(details["character"])
                    correct_completion = (
                        f" Later, {character} picked up the {target_object} from the "
                        f"{correct_location} and placed it into the {incorrect_location}."
                    )
                    incorrect_completion = (
                        f" Later, {character} picked up the {target_object} from the "
                        f"{incorrect_location} and placed it into the {destination}."
                    )
                    item_id = (
                        f"{template_name}-s{seed}-c{complexity}-f{focus_index}-"
                        f"{story_index:04d}"
                    )
                    records.append({
                        "schema_version": SCHEMA_VERSION,
                        "item_id": item_id,
                        "template": template_name,
                        "complexity": complexity,
                        "focus_position": focus_index,
                        "story_index": story_index,
                        "generator_seed": seed,
                        "object_category": categories[focus_index],
                        "target_object": target_object,
                        "correct_location": correct_location,
                        "incorrect_location": incorrect_location,
                        "story": story,
                        "correct_completion": correct_completion,
                        "incorrect_completion": incorrect_completion,
                        "prompt_good": story + correct_completion,
                        "prompt_bad": story + incorrect_completion,
                        "actions": actions,
                    })
        return records
    finally:
        random.setstate(previous_random_state)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--authors-repo", type=Path, required=True,
        help="Checkout of karolinadrozdz/entity_tracking_EMNLP or its src/stimuli directory",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stories-per-condition", type=int, default=50)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--templates", nargs="+", choices=list(TEMPLATE_FILES) + ["all"], default=["all"],
    )
    args = parser.parse_args()
    if args.stories_per_condition < 1:
        parser.error("--stories-per-condition must be positive")
    if "all" in args.templates and len(args.templates) != 1:
        parser.error("Use --templates all by itself, or list individual templates")
    return args


def main() -> None:
    args = parse_args()
    stimuli_dir = resolve_stimuli_dir(args.authors_repo)
    selected = list(TEMPLATE_FILES) if args.templates == ["all"] else args.templates
    all_records: list[dict[str, Any]] = []
    sources = []

    for name in selected:
        path = stimuli_dir / TEMPLATE_FILES[name]
        source = TemplateSource(name, path, file_sha256(path))
        story_template_class = load_story_template(source)
        # Reset every family to the same stream so character, location, adjective,
        # and distractor choices are matched across semantic template variants.
        template_seed = args.seed
        records = generate_template_records(
            name, story_template_class, args.stories_per_condition, template_seed,
        )
        write_jsonl(args.out_dir / f"{name}.jsonl", records)
        all_records.extend(records)
        sources.append({"template": name, "path": str(path), "sha256": source.sha256})
        print(f"Wrote {len(records)} {name} items")

    write_jsonl(args.out_dir / "all.jsonl", all_records)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source_repository": "https://github.com/karolinadrozdz/entity_tracking_EMNLP",
        "stimuli_dir": str(stimuli_dir),
        "seed": args.seed,
        "stories_per_condition": args.stories_per_condition,
        "templates": selected,
        "conditions_per_template": sum(OBJECTS_PER_COMPLEXITY.values()),
        "items_per_template": sum(OBJECTS_PER_COMPLEXITY.values()) * args.stories_per_condition,
        "total_items": len(all_records),
        "sources": sources,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    print(f"Wrote {len(all_records)} total items to {args.out_dir / 'all.jsonl'}")


if __name__ == "__main__":
    main()
