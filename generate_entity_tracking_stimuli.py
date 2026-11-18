"""Generate entity-tracking stories that end with a query about a container:

    ... He took the shell out of the bucket and put it in the bag. ... Later, he opened the {dst} and took out the shell.

Every container is mentioned in the story, factors are balanced independently, the
last-mentioned container is correct in 1/k of items, and each story is rendered k times
with the container nouns rotated (plus a pseudoword-object copy).

Templates are always checked for structure (events end on their destination container;
fillers, queries and scenario text never name a container or object). Optional checks:
  --audit                    check templates.py against SimpleStories: content words are frequent,
                             pseudowords are absent, name genders match the corpus.
  --naturalness-checkpoint   compare a trained model's loss on each template (ignoring names,
                             containers, objects and adjectives) with its loss on real
                             SimpleStories sentences.
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from entity_tracking.templates import (
    ADJECTIVES, ALL_EVENTS, ALL_QUERIES, ALL_SCENARIOS, CONNECTIVES, CONTAINERS, FILLERS, TAGS, EVENTS, NAMES, PSEUDOWORDS, QUERIES, RELATIONS, SCENARIOS,
)

LEVELS = {
    "n_containers": [2, 3, 4],
    "n_objects": [1, 2, 3, 4],
    "target_moves": [0, 1, 2, 3],
    "distractor_moves": [0, 1, 2],
    "two_agents": [False, True],
    "filler_after": [0, 1, 3],
    "decoy": [False, False, True],
    "same_noun": [False, True],
}


def make_design(n, rng, split, query=None):
    levels = dict(LEVELS, query=[query] if query else list(QUERIES[split]), scenario=list(SCENARIOS[split]))
    columns = {}
    for name, values in levels.items():
        columns[name] = [values[i % len(values)] for i in range(n)]
        rng.shuffle(columns[name])
    design = [{"split": split, **{name: columns[name][i] for name in levels}} for i in range(n)]
    # The last-mentioned container is the answer in 1/k of items, so recency is at chance.
    for k in LEVELS["n_containers"]:
        rows = [row for row in design if row["n_containers"] == k]
        flags = [i % k == 0 for i in range(len(rows))]
        rng.shuffle(flags)
        for row, flag in zip(rows, flags):
            row["recency_congruent"] = flag
    return design


def moves(obj, start, count, k, rng):
    events = []
    for _ in range(count):
        dst = rng.choice([c for c in range(k) if c != start])
        events.append({"kind": "move", "obj": obj, "src": start, "dst": dst})
        start = dst
    return events


def last_update(events, obj):
    return max(i for i, e in enumerate(events) if e.get("obj") == obj)


def sample_events(f, rng):
    k, n = f["n_containers"], f["n_objects"]
    target = rng.randrange(n)
    others = [o for o in range(n) if o != target]
    if not others:
        f["distractor_moves"], f["same_noun"] = 0, False
    sibling = rng.choice(others) if f["same_noun"] else None

    while True:
        streams = {o: [{"kind": "put", "obj": o, "dst": rng.randrange(k)}] for o in range(n)}
        streams[target] += moves(target, streams[target][0]["dst"], f["target_moves"], k, rng)
        for o, count in Counter(rng.choice(others) for _ in range(f["distractor_moves"])).items():
            streams[o] += moves(o, streams[o][0]["dst"], count, k, rng)
        final = [streams[o][-1]["dst"] for o in range(n)]
        if sibling is None or final[sibling] != final[target]:
            break
    truth = final[target]

    # Interleave the objects' events randomly, introducing objects in order.
    events, pos = [], [0] * n
    while len(events) < sum(len(s) for s in streams.values()):
        ready = [o for o in range(n) if pos[o] < len(streams[o]) and (o == 0 or pos[o - 1] > 0)]
        o = rng.choice(ready)
        events.append(streams[o][pos[o]])
        pos[o] += 1
    for _ in range(rng.choice([0, 1, 1, 2])):
        events.insert(rng.randint(1, len(events)), {"kind": "look", "dst": rng.randrange(k)})

    if (events[-1]["dst"] == truth) != f["recency_congruent"]:
        if f["recency_congruent"]:
            events.append(events.pop(last_update(events, target)))
        else:
            events.append({"kind": "look", "dst": rng.choice([c for c in range(k) if c != truth])})

    i = last_update(events, target)
    if f["decoy"]:
        choices = [c for c in range(k) if c not in (events[i]["dst"], events[i].get("src"))]
        if choices:
            events[i] = dict(events[i], decoy=rng.choice(choices))
        else:
            f["decoy"] = False
    f["events_after_target"] = len(events) - 1 - i

    for _ in range(f["filler_after"]):
        events.insert(rng.randint(i + 1, len(events)), {"kind": "filler"})
    for _ in range(rng.choice([0, 0, 1, 2])):
        events.insert(rng.randint(1, len(events)), {"kind": "filler"})
    for e in events:
        e["agent"] = rng.randrange(2) if f["two_agents"] else 0
    if f["two_agents"] and all(e["agent"] == 0 for e in events if e["kind"] != "filler"):
        rng.choice([e for e in events if e["kind"] != "filler"])["agent"] = 1
    return events, target, sibling, final


TAG = re.compile(r"^\[([^\]]*)\]\s*")


def parse(template):
    """'[indoor dst:lid] text' -> ({'indoor', 'dst:lid'}, 'text')."""
    match = TAG.match(template)
    return (set(match.group(1).split()) if match else set()), TAG.sub("", template)


def fitting(templates, tags, features):
    """Templates whose tags the story has and whose dst:feature every container has."""
    out = []
    for template in templates:
        need, text = parse(template)
        slot = {x[len("dst:"):] for x in need if x.startswith("dst:")}
        if need - {"dst:" + x for x in slot} <= tags and slot <= features:
            out.append(text)
    return out


def article(word):
    return ("an " if word[0] in "aeiou" else "a ") + word


def render(events, f, chars, relation, containers, objects, target, rng):
    """Return [(kind, template, text)]. The rng calls never depend on the words, so the
    same seed gives the same story for every rotation and noun type."""
    scenario = SCENARIOS[f["split"]][f["scenario"]]
    tags = set(scenario["tags"].split())
    # Features shared by every container, since each one fills {dst} in some rotation.
    features = set.intersection(*(set(CONTAINERS[c].split()) for c in containers))
    pronoun = {"f": "she", "m": "he"}
    possessive = {"f": "her", "m": "his"}
    (a_name, a_gender) = chars[0]
    sentences = []
    prev = [None]

    def add(kind, template, agent=None, **words):
        if re.search(r"\{(Ag|ag|Pro|pro|pos)\}", template):
            name, gender = chars[agent]
            ref = pronoun[gender] if agent == prev[0] and rng.random() < 0.7 else name
            words.update(Ag=ref[0].upper() + ref[1:], ag=ref,
                         Pro=pronoun[gender].capitalize(), pro=pronoun[gender], pos=possessive[gender])
            prev[0] = agent
        text = template.format(**words)
        sentences.append((kind, template, text[0].upper() + text[1:]))

    names = {"A": a_name, "A_pos": possessive[a_gender]}
    opener_tags, opener = parse(rng.choice(scenario["openers_two" if len(chars) == 2 else "openers"]))
    tags |= opener_tags
    if len(chars) == 2:
        add("opener", opener, B=chars[1][0], rel=relation, **names)
    else:
        add("opener", opener, **names)
        prev[0] = 0
    events_templates = {kind: fitting(ts, tags, features) for kind, ts in EVENTS[f["split"]].items()}
    filler_templates = fitting(scenario["fillers"], tags, features)
    listed = [article(containers[c]) for c in rng.sample(range(len(containers)), len(containers))]
    scene = rng.choice(scenario["scenes"])
    add("scene", scene, list=", ".join(listed[:-1]) + " and " + listed[-1], A=a_name)
    if "{A}" in scene:
        prev[0] = 0

    # Fillers and look sentences are not repeated within a story until all have been used.
    fillers, looks = [], []

    def draw(pool, source):
        if not pool:
            pool.extend(source)
        template = rng.choice(pool)
        pool.remove(template)
        return template

    connective, first = None, True
    i = 0
    while i < len(events):
        e = events[i]
        i += 1
        if e["kind"] == "filler":
            add("filler", draw(fillers, filler_templates), e["agent"])
            continue
        kind = e["kind"] + ("_decoy" if "decoy" in e else "")
        words = {"dst": containers[e["dst"]]}
        if "obj" in e:
            words.update(a_obj=article(objects[e["obj"]]), the_obj="the " + objects[e["obj"]])
        if "src" in e:
            words["src"] = containers[e["src"]]
        if "decoy" in e:
            words["decoy"] = containers[e["decoy"]]
        nxt = events[i] if i < len(events) else None
        if (kind == "put" and nxt and nxt["kind"] == "put" and "decoy" not in nxt
                and nxt["agent"] == e["agent"] and rng.random() < 0.35):
            kind = "put2"
            words.update(a_obj2=article(objects[nxt["obj"]]), dst2=containers[nxt["dst"]])
            i += 1
        if kind == "look":
            template = draw(looks, events_templates["look"])
        else:
            template = rng.choice([t for t in events_templates[kind] if not (connective == "Then" and t.startswith("Then "))]
                                  or events_templates[kind])
        if not first and template.startswith("{Ag} ") and rng.random() < 0.3:
            connective = rng.choice([c for c in CONNECTIVES if c != connective])
            template = connective + " {ag} " + template[len("{Ag} "):]
        else:
            connective = "Then" if template.startswith("Then ") else None
        add(kind, template, e["agent"], **words)
        first = False

    # {dst} is left in place; make_items splits the query there.
    add("query", ALL_QUERIES[f["query"]], 0, obj=objects[target], A=a_name, dst="{dst}")
    return sentences


def make_items(index, f, seed, noun_types, all_rotations):
    rng = random.Random(seed)
    f = dict(f)
    events, target, sibling, final = sample_events(f, rng)
    scenario = SCENARIOS[f["split"]][f["scenario"]]
    k, n = f["n_containers"], f["n_objects"]

    a = rng.choice(list(NAMES))
    chars, relation = [(a, NAMES[a])], None
    if f["two_agents"]:
        # Opposite genders keep pronouns unambiguous.
        b = rng.choice([x for x in NAMES if NAMES[x] != NAMES[a]])
        chars.append((b, NAMES[b]))
        relation = rng.choice(RELATIONS[NAMES[b]])
    containers = rng.sample(scenario["containers"], k)
    nouns = {"real": rng.sample(scenario["objects"], n), "pseudo": rng.sample(PSEUDOWORDS, n)}
    adjectives = [rng.choice(ADJECTIVES) if rng.random() < 0.15 else None for _ in range(n)]
    if sibling is not None:
        adjectives[target], adjectives[sibling] = rng.sample(ADJECTIVES, 2)
        for words in nouns.values():
            words[sibling] = words[target]
    render_seed = rng.randrange(2**32)
    rotation_rng = random.Random(render_seed + 1)

    target_events = [e for e in events if e.get("obj") == target]
    others = [o for o in range(n) if o != target]
    other = sibling if sibling is not None else (max(others, key=lambda o: last_update(events, o)) if others else None)

    items = []
    for noun_type in noun_types:
        objects = [f"{adj} {noun}" if adj else noun for adj, noun in zip(adjectives, nouns[noun_type])]
        # Test items use every rotation (counterbalancing); training needs only one.
        rotations = range(k) if all_rotations else [rotation_rng.randrange(k)]
        for rotation in rotations:
            names = [containers[(c + rotation) % k] for c in range(k)]
            sentences = render(events, f, chars, relation, names, objects, target, random.Random(render_seed))
            story = " ".join(text for _, _, text in sentences[:-1])
            query = sentences[-1][2]
            before, after = query.split("{dst}")
            correct = names[final[target]]
            mentions = re.findall(r"\b(" + "|".join(names) + r")\b", story)
            top = Counter(mentions).most_common(2)
            shortcuts = {
                "last_mentioned": mentions[-1],
                "first_location": names[target_events[0]["dst"]],
                "most_mentioned": top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else None,
                "other_object": names[final[other]] if other is not None else None,
                "decoy": names[target_events[-1]["decoy"]] if "decoy" in target_events[-1] else None,
            }
            assert (mentions[-1] == correct) == f["recency_congruent"]
            items.append({
                "item_id": f"g{index:05d}-r{rotation}-{noun_type}",
                "group_id": f"g{index:05d}",
                "rotation": rotation,
                "noun_type": noun_type,
                "factors": f,
                "story": story,
                # The model scores " <candidate>" + suffix after the prefix.
                "query": query,
                "prefix": story + " " + before.rstrip(),
                "suffix": after,
                # Full story with the answer, for mixing into training data.
                "text": story + " " + query.replace("{dst}", correct),
                "candidates": names,
                "correct": correct,
                "shortcuts": shortcuts,
                "target_object": objects[target],
                "locations": {objects[o]: names[final[o]] for o in range(n)},
                "sentences": [{"kind": kind, "template": t, "text": text.replace("{dst}", correct)}
                              for kind, t, text in sentences],
                "events": events,
            })
    return items


def check_templates():
    containers = {c for s in ALL_SCENARIOS.values() for c in s["containers"]}
    objects = {o for s in ALL_SCENARIOS.values() for o in s["objects"]}
    forms = lambda ws: ws | {w + "s" for w in ws} | {w + "es" for w in ws}
    words = lambda t: set(re.findall(r"[a-z]+", re.sub(r"\{\w+\}", " ", parse(t)[1].lower())))
    banned = forms(containers | objects)
    problems = [f"container {c!r} is missing from CONTAINERS" for c in sorted(containers - set(CONTAINERS))]
    features = {x for v in CONTAINERS.values() for x in v.split()}
    scenario_text = [t for s in ALL_SCENARIOS.values() for k in ("openers", "openers_two", "fillers") for t in s[k]]
    for t in [t for ts in ALL_EVENTS.values() for t in ts] + FILLERS + scenario_text:
        for tag in parse(t)[0]:
            if (tag[4:] not in features) if tag.startswith("dst:") else tag not in TAGS:
                problems.append(f"unknown tag {tag!r}: {t}")
    for name, s in ALL_SCENARIOS.items():
        if set(s["tags"].split()) - TAGS:
            problems.append(f"{name}: unknown scenario tags {s['tags']!r}")
    for t in list(ALL_QUERIES.values()) + [t for s in ALL_SCENARIOS.values() for t in s["scenes"]]:
        if parse(t)[0]:
            problems.append(f"queries and scenes cannot have tags: {t}")
    for kind, templates in ALL_EVENTS.items():
        for t in templates:
            places = [f for f in re.findall(r"\{(\w+)\}", parse(t)[1]) if f in ("src", "dst", "dst2", "decoy")]
            if not places or places[-1] != ("dst2" if kind == "put2" else "dst"):
                problems.append(f"{kind} template must end on its destination: {t}")
            if kind.endswith("decoy") and "decoy" not in places:
                problems.append(f"{kind} template has no {{decoy}}: {t}")
            if words(t) & banned:
                problems.append(f"template names a container or object: {t}")
    for t in FILLERS + list(ALL_QUERIES.values()):
        if words(t) & banned:
            problems.append(f"filler or query names a container or object: {t}")
    for t in ALL_QUERIES.values():
        if t.count("{dst}") != 1 or "{obj}" not in t:
            problems.append(f"query needs one {{dst}} and {{obj}}: {t}")
    for name, s in ALL_SCENARIOS.items():
        if len(s["containers"]) < 4 or len(s["objects"]) < 4 or set(s["containers"]) & set(s["objects"]):
            problems.append(f"{name}: needs 4+ containers and 4+ objects, with no overlap")
        own = forms(set(s["containers"]) | set(s["objects"]))
        for t in s["openers"] + s["openers_two"] + s["scenes"] + s["fillers"]:
            if words(t) & own:
                problems.append(f"{name}: text names its own container or object: {t}")
    if problems:
        raise SystemExit("Template problems:\n  " + "\n  ".join(problems))


def audit(data_dir, n_stories=400_000, min_count=100):
    from datasets import load_dataset

    dataset = load_dataset("SimpleStories/SimpleStories", split="train")
    texts = dataset.select(range(min(n_stories, len(dataset))))["story"]
    counts = Counter(w for text in texts for w in re.findall(r"[a-z']+", text.lower()))

    problems = []
    for w in sorted({w for s in ALL_SCENARIOS.values() for w in s["containers"] + s["objects"]} | set(ADJECTIVES)):
        if counts[w] < min_count:
            problems.append(f"{w!r} occurs only {counts[w]} times")
    for w in PSEUDOWORDS:
        if counts[w] > 20:
            problems.append(f"pseudoword {w!r} occurs {counts[w]} times")
    raw = "\n".join(texts)
    for name, gender in NAMES.items():
        girl = len(re.findall(rf"\bgirl named {name}\b", raw))
        boy = len(re.findall(rf"\bboy named {name}\b", raw))
        if (girl > boy) != (gender == "f") or max(girl, boy) < 0.8 * (girl + boy):
            problems.append(f"name {name}: girl named={girl}, boy named={boy}, listed as {gender}")
    print("Audit: " + ("\n  ".join([""] + problems) if problems else "no problems found."))


def naturalness(checkpoint, items, data_dir, reference_stories=2000):
    import statistics
    import torch
    import torch.nn.functional as F
    from datasets import load_from_disk
    from evaluate_entity_tracking import load_model

    model, tokenizer, _ = load_model(checkpoint)
    slot_words = ({w for s in ALL_SCENARIOS.values() for w in s["containers"] + s["objects"]}
                  | {n.lower() for n in NAMES} | set(PSEUDOWORDS) | set(ADJECTIVES))

    @torch.no_grad()
    def token_losses(sequences, batch_size=64):
        out = [None] * len(sequences)
        order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            length = max(len(sequences[i]) for i in batch) - 1
            inputs = torch.full((len(batch), length), tokenizer.pad_token_id)
            targets = torch.full((len(batch), length), -100)
            for row, i in enumerate(batch):
                inputs[row, :len(sequences[i]) - 1] = torch.tensor(sequences[i][:-1])
                targets[row, :len(sequences[i]) - 1] = torch.tensor(sequences[i][1:])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inputs.cuda()).logits.float()
            losses = F.cross_entropy(logits.transpose(1, 2), targets.cuda(), reduction="none")
            for row, i in enumerate(batch):
                out[i] = losses[row, :len(sequences[i]) - 1].tolist()
        return out

    # Tokenize sentence by sentence, marking slot-word tokens.
    sequences, spans = [], []
    for item in items:
        ids, item_spans = [tokenizer.bos_token_id], []
        for n, sentence in enumerate(item["sentences"]):
            text = (" " if n else "") + sentence["text"]
            enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            slots = [m.span() for m in re.finditer(r"[A-Za-z]+", text) if m.group().lower() in slot_words]
            is_slot = [any(a < end and start < b for a, b in slots) for start, end in enc["offset_mapping"]]
            item_spans.append((len(ids) - 1, sentence, is_slot))
            ids += enc["input_ids"]
        sequences.append(ids)
        spans.append(item_spans)
    by_template, frame_tokens = {}, []
    for losses, item_spans in zip(token_losses(sequences), spans):
        for start, sentence, is_slot in item_spans:
            values = [v for v, slot in zip(losses[start:start + len(is_slot)], is_slot) if not slot]
            if values:
                by_template.setdefault((sentence["kind"], sentence["template"]), []).append(statistics.mean(values))
                if sentence["kind"] != "opener":
                    frame_tokens += values

    # Reference: held-out SimpleStories sentences, skipping each story's first sentence.
    validation = load_from_disk(str(data_dir / "stories" / "validation"))
    reference = [row["input_ids"][:256] for row in validation.select(range(reference_stories))]
    enders = {tokenizer.convert_tokens_to_ids(t) for t in (".", "!", "?")}
    sentence_losses, reference_tokens = [], []
    for ids, losses in zip(reference, token_losses(reference)):
        start, first = 0, True
        for pos, token in enumerate(ids[1:]):
            if token in enders:
                if not first:
                    sentence_losses.append(statistics.mean(losses[start:pos + 1]))
                    reference_tokens += losses[start:pos + 1]
                start, first = pos + 1, False
    p90 = sorted(sentence_losses)[int(0.9 * len(sentence_losses))]

    print(f"Naturalness: loss per template word {statistics.mean(frame_tokens):.3f}, "
          f"SimpleStories {statistics.mean(reference_tokens):.3f}. Templates (* = above reference p90 {p90:.2f}):")
    for (kind, template), values in sorted(by_template.items(), key=lambda kv: -statistics.mean(kv[1])):
        mean = statistics.mean(values)
        print(f"  {'*' if mean > p90 else ' '} {mean:.2f}  n={len(values):4d}  {kind:10s} {template}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=1000, help="Stories (each gives k rotations per noun type)")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--split", choices=["train", "test"], default="test",
                        help="Train and test use different scenarios, sentence templates and queries")
    parser.add_argument("--all-rotations", action="store_true",
                        help="Render every container rotation for --split train too (for evaluating on training wording)")
    parser.add_argument("--query", choices=list(ALL_QUERIES), help="Use this query for every story (from either split)")
    parser.add_argument("--noun-types", nargs="+", choices=["real", "pseudo"], default=["real", "pseudo"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--naturalness-checkpoint", type=Path)
    args = parser.parse_args()

    check_templates()
    rng = random.Random(args.seed)
    items = []
    if args.split == "train":
        args.noun_types = ["real"]  # pseudowords are kept for testing generalization to unseen nouns
    for index, f in enumerate(make_design(args.groups, rng, args.split, args.query)):
        items += make_items(index, f, rng.randrange(2**63), args.noun_types, args.split == "test" or args.all_rotations)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "items.jsonl", "w") as file:
        for item in items:
            file.write(json.dumps(item) + "\n")

    real = [item for item in items if item["noun_type"] == args.noun_types[0]]
    chance = sum(1 / len(item["candidates"]) for item in real) / len(real)
    print(f"Wrote {len(items)} items to {args.out_dir}. Chance accuracy {chance:.3f}")
    for name in real[0]["shortcuts"]:
        defined = [item for item in real if item["shortcuts"][name]]
        accuracy = sum(item["shortcuts"][name] == item["correct"] for item in defined) / len(defined)
        print(f"  shortcut {name:15s} accuracy {accuracy:.3f} on {len(defined)} items")

    with open(args.out_dir / "examples.md", "w") as file:
        for item in random.Random(args.seed).sample([i for i in real if i["rotation"] == 0], 20):
            file.write(f"## {item['item_id']}\n\n> {item['prefix']} **{item['correct']}**\n\n"
                       f"shortcuts: {item['shortcuts']}\n\nfactors: {item['factors']}\n\n")

    if args.audit:
        audit(args.data_dir)
    if args.naturalness_checkpoint:
        naturalness(args.naturalness_checkpoint, [i for i in real if i["rotation"] == 0], args.data_dir)


if __name__ == "__main__":
    main()
