import argparse
import hashlib
import json
import os
import random
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "8")

from datasets import DatasetDict, concatenate_datasets, load_dataset, load_from_disk
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast


COMMON_PREFIXES = ["un", "re"]
COMMON_SUFFIXES = ["ed", "ing", "ly", "er", "ness"]


# NOTE: this tokenizer is based on the tokenization setup described in the SimpleStories paper 
def train_tokenizer(stories, vocab_size):
    bos, pad, eos = "<|begin_of_text|>", "<|pad|>", "<|end_of_text|>"
    unk = "[UNK]"
    backend = Tokenizer(models.WordPiece(unk_token=unk))
    backend.normalizer = normalizers.Sequence([
        normalizers.Replace("“", '"'),
        normalizers.Replace("”", '"'),
        normalizers.Replace("‘", "'"),
        normalizers.Replace("’", "'"),
        normalizers.Replace("—", "-"),
        normalizers.Replace("…", "..."),
        normalizers.Replace(Regex(r"[^\x00-\x7F]"), ""),
        normalizers.Lowercase(),
    ])

    affix_pieces = COMMON_PREFIXES + [f"##{suffix}" for suffix in COMMON_SUFFIXES]
    alphabet = [chr(code) for code in range(32, 127)]
    backend.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Whitespace(),
        pre_tokenizers.Punctuation(),
        pre_tokenizers.Digits(individual_digits=True),
    ])
    backend.decoder = decoders.WordPiece(prefix="##")
    texts = (story for batch in stories.iter(batch_size=1000) for story in batch["story"])
    backend.train_from_iterator(texts, length=len(stories), trainer=trainers.WordPieceTrainer(
        vocab_size=vocab_size - len(affix_pieces),
        min_frequency=2,
        initial_alphabet=alphabet,
        special_tokens=[bos, pad, eos, unk],
        continuing_subword_prefix="##",
        show_progress=True,
    ))
    vocab = backend.get_vocab()
    for piece in affix_pieces:
        if piece not in vocab:
            vocab[piece] = len(vocab)
    backend.model = models.WordPiece(vocab=vocab, unk_token=unk, continuing_subword_prefix="##")
    backend.post_processor = processors.TemplateProcessing(
        single=f"{bos} $A {eos}",
        special_tokens=[
            (bos, backend.token_to_id(bos)),
            (eos, backend.token_to_id(eos)),
        ],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token=bos,
        pad_token=pad,
        eos_token=eos,
        unk_token=unk,
        clean_up_tokenization_spaces=False,
    )


def tokenize_stories(stories, tokenizer):
    def encode(batch):
        ids = tokenizer(batch["story"], return_attention_mask=False)["input_ids"]
        return {"input_ids": ids, "length": [len(x) for x in ids]}

    return stories.map(encode, batched=True, remove_columns=["story"])


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_data(args, include_test=True):
    path = Path(args.data_dir)
    data_path, tokenizer_path = path / "stories", path / "tokenizer"
    dataset_name = "SimpleStories/SimpleStories"
    dataset_path = getattr(args, "dataset_path", None)
    if dataset_path:
        dataset_path = Path(dataset_path).resolve()
        source = {"path": str(dataset_path), "sha256": file_sha256(dataset_path)}
    else:
        source = {"huggingface_dataset": dataset_name}
    # Extra stories (e.g. entity-tracking stories) go into the training split only, so
    # validation stays comparable with runs trained without them.
    extra_path = getattr(args, "extra_stories", None)
    if extra_path:
        extra_path = Path(extra_path).resolve()
        source["extra_stories"] = {"path": str(extra_path), "sha256": file_sha256(extra_path)}
    # Reusing a tokenizer keeps the vocabulary identical to other runs.
    tokenizer_dir = getattr(args, "tokenizer_dir", None)
    if tokenizer_dir:
        tokenizer_dir = Path(tokenizer_dir).resolve()
        source["tokenizer"] = {"path": str(tokenizer_dir), "sha256": file_sha256(tokenizer_dir / "tokenizer.json")}
    source_path = path / "source.json"
    if (data_path / "dataset_dict.json").exists() and (tokenizer_path / "tokenizer.json").exists():
        if source_path.exists():
            cached_source = json.loads(source_path.read_text(encoding="utf-8"))
            if cached_source != source:
                raise ValueError(
                    f"Cached data in {path} was prepared from a different source; use a new --data-dir"
                )
        elif dataset_path:
            raise ValueError(
                f"Cached data in {path} has no source metadata; use a new --data-dir for --dataset-path"
            )
        print(f"Using cached tokenizer and stories: {path}")
        dataset = load_from_disk(str(data_path))
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    else:
        if dataset_path:
            raw = load_dataset("json", data_files=str(dataset_path), split="train").select_columns(["story"])
        else:
            raw = load_dataset(dataset_name, split="train").select_columns(["story"])
        if len(raw) <= args.validation_stories:
            raise ValueError(
                f"Dataset has {len(raw)} stories but --validation-stories is {args.validation_stories}; "
                "at least one training story is required"
            )
        validation = sorted(random.Random(args.data_seed).sample(range(len(raw)), args.validation_stories))
        excluded = set(validation)
        train = [index for index in range(len(raw)) if index not in excluded][:args.max_train_stories]
        training = raw.select(train).add_column("source_row", train)
        held_out = raw.select(validation).add_column("source_row", validation)
        if tokenizer_dir:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
        else:
            tokenizer = train_tokenizer(training, args.vocab_size)
        dataset = DatasetDict({split: tokenize_stories(stories, tokenizer)
                               for split, stories in {"train": training, "validation": held_out}.items()})
        if extra_path:
            extra = load_dataset("json", data_files=str(extra_path), split="train").select_columns(["text"])
            extra = extra.rename_column("text", "story").add_column("source_row", [-1] * len(extra))
            dataset["train"] = concatenate_datasets([dataset["train"], tokenize_stories(extra, tokenizer)])
            print(f"Added {len(extra)} extra training stories from {extra_path}")
        dataset.save_to_disk(str(data_path))
        tokenizer.save_pretrained(tokenizer_path)
        path.mkdir(parents=True, exist_ok=True)
        source_path.write_text(json.dumps(source, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if include_test and not dataset_path and "test" not in dataset:
        test_path = data_path / "test"
        if test_path.exists():
            dataset["test"] = load_from_disk(str(test_path))
        else:
            stories = load_dataset(dataset_name, split="test").select_columns(["story"])
            dataset["test"] = tokenize_stories(stories, tokenizer)
            dataset["test"].save_to_disk(str(test_path))
    return dataset, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path, help="Directory to store the dataset and tokenizer")
    parser.add_argument(
        "--dataset-path", type=Path,
        help="Local JSON or JSONL file containing a 'story' field (for generated data)",
    )
    parser.add_argument("--extra-stories", type=Path,
                        help="JSONL with a 'text' field added to the training split only")
    parser.add_argument("--tokenizer-dir", type=Path, help="Reuse this tokenizer instead of training one")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--max-train-stories", type=int, help="Default: all data (minus validation)")
    parser.add_argument("--validation-stories", type=int, default=2000)
    parser.add_argument("--data-seed", type=int, default=123)
    prepare_data(parser.parse_args())


if __name__ == "__main__":
    main()
