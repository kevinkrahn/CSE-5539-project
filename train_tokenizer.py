import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "8")

from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

BOS_TOKEN = "<|begin_of_text|>"
PAD_TOKEN = "<|pad|>"
EOS_TOKEN = "<|end_of_text|>"
SPECIAL_TOKENS = [BOS_TOKEN, PAD_TOKEN, EOS_TOKEN]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("tokenizer"))
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--max-stories", type=int, default=500_000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists; choose a new output directory")

    stories = load_dataset("SimpleStories/SimpleStories", split="train", streaming=False)
    stories = stories.select_columns(["story"]).select(range(min(args.max_stories, len(stories))))
    story_count = len(stories)

    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    story_texts = (
        story
        for batch in stories.iter(batch_size=1_000)
        for story in batch["story"]
    )
    backend.train_from_iterator(
        story_texts,
        trainer=trainers.BpeTrainer(
            vocab_size=args.vocab_size,
            min_frequency=2,
            show_progress=True,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=SPECIAL_TOKENS,
        ),
        length=story_count,
    )
    eos_id = backend.token_to_id(EOS_TOKEN)
    bos_id = backend.token_to_id(BOS_TOKEN)
    backend.post_processor = processors.TemplateProcessing(
        single=f"{BOS_TOKEN} $A {EOS_TOKEN}",
        special_tokens=[(BOS_TOKEN, bos_id), (EOS_TOKEN, eos_id)],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token=BOS_TOKEN,
        pad_token=PAD_TOKEN,
        eos_token=EOS_TOKEN,
        clean_up_tokenization_spaces=False,
    )
    tokenizer.save_pretrained(args.output)
    print(f"Saved {len(tokenizer):,} tokens to {args.output} from {story_count:,} stories")


if __name__ == "__main__":
    main()
