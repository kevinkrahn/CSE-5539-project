# Recall and Entity Tracking in Tiny Transformers and State-Space Models

## Training Dataset

https://huggingface.co/datasets/SimpleStories/SimpleStories

## Setup

pyproject.toml pins PyTorch 2.9.1 with CUDA 12.8 and a community-built
FlashAttention 2.8.3.post1 wheel from
[fogandfrog/flash-attn-wheels](https://github.com/fogandfrog/flash-attn-wheels) so we don't need to compile flash-attn from source.

```bash
uv sync
```
