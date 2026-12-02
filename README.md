# Fine-tune Llama with LoRA

A LoRA config for a Llama fine-tune. Rank, alpha, and a dataset path are required before training starts.

People look this up as `fine tune llama lora github` when they want source code they can run, read, and change.

## Features

- Rank is 4, 8, or 16.
- Alpha must be at least the rank.
- The dataset path is relative.
- Learning rate must be positive and small.

## Quick start

```bash
python finetune_llama_lora.py
python test_finetune_llama_lora.py
```

## Example

```python
from finetune_llama_lora import config
print(config(8, 16, "data/train.jsonl", 0.0002)["rank"])
```

## How it fits together

config() returns the dict a training script reads. Start the run only after it succeeds.

## Limits

This does not download Llama or run a GPU. It locks the hyperparameters people usually get wrong.

Python 3.11 or newer. The standard library is the only dependency. This repo does not contain API keys.

## License

MIT
