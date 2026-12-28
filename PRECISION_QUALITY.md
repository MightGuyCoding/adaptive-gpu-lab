# Can we measure answer quality on a CPU?

Yes. This experiment runs [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) locally. The [speed simulation](PRECISION.md) targets a different, 32B model. No speed or accuracy score from one model transfers directly to the other.

## What we measured

* A fixed sample from [OpenAI simple-evals' MMLU data](https://github.com/openai/simple-evals/blob/main/mmlu_eval.py) has 16 questions in each of ten subjects. The script shuffles with seed 41207 before filtering to prompts of at most 128 tokens. Each setting faces the same 160 prompts in the same order. This is a short-question subset, not a full MMLU score.
* The CPU computes the model's scores for A, B, C and D immediately after the chat prompt. Highest score wins. This measures forced-choice accuracy. It leaves writing, coding, long conversations and self-correction untested.
* Every run starts from the same BF16 checkpoint. Transformer projection weights use symmetric rounding in groups of 64 with a separate maximum absolute value per group. The CPU converts them back to float32 for arithmetic. Embeddings, output head, biases, normalization and activations retain their original precision or higher. This approximates quantization error and does not implement GGUF kernels.
* A 24-layer model samples the center of each corresponding depth interval in the simulator's 64-layer configuration. These are fixed snapshots. They cannot reveal the effects of changing weights while reusing cached keys and values.
* Lost and recovered answers are relative to Q8. Changed answers also include wrong-to-wrong changes. Intervals use 10,000 paired bootstrap resamples of the 160 question outcomes. These are descriptive intervals for this sample, without correction for comparing several configurations. A narrow point difference alone cannot establish equivalent quality.

The [raw results](precision_quality.json) contain question IDs, gold and predicted letters, bits by layer and mean cross-entropy over the four choices. Each block of 16 follows the listed subject order. The simulator never trains on these answers.

## Reproduce

Use Python 3.12 with CPU PyTorch and tokenizers (tested with 2.15.0+cpu and 0.23.3 respectively). From this project directory in PowerShell, download the data once if it is missing. No remote model code is loaded.

```powershell
New-Item -ItemType Directory -Force .quality_model
$base = 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/7ae557604adf67be50417f59c2c2f167def9a775'
foreach ($f in 'tokenizer.json','model.safetensors') {
  curl.exe -fSL --retry 3 "$base/$f" -o ".quality_model/$f"
}
curl.exe -fSL https://openaipublic.blob.core.windows.net/simple-evals/mmlu.csv -o .quality_model/mmlu.csv
python precision_quality.py
python -m unittest test_precision_quality
```

The script verifies file hashes. Use `--resume` only to continue an interrupted run with the same code and data. To validate a deployment, repeat on the actual model with the exact weight formats, representative prompts, and both fresh and reused caches. GPU measurements are needed for actual GPU throughput.
