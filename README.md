# ACT: Make Room for the Text

Code for **Make Room for the Text: Self-Evolving Agentic Text–Scene Co-Design for Informative Video Generation**.

Zhenbang Du, Yang Jiao, Manan Biyani, Wenke Lee, Yan Gao

[arXiv:2612.36434](https://arxiv.org/abs/2612.36434) · [Paper (PDF)](https://arxiv.org/pdf/2612.36434)

ACT plans on-screen text and scene together but renders them separately: a shared layout contract reserves room for the text before the scene is generated, scene-aware compositing places the exact strings on the generated video, and a verifier drives targeted repair. Verifier-guided dual evolution then uses the same feedback to improve both the planning and rendering harness and the video generator.

- Project page: https://zhenbangdu.github.io/ACT-project-page/
- Benchmark data: https://huggingface.co/datasets/ZhenbangDu/IVBench

## Repository layout

```
ivbench_eval/    IVBench evaluation package, runner and offline tests
```

The ACT method code will be added here.

## Evaluating on IVBench

### Data

Download the benchmark next to this repository, so the runner finds the frozen scene claims at its default path (`../IVBench-500/scene_claims/claims.jsonl`):

```bash
git clone https://github.com/ZhenbangDu/ACT
hf download ZhenbangDu/IVBench --repo-type dataset --local-dir IVBench-500
cd ACT
```

Use `--claims` to point at another location.

### Setup

Install the dependencies in `ivbench_eval/requirements.txt`, then the OCR, subject-detection and scene-judging backends you need. Model identifiers and frame sampling are recorded in `ivbench_eval/models.py`. Scene alignment calls Gemini and reads the key from `GEMINI_API_KEY` (or `GOOGLE_API_KEY`).

### Run

Prepare a JSONL manifest with one IVBench sample per line and a `video` path for its generated video. The expected fields are defined in `ivbench_eval/schema.py`; `ivbench_eval/samples.example.jsonl` gives an example.

```bash
python -m ivbench_eval.runner \
  --manifest /path/to/samples.jsonl \
  --out /path/to/results
```

The runner writes `result.json` for each item and a batch `summary.json`. Summary values are direct means of per-sample scores. The seven per-item scores are `text_acc` (text accuracy), `place` (placement), `timing`, `layout` (subject IoU), `layout_contain` (subject precision), `scene_align` (scene alignment) and `separation`.

By default the runner samples 16 frames per video. Scene alignment uses six of those frames, the frozen visual claims, and pixelation of OCR-detected text. Text display windows use sampled timestamps in `[start, end)`; a window ending at the video duration includes the final sampled frame.

### Offline tests

```bash
PYTHONPATH=. python ivbench_eval/tests/test_ivbench_eval.py
```

## Citation

```bibtex
@misc{du2026makeroomtextselfevolving,
  title         = {Make Room for the Text: Self-Evolving Agentic
                   Text-Scene Co-Design for Informative Video Generation},
  author        = {Zhenbang Du and Yang Jiao and Manan Biyani and
                   Wenke Lee and Yan Gao},
  year          = {2026},
  eprint        = {2612.36434},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.36434}
}
```
