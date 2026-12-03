# Report figures

This folder contains the figures used in the CardioAgent-Ops report and demo.
Every figure is generated from project artifacts, not hand-drawn.

## Figure list

| File | What it shows |
|---|---|
| `01_architecture.png` | Six Docker microservices, request flow, data flow, and telemetry |
| `02_data_training_pipeline.png` | PASCAL/PhysioNet fusion -> manifest -> features -> 5-model benchmark -> ONNX |
| `03_rag_pipeline.png` | ESC PDFs -> chunks -> FastEmbed -> Qdrant -> parent retrieval -> reranker -> top-3 |
| `04_data_quality.png` | Class balance, grouped splits, duration distribution, skipped/conflict counts |
| `05_benchmark_metrics.png` | Five-model subset benchmark (recall, precision, F1, AUC) |
| `06_best_model_confusion_roc.png` | Committed ONNX model on a reconstructed training-validation subset |
| `06b_manifest_validation.png` | Same model on the independent manifest validation split |
| `07_finetuning_loss.png` | QLoRA training loss and token accuracy from MLflow |
| `08_rag_evaluation.png` | Hash baseline vs FastEmbed + reranker retrieval quality |
| `09_multi_agent_flow.png` | AudioAgent -> KnowledgeRAG-Agent -> ReasoningLLM-Agent with guardrails |
| `10_ci_cd_pipeline.png` | Lint/tests/coverage -> fine-tuning/data tests -> Docker build -> e2e smoke |

PNG and PDF versions are generated.

## Regenerate

Run from the repository root with the `audio_engine` environment:

```bash
# 1. Build the manifest once (or use the existing data/processed/manifest.json)
python -m scripts.data.build_dataset \
  --source ourdataset:data/ourdataset/ourdataset/train \
  --output data/processed/manifest.json

# 2. Optional: refresh the subset benchmark metrics
python docs/figures/run_benchmark_subset.py --max-files 40 --epochs 1

# 3. Generate every figure
python docs/figures/generate_figures.py
```

The generator skips inputs that are not available and prints a warning.

## Important caveats

- **Benchmark chart is a subset run.** `05_benchmark_metrics.png` uses
  `benchmark_results.json`, which was produced with **40 files/class, 1 epoch,
  no pretrained weights**. It is useful for showing the comparison workflow and
  relative behavior, not as the final full-dataset benchmark. The committed
  `svm_rbf` full-run metrics are quoted in the figure: recall 0.904,
  F1 0.882, AUC 0.913.
- **Confusion/ROC figures are subset evaluations.** `06_*` uses 160
  recordings from the reconstructed training-validation split; `06b_*` uses
  160 recordings from the independent manifest validation split. The text box
  in each figure compares the subset metrics with the committed meta metrics.
  Use `--max-recordings 0` to evaluate all validation recordings (slower).
- **The committed ONNX model is an SVM.** The audio engine now selects the
  `probabilities` (float) output from the sklearn ONNX model instead of the
  `label` (int64) output, so the figures use calibrated probabilities.
- **QLoRA loss uses local MLflow data.** The loss figure reads
  `llm_finetuning/mlruns`, which is gitignored. If the folder is absent, the
  figure is skipped. The run used here has 324 steps and loss 2.7854 -> 0.0422.
- **RAG numbers come from the evaluator.** `rag_eval_results.json` records the
  output of `python eval_rag.py` (hash: mean top-1 0.428) and
  `python eval_rag.py --backend fastembed --include-pdfs --rerank`
  (mean top-1 0.897).
- **No raw patient data.** The figures contain aggregate metrics, splits, and
  model outputs only.
