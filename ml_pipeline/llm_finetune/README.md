# Fine-tuned LLM — Jamabandi row parser (Qwen2.5-3B, QLoRA on Kaggle)

The model turns one row of raw OCR text into typed fields, e.g. `"دو کنال سات مرلے"` → `{kanal: 2, marla: 7}`.
The backend calls it **only** for cells that plain code cannot parse. Its answers are always shown to the clerk as
low-confidence, it may not add numbers that are not on the page, and it never fills an illegible cell. The revenue
math (shares, Kanal/Marla/Sarsahi) is plain code and never uses the model.

## 1. Collect rows → `data/llm/jamabandi_rows.jsonl`

One JSON object per line. `data/` is in `.gitignore`. These are real land records: keep them private.

```json
{"page": "fard_014.jpg",
 "raw": {"khewat_no": "۷", "khatooni_no": "۱۲", "owner_details": "احمد ولد علی قوم جٹ سکنہ دیہہ",
         "share_fraction": "۱/۲", "land_area": "۲ کنال ۵ مرلہ"},
 "correct": {"khewat_no": "7", "khatooni_no": "12",
             "owner": {"name": "احمد", "relation": "ولد", "parent": "علی", "qaum": "جٹ", "sakin": "دیہہ"},
             "share_fraction": "1/2", "land_area": {"kanal": 2, "marla": 5, "sarsahi": 0}}}
```

* `page`: the photo the row came from. Rows are split into train/test **by page**, so use the real file name.
* `raw`: the text exactly as written, or as the OCR read it, mistakes included. That is what the model learns from.
  An empty or unreadable cell is `""`.
* `correct`: the checked answer. Use `null` for anything that cannot be read. **Never fill in a guess**: the model
  learns to guess from guessed labels. `relation` is one of `ولد`, `بنت`, `زوجہ`, `بیوہ`.
  Marla must be under 20 and Sarsahi under 9.
* How many: ~500 rows is a start, 1,000–2,000 from many pages and different Patwaris is better.

`examples/sample_rows.jsonl` has 12 **made-up** rows (two of them deliberately invalid) for testing the pipeline.

Check your file locally:

```bash
python -m ml_pipeline.llm_finetune.prepare_dataset --input data/llm/jamabandi_rows.jsonl --out-dir data/llm/prepared
```

It prints the train/val/test counts and every rejected line with the reason. Fix those lines before uploading.

## 2. Train on Kaggle

1. Kaggle → *Datasets → New* → upload `jamabandi_rows.jsonl`, visibility **Private**.
2. Open `kaggle_finetune.ipynb` on Kaggle (GPU T4 x2 / P100, Internet on) and attach the dataset with *Add Input*.
   For a private GitHub repo, add a `GITHUB_TOKEN` secret.
3. Run everything with `SMOKE = True` (cell 4) first. Then set `SMOKE = False` → **Save Version → Save & Run All**.
4. From *Output*, download `miras-qwen2.5-3b-q4_k_m.gguf` into `checkpoints/` and keep `eval_report.json`.

Read `eval_report.json`: `field_accuracy` per field, and `invented_rate` (values the model made up where the right
answer is null). `invented_rate` should be 0. If it is not, add more rows with `null` labels and retrain.

## 3. Use it in the backend

```bash
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

`.env`: `LLM_PROVIDER=gguf` and `LLM_GGUF_PATH=checkpoints/miras-qwen2.5-3b-q4_k_m.gguf` (the defaults). Start the
API: `/health` shows `"llm_enabled": true`. Re-check on your own machine:

```bash
python -m ml_pipeline.llm_finetune.evaluate --test data/llm/prepared/test.jsonl \
    --gguf checkpoints/miras-qwen2.5-3b-q4_k_m.gguf --out data/llm/eval_local.json
```

`prompts.py` is shared by training and the backend. If you change it, retrain.
