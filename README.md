# Miras-AI

Automated Legacy Land Record Recovery & Verification System for Pakistan's revenue offices.
Restores damaged Urdu Nastaʿlīq Patwari register pages, extracts structured Jamabandi records,
audits land-share arithmetic, and flags every AI-reconstructed field for clerk sign-off.

- Project description: [`Project Desc.txt`](./Project%20Desc.txt)
- Master engineering context: [`CLAUDE.md`](./CLAUDE.md)
- Agent roster & live status: [`AGENTS.md`](./AGENTS.md)
- Agent work history: [`AGENT_WORKLOG.md`](./AGENT_WORKLOG.md)

## Quick Start (ML pipeline)

```bash
pip install -r ml_pipeline/requirements.txt
python -m pytest

# Synthetic (degraded, mask, clean) training triplets
python -m ml_pipeline.dataset_gen.synthesize_degradation --num-samples 15000 --out-dir data/processed

# Visual QA contact sheet + detected-mask IoU
python -m ml_pipeline.dataset_gen.preview_samples --data-dir data/processed --out data/preview.png

# Clean a real page photo + damage mask + contact sheet
python -m ml_pipeline.vision_cleanup.validate_page page.jpg --out-dir data/validation

# Backend API (port 8000) + clerk audit UI (port 3000)
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload --port 8000
cd frontend && npm install && npm run dev
```
