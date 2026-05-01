.PHONY: install data sasrec rqvae train eval analysis clean smoke-test \
	grace-sync grace-run grace-status grace-resume grace-pull

# ── Setup ─────────────────────────────────────────────
install:
	pip install -r requirements.txt

# ── Phase 1: Data pipeline ────────────────────────────
data:
	python scripts/01_prepare_data.py data=beauty
	python scripts/01_prepare_data.py data=sports

sasrec:
	python scripts/02_train_sasrec.py data=beauty
	python scripts/02_train_sasrec.py data=sports

rqvae:
	python scripts/03_train_rqvae.py data=beauty
	python scripts/03_train_rqvae.py data=sports

# ── Phase 6: Run experiments ──────────────────────────
# Example: make train STRATEGY=lora_t5 DATA=beauty EXTRA="strategy.lora.rank=64"
STRATEGY ?= lora_t5
DATA ?= beauty
EXTRA ?=
GRACE_USER ?= davrandamkhan

train:
	python scripts/04_run_strategy.py strategy=$(STRATEGY) data=$(DATA) $(EXTRA)

# ── Phase 5: Evaluation ──────────────────────────────
eval-lang:
	python scripts/05_eval_language.py

eval-weights:
	python scripts/05_eval_language.py

results:
	python scripts/07_aggregate_results.py

grace-sync:
	powershell -ExecutionPolicy Bypass -File scripts/sync_to_grace.ps1 -UserName $(GRACE_USER)

grace-run:
	powershell -ExecutionPolicy Bypass -File scripts/run_grace_pipeline.ps1 -UserName $(GRACE_USER) -Mode full

grace-status:
	powershell -ExecutionPolicy Bypass -File scripts/run_grace_pipeline.ps1 -UserName $(GRACE_USER) -Mode status

grace-resume:
	powershell -ExecutionPolicy Bypass -File scripts/run_grace_pipeline.ps1 -UserName $(GRACE_USER) -Mode resume

grace-pull:
	powershell -ExecutionPolicy Bypass -File scripts/pull_from_grace.ps1 -UserName $(GRACE_USER)

# ── Smoke test (1 epoch, batch_size=2) ───────────────
smoke-test:
	python scripts/04_run_strategy.py strategy=lora_t5 data=beauty \
		training.epochs=1 training.batch_size=2 training.grad_accum=1 \
		wandb.enabled=false

# ── Cleanup ──────────────────────────────────────────
clean:
	rm -rf outputs/ wandb/ __pycache__
	find . -type d -name __pycache__ -exec rm -rf {} +
