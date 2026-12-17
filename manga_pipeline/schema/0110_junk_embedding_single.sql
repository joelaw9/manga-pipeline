-- Schema step 0110 (SPEC "Junk decisions"): the embedding bank emptied, to be refilled 1 image per run.
-- Its rows were embedded in batches; the int8 CLIP's dynamic quantization spans a run, so each differs from the
-- embedding the scorer makes of the same image alone. scripts/backfill_junk_embeddings.py refills it (deploy/README.md).

DELETE FROM junk_decision_embedding;
