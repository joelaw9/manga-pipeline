-- Schema step 0099 (SPEC "Junk decisions"): embeddings keyed by the CLIP model's file hash, not the bundle id.
-- A head retrain on the same CLIP file keeps the bank. The 1 bundle shipped so far, clip_b32_v1, used this CLIP file.

ALTER TABLE junk_decision_embedding RENAME COLUMN model_id TO clip_sha256;
ALTER INDEX junk_decision_embedding_model RENAME TO junk_decision_embedding_clip;
UPDATE junk_decision_embedding SET clip_sha256 = '583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299'
WHERE clip_sha256 = 'clip_b32_v1';
