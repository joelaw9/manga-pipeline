-- Schema step 0097 (SPEC "Junk decisions"): local ML decider ('ml') and vision embedding cache.
-- Embeddings are keyed by (images, model_id) so redecide/undo need no sync and multiple backbones can coexist.

ALTER TABLE junk_decision DROP CONSTRAINT junk_decision_decider_check;
ALTER TABLE junk_decision ADD CONSTRAINT junk_decision_decider_check
    CHECK (decider IN ('import', 'claude', 'human', 'ml'));

CREATE TABLE junk_decision_embedding (
    images TEXT NOT NULL,
    model_id TEXT NOT NULL,
    embedding BYTEA NOT NULL,
    PRIMARY KEY (images, model_id)
);

CREATE INDEX junk_decision_embedding_model ON junk_decision_embedding (model_id);
