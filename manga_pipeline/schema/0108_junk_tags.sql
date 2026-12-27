-- Schema step 0108 (SPEC "Junk decisions", Decisions): a decision's tags (junk.decision_store.TAGS). The no-train mark
-- of step 0104 becomes the tag no-train; the column goes.

ALTER TABLE junk_decision ADD COLUMN tags TEXT[] NOT NULL DEFAULT '{}';
UPDATE junk_decision SET tags = ARRAY['no-train'] WHERE no_train;
ALTER TABLE junk_decision DROP COLUMN no_train;
