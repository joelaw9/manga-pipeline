-- Schema step 0104 (SPEC "Junk decisions", Decisions): the no-train mark. An image an active decision with the mark
-- names is left out of ML training and of the ML embedding bank; the decision still decides units. Set by an act
-- (junk no-train), which writes an exact copy with the mark and retires the old row.

ALTER TABLE junk_decision ADD COLUMN no_train BOOLEAN NOT NULL DEFAULT FALSE;
