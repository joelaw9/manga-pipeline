-- Schema step 0201 (junk redesign Phase 5, Decision D5.1; collapsed into 0200 at Phase 8a):
-- Stores a question's non-primary lookup keys (`unit_kind`, `found_by`, Option A `extra_keys`, `spot_reps`) on the
-- `question` row so `junk decide` stays DB-only and atomic without reading the share.
ALTER TABLE question
    ADD COLUMN meta TEXT NOT NULL DEFAULT '{}' CHECK (meta IS JSON OBJECT);
