-- Schema step 0114: allow rule-based infill_audit rows (decision_id IS NULL, linked to judged_unit.rule).
ALTER TABLE infill_audit ALTER COLUMN decision_id DROP NOT NULL;
