-- Schema step 0118 (SPEC "State", "Junk decisions"): drop unused dossier.published_file_id (always NULL;
-- published_file.junk_dossier is authoritative), dead chapter_edit table, and the 10 pre-0113 legacy junk_* tables.
ALTER TABLE dossier DROP COLUMN published_file_id;
DROP TABLE chapter_edit;
DROP TABLE junk_act_row;
DROP TABLE junk_decision;
DROP TABLE junk_act;
DROP TABLE junk_candidate;
DROP TABLE junk_decision_embedding;
DROP TABLE junk_ml_prediction;
DROP TABLE junk_offer;
DROP TABLE junk_scan;
DROP TABLE junk_seen;
DROP TABLE junk_watermark;
