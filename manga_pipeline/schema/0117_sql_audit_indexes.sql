-- Schema step 0117 (SPEC "State", "Retroactive updates", "Junk decisions"): partial indexes for
-- published_file.junk_dossier (dossier/reach/infill_audit joins) and published_file.carry_cover (refresh_covers).
CREATE INDEX published_file_junk_dossier ON published_file (junk_dossier) WHERE junk_dossier IS NOT NULL;
CREATE INDEX published_file_carry_cover ON published_file (series_id) WHERE carry_cover;
