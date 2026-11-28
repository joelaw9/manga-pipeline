-- Schema step 0085 (SPEC "State", "Retroactive updates"): missing partial/FK indexes, naming_edit.series_id BIGINT,
-- junk_scan.series_id FK (ON DELETE CASCADE), and tightened published_file_pending_whole CHECK.

-- Open chapters (eliminates seq scans over historical done chapters)
CREATE INDEX chapter_open_status_stage ON chapter (status, stage) WHERE status <> 'done';
CREATE INDEX chapter_open_library_path ON chapter (library_path) WHERE status <> 'done' AND library_path IS NOT NULL;

-- Active rewrites / Kavita progress waits on published_file (polled every export run)
CREATE INDEX published_file_pending ON published_file (id) WHERE pending_path IS NOT NULL;
CREATE INDEX published_file_indexed_since ON published_file (id) WHERE indexed_since IS NOT NULL;

-- Missing FK and recurring lookup indexes
CREATE INDEX junk_act_row_decision ON junk_act_row (decision);
CREATE INDEX junk_scan_series ON junk_scan (series_id);
CREATE INDEX series_rules_key ON series (rules_key) WHERE rules_key IS NOT NULL;
CREATE INDEX junk_candidate_review_open ON junk_candidate (review_id) WHERE review_open = 1;
CREATE INDEX suwayomi_manga_series ON suwayomi_manga (series_id);
CREATE INDEX download_folder_series ON download_folder (series_id);

-- Match series.id (BIGINT)
ALTER TABLE naming_edit ALTER COLUMN series_id TYPE BIGINT;

-- Drop any stale junk_scan rows left by past held-series merges, then enforce FK with ON DELETE CASCADE
DELETE FROM junk_scan s WHERE NOT EXISTS (SELECT 1 FROM series r WHERE r.id = s.series_id);
ALTER TABLE junk_scan ADD CONSTRAINT junk_scan_series_id_fkey
    FOREIGN KEY (series_id) REFERENCES series (id) ON DELETE CASCADE;

-- Every pending_* column (except pending_error / pending_attempts, used during post-rename progress waits) must be
-- NULL whenever pending_path IS NULL. Refuse rather than silently mutating if any existing row violates this.
DO $$
DECLARE
    bad TEXT;
BEGIN
    SELECT string_agg(id::text, ', ' ORDER BY id) INTO bad
    FROM published_file
    WHERE pending_path IS NULL AND (
        pending_size IS NOT NULL OR pending_volume IS NOT NULL OR pending_volume_source IS NOT NULL
        OR pending_cover IS NOT NULL OR pending_copy IS NOT NULL OR pending_title IS NOT NULL
        OR pending_unedited IS NOT NULL OR pending_parts IS NOT NULL OR pending_previous IS NOT NULL
    );
    IF bad IS NOT NULL THEN
        RAISE EXCEPTION 'published_file row(s) % have non-NULL pending_* columns with pending_path IS NULL', bad;
    END IF;
END
$$;

ALTER TABLE published_file DROP CONSTRAINT published_file_pending_whole;
ALTER TABLE published_file ADD CONSTRAINT published_file_pending_whole CHECK (
    (pending_path IS NULL) = (pending_staged IS NULL)
    AND (pending_path IS NULL) = (pending_step IS NULL)
    AND (pending_path IS NOT NULL OR (
        pending_size IS NULL AND pending_volume IS NULL AND pending_volume_source IS NULL
        AND pending_cover IS NULL AND pending_copy IS NULL AND pending_title IS NULL
        AND pending_unedited IS NULL AND pending_parts IS NULL AND pending_previous IS NULL
    ))
);
