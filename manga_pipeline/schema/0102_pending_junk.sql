-- Schema step 0102 (SPEC "Retroactive updates", page removal): the junk a queued removal's --decide decisions add.
-- published_file.pending_junk: decided junk to add to published_file.junk when _settle records the removal as a
-- replace (count of decided pages for page removal; NULL when nothing was decided). Like every pending_* column it is
-- NULL while nothing is queued (published_file_pending_whole), and never negative.

ALTER TABLE published_file ADD COLUMN pending_junk DOUBLE PRECISION
    CHECK (pending_junk IS NULL OR pending_junk >= 0);

ALTER TABLE published_file DROP CONSTRAINT published_file_pending_whole;
ALTER TABLE published_file ADD CONSTRAINT published_file_pending_whole CHECK (
    (pending_path IS NULL) = (pending_staged IS NULL)
    AND (pending_path IS NULL) = (pending_step IS NULL)
    AND (pending_path IS NOT NULL OR (
        pending_size IS NULL AND pending_volume IS NULL AND pending_volume_source IS NULL
        AND pending_cover IS NULL AND pending_copy IS NULL AND pending_title IS NULL
        AND pending_unedited IS NULL AND pending_parts IS NULL AND pending_previous IS NULL
        AND pending_removed IS NULL AND pending_junk IS NULL
    ))
);
