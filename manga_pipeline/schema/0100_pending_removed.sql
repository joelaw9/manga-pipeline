-- Schema step 0100 (SPEC "Retroactive updates", page removal): the pages a queued removal takes out of its file.
-- published_file.pending_removed: the removed pages (from 0, the library file's archive order), queued with the rest
-- of the row's pending_* columns by `rewrite remove-pages`; _settle records the removal as a replace. Like every
-- pending_* column it is NULL while nothing is queued (published_file_pending_whole), and never an empty list.

ALTER TABLE published_file ADD COLUMN pending_removed INTEGER[]
    CHECK (pending_removed IS NULL OR cardinality(pending_removed) > 0);

ALTER TABLE published_file DROP CONSTRAINT published_file_pending_whole;
ALTER TABLE published_file ADD CONSTRAINT published_file_pending_whole CHECK (
    (pending_path IS NULL) = (pending_staged IS NULL)
    AND (pending_path IS NULL) = (pending_step IS NULL)
    AND (pending_path IS NOT NULL OR (
        pending_size IS NULL AND pending_volume IS NULL AND pending_volume_source IS NULL
        AND pending_cover IS NULL AND pending_copy IS NULL AND pending_title IS NULL
        AND pending_unedited IS NULL AND pending_parts IS NULL AND pending_previous IS NULL
        AND pending_removed IS NULL
    ))
);
