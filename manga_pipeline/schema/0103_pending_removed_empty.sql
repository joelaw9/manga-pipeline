-- Schema step 0103 (SPEC "Retroactive updates"): allow an empty pending_removed array ('{}').
-- A strip cut that rebuilds boundary slices without omitting any archive member queues pending_removed = '{}'
-- (NULL still means no removal is queued, published_file_pending_whole).

ALTER TABLE published_file DROP CONSTRAINT published_file_pending_removed_check;
ALTER TABLE published_file ADD CONSTRAINT published_file_pending_removed_check
    CHECK (pending_removed IS NULL OR cardinality(pending_removed) >= 0);
