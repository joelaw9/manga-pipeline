-- Schema step 0088: drop unused write-only columns published_file.parse_fields and chapter.drop_cover.
-- Strip parse_fields from queued pending_copy JSONB so rewrite._settle() never emits parse_fields = %s,
-- and from previous_values["before"] to keep stored version snapshots uniform.
UPDATE published_file
SET pending_copy = pending_copy #- '{values,parse_fields}'
WHERE pending_copy -> 'values' ? 'parse_fields';

UPDATE published_file
SET previous_values = previous_values #- '{before,parse_fields}'
WHERE previous_values -> 'before' ? 'parse_fields';

ALTER TABLE published_file DROP COLUMN parse_fields;
ALTER TABLE chapter DROP COLUMN drop_cover;
