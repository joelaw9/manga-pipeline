-- Schema step 0119 (SPEC "Junk decisions", Decisions: learned on): the copy a search template was made on, and the
-- published files that hold a replacement copy. A copy is the JSON text [source, scanlator group key], as
-- library_copy.copy_of writes it; a library file's source is null.
-- decision.learned_on is filled from the target its images folder names: d-<kind>-f<file>-... or d-<kind>-c<chapter>-...,
-- else <hash>-c<chapter>-... or <hash>-<chapter>-.... A file's is its present copy, unless a download took the file over
-- after the mark was made (the first decision with that folder): then the replaced version's, null where no stored
-- version tells it (a mark made before an earlier takeover too). NULL for any other name and for a target that is gone.
-- published_file.replaced is filled for the files a replacing download still fills, and for those whose stored
-- previous version is another copy; on a queued copy it is set for a replacing download's, for the settle to write.
-- A stored previous version that a takeover brought holds it too, and so does a queued restore of one.
ALTER TABLE decision ADD COLUMN learned_on TEXT;
ALTER TABLE published_file ADD COLUMN replaced BOOLEAN NOT NULL DEFAULT false;

CREATE FUNCTION pg_temp.copy_of(source TEXT, identity TEXT) RETURNS TEXT LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE WHEN identity IS NOT NULL THEN jsonb_build_array(source, identity::jsonb -> 0)::text END
$$;
CREATE FUNCTION pg_temp.row_id(t TEXT) RETURNS BIGINT LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE WHEN t <> '' AND length(t) <= 18 AND translate(t, '0123456789', '') = '' THEN t::bigint END
$$;

-- The chapters done for a published file, not dropped. rebuilds: one that replaced it with its pages made again (a
-- rework that had nothing to change ends at junk).
CREATE TEMP TABLE done_for ON COMMIT DROP AS
SELECT c.id, c.published_file_id AS file_id, c.kind, c.source, c.identity, c.download_path, c.updated_at AS at,
    c.content_digest IS NOT NULL AND c.stage IN ('publish', 'confirm') AS rebuilds
FROM chapter c
WHERE c.status = 'done' AND c.published_file_id IS NOT NULL
    AND c.last_error IS DISTINCT FROM 'dropped by a person'
    AND NOT starts_with(coalesce(c.last_error, ''), 'dropped: ');

-- The downloads that replaced a library file: not a conversion or rebuild of it.
CREATE TEMP TABLE takeover ON COMMIT DROP AS
SELECT w.id, w.file_id, pg_temp.copy_of(w.source, w.identity) AS copy, w.at
FROM done_for w
WHERE w.kind = 'download' AND NOT starts_with(coalesce(w.download_path, ''), 'staging/adopted/');

CREATE TEMP TABLE held ON COMMIT DROP AS
SELECT f.id, f.origin, f.junk_dossier, pg_temp.copy_of(f.source, f.identity) AS copy,
    pg_temp.copy_of(f.previous_values #>> '{before,source}', f.previous_values #>> '{before,identity}') AS before
FROM published_file f;
ANALYZE done_for, takeover, held;

UPDATE published_file f SET replaced = true
FROM held h
WHERE h.id = f.id AND h.origin = 'pipeline'
    AND (EXISTS (SELECT 1 FROM takeover t WHERE t.file_id = h.id AND t.copy = h.copy)
        -- a takeover by the previous version's copy is one a restore undid
        OR (h.before <> h.copy AND NOT EXISTS (SELECT 1 FROM takeover t WHERE t.file_id = h.id AND t.copy = h.before)));

UPDATE published_file f SET pending_copy = jsonb_set(f.pending_copy, '{values,replaced}', 'true'::jsonb)
WHERE f.pending_copy -> 'values' ? 'identity' AND NOT coalesce((f.pending_copy ->> 'restore')::boolean, false)
    AND EXISTS (SELECT 1 FROM takeover t WHERE t.file_id = f.id
        AND t.copy = pg_temp.copy_of(f.pending_copy #>> '{values,source}', f.pending_copy #>> '{values,identity}'));

-- The previous version of an unchanged copy is a takeover's only when another takeover, a rebuild or a rework replaced
-- it since; one still queued has replaced nothing.
UPDATE published_file f SET previous_values = jsonb_set(f.previous_values, '{before,replaced}', 'true'::jsonb)
FROM held h
WHERE h.id = f.id AND EXISTS (
    SELECT 1 FROM takeover t WHERE t.file_id = h.id AND t.copy = h.before
        AND (h.before <> h.copy OR (
            (f.pending_copy IS NULL OR coalesce((f.pending_copy ->> 'restore')::boolean, false))
            AND EXISTS (SELECT 1 FROM done_for w
                WHERE w.file_id = h.id AND w.id > t.id AND w.rebuilds))));

UPDATE published_file f SET pending_copy = jsonb_set(f.pending_copy, '{values,replaced}', 'true'::jsonb)
WHERE coalesce((f.pending_copy ->> 'restore')::boolean, false)
    AND coalesce((f.previous_values #>> '{before,replaced}')::boolean, false);

WITH mark AS (
    SELECT id, min(decided_at) OVER (PARTITION BY images) AS at, split_part(images, '-', 1) AS head,
        split_part(images, '-', 2) AS second, split_part(images, '-', 3) AS third
    FROM decision WHERE found_by = 'search' AND images IS NOT NULL
), target AS (
    SELECT id, at,
        CASE WHEN head = 'd' AND left(third, 1) = 'f' THEN pg_temp.row_id(substr(third, 2)) END AS file_id,
        CASE WHEN head = 'd' AND left(third, 1) = 'c' THEN pg_temp.row_id(substr(third, 2))
            WHEN head NOT IN ('', 'd') AND translate(head, '0123456789abcdef', '') = ''
                THEN pg_temp.row_id(CASE WHEN left(second, 1) = 'c' THEN substr(second, 2) ELSE second END)
        END AS chapter_id
    FROM mark
), made_on AS (
    SELECT t.id, pg_temp.copy_of(c.source, c.identity) AS copy
    FROM target t JOIN chapter c ON c.id = t.chapter_id
    UNION ALL
    SELECT t.id, CASE
        WHEN NOT f.replaced OR t.at > coalesce(taken.at, d.decided_at, 'infinity') THEN h.copy
        -- another takeover since the mark: no stored version tells the copy it was made on
        WHEN EXISTS (SELECT 1 FROM takeover o
            WHERE o.file_id = f.id AND o.id IS DISTINCT FROM taken.id AND o.at >= t.at) THEN NULL
        WHEN h.before <> h.copy THEN h.before
        -- an unchanged copy: the stored version is the replaced one unless a rebuild or a rework replaced it since
        WHEN h.before = h.copy AND taken.id IS NOT NULL AND NOT EXISTS (
            SELECT 1 FROM done_for w WHERE w.file_id = f.id AND w.id > taken.id AND w.rebuilds
        ) THEN h.before
    END
    FROM target t JOIN published_file f ON f.id = t.file_id JOIN held h ON h.id = f.id
    LEFT JOIN LATERAL (
        SELECT o.id, o.at FROM takeover o WHERE o.file_id = f.id AND o.copy = h.copy ORDER BY o.id DESC LIMIT 1
    ) taken ON true
    LEFT JOIN dossier d ON d.id = h.junk_dossier
)
UPDATE decision SET learned_on = m.copy FROM made_on m WHERE m.id = decision.id;

DROP TABLE done_for, takeover, held;
DROP FUNCTION pg_temp.copy_of(TEXT, TEXT);
DROP FUNCTION pg_temp.row_id(TEXT);
