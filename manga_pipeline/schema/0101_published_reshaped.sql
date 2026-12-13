-- Schema step 0101 (SPEC "Library copies"): published_file.reshaped, how many fewer pages convert's reshape made of
-- the download's images than there were (a joined sliver is no page; a split chapter counts the pages it is cut into;
-- negative when a stitched chapter's images hold more pages). NULL with pages_in; publish records it beside pages_in,
-- from convert_result's reshape (0 when the outcome rendered nothing). Filled here from each row's junk chapter, and
-- on the queued copies (pending_copy's values) and stored versions (previous_values' before) a settle or a restore
-- writes back, so none brings back a version without it. NULL where it is not known: no page count, or no junk
-- chapter left to read it from (a file published before junk_chapter was recorded, a joined file); such a file is
-- compared as served (SPEC "Library copies"). 0 where its chapter's conversion rendered nothing.
CREATE FUNCTION pg_temp.reshaped(chapter_id BIGINT, pages_in BIGINT) RETURNS INTEGER LANGUAGE sql AS $$
    SELECT CASE WHEN pages_in IS NULL THEN NULL ELSE (
        SELECT CASE WHEN jsonb_typeof(c.convert_result::jsonb -> 'reshape') = 'object'
            THEN (c.convert_result::jsonb #>> '{reshape,pages_in}')::int
                - (c.convert_result::jsonb #>> '{reshape,pages_out}')::int
            ELSE 0 END
        FROM chapter c WHERE c.id = chapter_id AND c.convert_result IS NOT NULL
    ) END
$$;

ALTER TABLE published_file ADD COLUMN reshaped INTEGER;

UPDATE published_file SET reshaped = pg_temp.reshaped(junk_chapter, pages_in) WHERE pages_in IS NOT NULL;
ALTER TABLE published_file ADD CONSTRAINT published_file_reshaped_with_pages CHECK (reshaped IS NULL OR pages_in IS NOT NULL);

UPDATE published_file SET pending_copy = jsonb_set(pending_copy, '{values,reshaped}', coalesce(to_jsonb(
        pg_temp.reshaped((pending_copy #>> '{values,junk_chapter}')::bigint, (pending_copy #>> '{values,pages_in}')::bigint)
    ), 'null'::jsonb))
WHERE pending_copy -> 'values' ? 'pages_in';

UPDATE published_file SET previous_values = jsonb_set(previous_values, '{before,reshaped}', coalesce(to_jsonb(
        pg_temp.reshaped((previous_values #>> '{before,junk_chapter}')::bigint, (previous_values #>> '{before,pages_in}')::bigint)
    ), 'null'::jsonb))
WHERE previous_values -> 'before' ? 'pages_in';

DROP FUNCTION pg_temp.reshaped(BIGINT, BIGINT);
