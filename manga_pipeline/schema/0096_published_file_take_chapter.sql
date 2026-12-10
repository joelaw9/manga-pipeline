-- Schema step 0096: the Suwayomi chapter a person chose for a published file with `source replace --take` (SPEC
-- "Source review", "Library copies"): a download of it the better-copy rule finds a duplicate of the file is better.
-- Cleared by `replace` without `--take`, `rewrite restore` and a reused row.
ALTER TABLE published_file ADD COLUMN take_chapter BIGINT;
