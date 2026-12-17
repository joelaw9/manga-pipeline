-- Schema step 0106 (SPEC "Junk decisions"): a kept scan's watermark keys are the series' keys as its Done left them.
--
-- Done now keeps the keys its decide was given and those it found (`junk late` counted a key the file's own decide
-- found as learned since). Done wrote the found keys to junk_watermark in the transaction that wrote the edit row, so
-- for the kept scans before this step a key whose row has the edit row's xmin is the file's own. xmin is used once,
-- here: a dump and restore or a later rewrite of either row changes it, so no standing rule can read it; a key whose
-- row was rewritten since stays out, as before this step. Its own union: applied again, it adds nothing.
-- Known limit: step 0092 (short blocks) rewrote every kept strip scan then, so those rows keep no marker of their own
-- Done (2,600 on 2026-12-16) and get nothing here; `junk late` may list such a file for a watermark its own Done found
-- (28 of the 267 files listed for watermarks then).
UPDATE chapter_edit e SET scan_watermarks = (
    SELECT jsonb_agg(k ORDER BY k) FROM (
        SELECT jsonb_array_elements_text(coalesce(e.scan_watermarks, '[]'::jsonb)) AS k
        UNION
        SELECT w.key FROM junk_watermark w JOIN chapter c ON c.id = e.chapter_id JOIN series s ON s.id = c.series_id
        WHERE w.series_key = s.rules_key AND w.xmin = e.xmin
    ) u)
WHERE e.scan IS NOT NULL AND EXISTS (
    SELECT 1 FROM junk_watermark w JOIN chapter c ON c.id = e.chapter_id JOIN series s ON s.id = c.series_id
    WHERE w.series_key = s.rules_key AND w.xmin = e.xmin
        AND NOT coalesce(e.scan_watermarks, '[]'::jsonb) ? w.key);
