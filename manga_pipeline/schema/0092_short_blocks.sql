-- Schema step 0092 (SPEC "Junk decisions", Units): a strip scan records its short blocks (short). Kept scans
-- (chapter_edit.scan, read by junk late) written before it get none; junk_scan rows are left without it, so every open
-- strip chapter is scanned again (workflow.SCANNED).
UPDATE chapter_edit SET scan = (scan::jsonb || '{"short": []}')::text
WHERE scan IS NOT NULL AND scan::jsonb ->> 'layout' = 'strip';
