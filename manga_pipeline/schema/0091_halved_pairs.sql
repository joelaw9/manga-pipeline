-- Schema step 0091 (SPEC "Junk decisions", Pages): an unsplit page scan records its halved pairs (halves). Kept scans
-- (chapter_edit.scan, read by junk late) written before it get none; junk_scan rows are left without it, so every open
-- page chapter is scanned again (workflow.SCANNED).
UPDATE chapter_edit SET scan = (scan::jsonb || '{"halves": []}')::text
WHERE scan IS NOT NULL AND scan::jsonb ->> 'layout' = 'pages' AND scan::jsonb ->> 'split' = 'false';
