-- Schema step 0111 (SPEC "Junk decisions": badges): decision kind 'badge' (its key is junk.badges.Badge.key_text) and
-- a scan's badge search: every stored scan (junk_scan.scan, a kept chapter_edit.scan) gets the badge ids it searched
-- ("badge_keys", store.badge_id: md5 of each key, sorted) and the matches it found ("badges"): none, as no badge
-- decision exists before this step. Candidates have no badge kind.

ALTER TABLE junk_decision DROP CONSTRAINT junk_decision_kind_check;
ALTER TABLE junk_decision ADD CONSTRAINT junk_decision_kind_check
    CHECK (kind IN ('block', 'probe', 'piece', 'page', 'band', 'frame', 'logo', 'cut', 'badge'));

UPDATE junk_scan SET scan = (scan::jsonb || '{"badge_keys": [], "badges": []}'::jsonb)::text;
UPDATE chapter_edit SET scan = (scan::jsonb || '{"badge_keys": [], "badges": []}'::jsonb)::text WHERE scan IS NOT NULL;
