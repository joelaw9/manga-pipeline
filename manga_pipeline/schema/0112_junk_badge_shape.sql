-- Schema step 0112 (SPEC "Junk decisions": badges, shape badges): every stored scan (junk_scan.scan, a kept
-- chapter_edit.scan) gets the shape matches it skipped on art ("badge_skipped"): none, as no shape badge exists before
-- this step; and each of its badge matches gets "flat": false (a box badge's match, as every match before this step).

UPDATE junk_scan SET scan = (
    scan::jsonb || jsonb_build_object(
        'badge_skipped', '[]'::jsonb,
        'badges', (SELECT coalesce(jsonb_agg(b || '{"flat": false}'::jsonb ORDER BY n), '[]'::jsonb)
            FROM jsonb_array_elements(coalesce(scan::jsonb -> 'badges', '[]'::jsonb)) WITH ORDINALITY AS e(b, n))
    )
)::text;
UPDATE chapter_edit SET scan = (
    scan::jsonb || jsonb_build_object(
        'badge_skipped', '[]'::jsonb,
        'badges', (SELECT coalesce(jsonb_agg(b || '{"flat": false}'::jsonb ORDER BY n), '[]'::jsonb)
            FROM jsonb_array_elements(coalesce(scan::jsonb -> 'badges', '[]'::jsonb)) WITH ORDINALITY AS e(b, n))
    )
)::text WHERE scan IS NOT NULL;
