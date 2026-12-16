-- Schema step 0109 (SPEC "Junk decisions", Decisions): the mixed mark. A decision whose unit holds both junk and
-- content carries a person's note asking for its junk part to be cut out of the published files; the mark is open
-- while the note is not null. Set and cleared by acts (junk mixed), which write a copy and retire the old row.

ALTER TABLE junk_decision ADD COLUMN mixed_note TEXT;
