-- Schema step 0104 (SPEC "State"): the bulk_conversion wait is renamed baseline (a series waits until it has a baseline).

ALTER TABLE chapter DROP CONSTRAINT chapter_waiting_on_check;
UPDATE chapter SET waiting_on = 'baseline' WHERE waiting_on = 'bulk_conversion';
ALTER TABLE chapter ADD CONSTRAINT chapter_waiting_on_check
    CHECK (waiting_on IN (
        'suwayomi_download', 'baseline', 'junk_decision', 'kavita_scan', 'metadata_check', 'open_copy'
    ));
