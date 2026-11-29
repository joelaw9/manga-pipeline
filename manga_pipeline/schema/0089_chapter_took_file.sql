-- Schema step 0089: record whether a download chapter took a published_file at junk (better copy), so
-- workflow.layout_changed clears published_file_id and volume_cover only on better copies, preserving
-- adopted conversions (including re-downloaded ones) and validate-assigned covers on new downloads.
ALTER TABLE chapter ADD COLUMN took_file BOOLEAN NOT NULL DEFAULT false;
