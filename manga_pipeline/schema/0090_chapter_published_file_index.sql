-- Index chapter(published_file_id, id DESC) for status._conversions and conversion/rewrite lookups.
CREATE INDEX chapter_published_file ON chapter (published_file_id, id DESC);
