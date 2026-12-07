-- Schema step 0094: pages a person offers as junk candidates with `junk offer` (SPEC "Junk decisions", Units and
-- Decision commands). The junk scan of a page chapter adds each offer holding the chapter's content digest as a unit;
-- a candidate opened for one is marked offered and never listed to a review. Workflow state: `state reset` empties it.
CREATE TABLE junk_offer (
    chapter_id BIGINT NOT NULL REFERENCES chapter (id) ON DELETE CASCADE,
    page INTEGER NOT NULL CHECK (page >= 0),
    content_digest TEXT NOT NULL,
    offered_at TEXT NOT NULL,
    PRIMARY KEY (chapter_id, page)
);
ALTER TABLE junk_candidate ADD COLUMN offered BOOLEAN NOT NULL DEFAULT FALSE;
