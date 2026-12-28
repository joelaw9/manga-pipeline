-- Schema step 0115: the shared settings, 1 row per dotted key of manga_pipeline/settings.yaml (SPEC "Config").
CREATE TABLE setting (
    key text PRIMARY KEY,
    value jsonb NOT NULL
);
