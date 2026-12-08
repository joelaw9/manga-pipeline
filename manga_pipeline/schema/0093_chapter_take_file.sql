-- Schema step 0093: the published file a person took with `chapter take` (SPEC "Library copies"): the copy check
-- takes it as a better copy without the rule. No foreign key: a join deletes file rows; the copy check judges a
-- dangling id (library_copy._taken).
ALTER TABLE chapter ADD COLUMN take_file BIGINT;
