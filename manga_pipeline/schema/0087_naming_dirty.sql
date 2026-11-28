-- Schema step 0087: trigger-backed dirty tracking and optimistic concurrency sequence for series_naming.
-- Lets rewrite.compare skip unchanged series and compute _hash/_plan lock-free in a REPEATABLE READ snapshot.

ALTER TABLE series_naming ADD COLUMN dirty BOOLEAN NOT NULL DEFAULT true;
ALTER TABLE series_naming ADD COLUMN dirty_seq BIGINT NOT NULL DEFAULT 1;

CREATE FUNCTION mark_naming_dirty_series(sid BIGINT) RETURNS void LANGUAGE plpgsql AS $$
BEGIN
    IF sid IS NULL THEN
        RETURN;
    END IF;
    IF EXISTS (SELECT 1 FROM series WHERE id = sid) THEN
        INSERT INTO series_naming (series_id, naming_hash, compared_at, dirty, dirty_seq)
        VALUES (sid, '', '', true, 1)
        ON CONFLICT (series_id) DO UPDATE
            SET dirty = true, dirty_seq = series_naming.dirty_seq + 1;
    END IF;
END $$;

CREATE FUNCTION mark_naming_dirty() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        PERFORM mark_naming_dirty_series(OLD.series_id);
        RETURN OLD;
    END IF;
    IF TG_OP = 'UPDATE' AND OLD.series_id IS DISTINCT FROM NEW.series_id THEN
        PERFORM mark_naming_dirty_series(OLD.series_id);
    END IF;
    PERFORM mark_naming_dirty_series(NEW.series_id);
    RETURN NEW;
END $$;

CREATE FUNCTION mark_naming_dirty_on_series() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF OLD.naming_basis IS DISTINCT FROM NEW.naming_basis
       OR OLD.status IS DISTINCT FROM NEW.status
       OR OLD.kavita_series_id IS DISTINCT FROM NEW.kavita_series_id
       OR OLD.baseline_at IS DISTINCT FROM NEW.baseline_at
       OR (to_jsonb(OLD) ->> 'rules_key') IS DISTINCT FROM (to_jsonb(NEW) ->> 'rules_key')
    THEN
        PERFORM mark_naming_dirty_series(NEW.id);
    END IF;
    RETURN NEW;
END $$;

CREATE FUNCTION mark_naming_dirty_volume_cover() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    old_sid BIGINT;
    new_sid BIGINT;
BEGIN
    IF TG_OP = 'DELETE' THEN
        SELECT series_id INTO old_sid FROM chapter WHERE id = OLD.chapter_id;
        PERFORM mark_naming_dirty_series(old_sid);
        RETURN OLD;
    END IF;
    IF TG_OP = 'UPDATE' AND OLD.chapter_id IS DISTINCT FROM NEW.chapter_id THEN
        SELECT series_id INTO old_sid FROM chapter WHERE id = OLD.chapter_id;
        PERFORM mark_naming_dirty_series(old_sid);
    END IF;
    SELECT series_id INTO new_sid FROM chapter WHERE id = NEW.chapter_id;
    PERFORM mark_naming_dirty_series(new_sid);
    RETURN NEW;
END $$;

CREATE TRIGGER naming_dirty_fetched
    AFTER INSERT OR UPDATE OR DELETE ON fetched
    FOR EACH ROW EXECUTE FUNCTION mark_naming_dirty();

CREATE TRIGGER naming_dirty_published_file
    AFTER INSERT OR UPDATE OR DELETE ON published_file
    FOR EACH ROW EXECUTE FUNCTION mark_naming_dirty();

CREATE TRIGGER naming_dirty_chapter
    AFTER INSERT OR UPDATE OR DELETE ON chapter
    FOR EACH ROW EXECUTE FUNCTION mark_naming_dirty();

CREATE TRIGGER naming_dirty_series_volume_cover
    AFTER INSERT OR UPDATE OR DELETE ON series_volume_cover
    FOR EACH ROW EXECUTE FUNCTION mark_naming_dirty();

CREATE TRIGGER naming_dirty_volume_cover_wanted
    AFTER INSERT OR UPDATE OR DELETE ON volume_cover_wanted
    FOR EACH ROW EXECUTE FUNCTION mark_naming_dirty();

CREATE TRIGGER naming_dirty_naming_edit
    AFTER INSERT OR UPDATE OR DELETE ON naming_edit
    FOR EACH ROW EXECUTE FUNCTION mark_naming_dirty();

CREATE TRIGGER naming_dirty_series
    AFTER UPDATE ON series
    FOR EACH ROW EXECUTE FUNCTION mark_naming_dirty_on_series();

CREATE TRIGGER naming_dirty_volume_cover
    AFTER INSERT OR UPDATE OR DELETE ON volume_cover
    FOR EACH ROW EXECUTE FUNCTION mark_naming_dirty_volume_cover();
