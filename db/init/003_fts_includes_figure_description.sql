-- Full-text search must see figure descriptions too (dense search already does).
-- Idempotent: safe on a fresh database and on the running one.
ALTER TABLE elements DROP COLUMN IF EXISTS tsv;
ALTER TABLE elements ADD COLUMN tsv TSVECTOR GENERATED ALWAYS AS (
    to_tsvector('simple', coalesce(text, '') || ' ' || coalesce(meta->>'vlm_description', ''))
) STORED;
CREATE INDEX IF NOT EXISTS elements_tsv_idx ON elements USING gin (tsv);
