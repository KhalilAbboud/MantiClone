-- Full-text search also sees the text read on figures by OCR (meta.ocr_text), next to the VLM description.
-- Idempotent: safe on a fresh database and on the running one.
ALTER TABLE elements DROP COLUMN IF EXISTS tsv;
ALTER TABLE elements ADD COLUMN tsv TSVECTOR GENERATED ALWAYS AS (
    to_tsvector('simple', coalesce(text, '') || ' ' || coalesce(meta->>'vlm_description', '') || ' ' ||
                          coalesce(meta->>'ocr_text', ''))
) STORED;
CREATE INDEX IF NOT EXISTS elements_tsv_idx ON elements USING gin (tsv);
