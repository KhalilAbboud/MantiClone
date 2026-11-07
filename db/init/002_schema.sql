CREATE TABLE IF NOT EXISTS documents (
    document_id    TEXT NOT NULL,
    revision       TEXT NOT NULL,
    sha256         TEXT NOT NULL,
    title          TEXT,
    equipment_type TEXT,
    ingested_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (document_id, revision)
);

CREATE TABLE IF NOT EXISTS elements (
    id          BIGSERIAL PRIMARY KEY,
    document_id TEXT NOT NULL,
    revision    TEXT NOT NULL,
    element_id  TEXT NOT NULL,
    page        INT  NOT NULL,
    modality    TEXT NOT NULL CHECK (modality IN ('text','table_row','figure')),
    figure_id   TEXT,
    text        TEXT,
    image_path  TEXT,
    acl_groups  TEXT[] NOT NULL DEFAULT '{}',
    links       TEXT[] NOT NULL DEFAULT '{}',
    meta        JSONB  NOT NULL DEFAULT '{}',
    tsv         TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', coalesce(text,''))) STORED,
    UNIQUE (document_id, revision, element_id),
    FOREIGN KEY (document_id, revision) REFERENCES documents(document_id, revision) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS elements_tsv_idx ON elements USING gin (tsv);
CREATE INDEX IF NOT EXISTS elements_acl_idx ON elements USING gin (acl_groups);

CREATE TABLE IF NOT EXISTS text_embeddings (
    element_pk BIGINT PRIMARY KEY REFERENCES elements(id) ON DELETE CASCADE,
    embedding  vector(384) NOT NULL
);
CREATE INDEX IF NOT EXISTS text_emb_hnsw ON text_embeddings USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS image_embeddings (
    element_pk BIGINT PRIMARY KEY REFERENCES elements(id) ON DELETE CASCADE,
    embedding  vector(512) NOT NULL
);
CREATE INDEX IF NOT EXISTS image_emb_hnsw ON image_embeddings USING hnsw (embedding vector_cosine_ops);