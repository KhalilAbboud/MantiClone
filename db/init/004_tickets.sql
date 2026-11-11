-- Fake maintenance-service data for the MCP server. The four seeded rows are the incident history printed in the
-- manual (INC-104 .. INC-130); their statuses are an assumption for the demo, the manual only says "surveillance",
-- "examen", "analyse de tendance", "suivi".
CREATE SEQUENCE IF NOT EXISTS ticket_seq START 200;

CREATE TABLE IF NOT EXISTS maint_tickets (
    ticket_id       TEXT PRIMARY KEY,
    equipment_id    TEXT NOT NULL,
    asset           TEXT,
    title           TEXT NOT NULL,
    description     TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('open', 'monitoring', 'closed')),
    opened_on       DATE NOT NULL,
    created_by      TEXT,                 -- NULL for the seeded history
    idempotency_key TEXT UNIQUE,          -- the approval nonce: one approval creates at most one ticket
    content_hash    TEXT
);
CREATE INDEX IF NOT EXISTS maint_tickets_equipment_idx ON maint_tickets (equipment_id, opened_on DESC);

INSERT INTO maint_tickets (ticket_id, equipment_id, asset, title, description, status, opened_on) VALUES
 ('INC-104', 'SAN-LAB-2000', 'Fabric A',      'Perte temporaire de chemin HBA1',  'Perte temporaire de chemin HBA1 ; surveillance', 'monitoring', '2026-09-18'),
 ('INC-117', 'SAN-LAB-2000', 'Disque B03',    'Pré-alerte disque B03',            'Pré-alerte ; examen du groupe de protection',    'open',       '2026-10-02'),
 ('INC-125', 'SAN-LAB-2000', 'Volume VOL-DB', 'Capacité VOL-DB à 88 %',           'Capacité à 88 % ; analyse de tendance',          'open',       '2026-10-20'),
 ('INC-130', 'SAN-LAB-2000', 'Contrôleur B',  'Événement non reproductible',      'Événement non reproductible ; suivi',            'monitoring', '2026-10-25')
ON CONFLICT (ticket_id) DO NOTHING;
