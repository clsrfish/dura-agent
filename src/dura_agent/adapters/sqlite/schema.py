SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS agent_sessions (
    session_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    config_json TEXT NOT NULL,
    binding_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    run_owner TEXT,
    run_lease_until TEXT,
    PRIMARY KEY (session_id)
);

CREATE TABLE IF NOT EXISTS inbox_events (
    inbox_index INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    event_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    consumed_event_index INTEGER,
    FOREIGN KEY (session_id)
        REFERENCES agent_sessions(session_id)
);

CREATE INDEX IF NOT EXISTS inbox_events_pending_stream
    ON inbox_events(session_id, inbox_index)
    WHERE consumed_event_index IS NULL;

CREATE UNIQUE INDEX IF NOT EXISTS inbox_request_response
    ON inbox_events(session_id, json_extract(event_json, '$.request_id'))
    WHERE json_extract(event_json, '$.event_type') = 'tool_call_finished';

CREATE UNIQUE INDEX IF NOT EXISTS inbox_extension_response
    ON inbox_events(session_id, json_extract(event_json, '$.in_reply_to'))
    WHERE json_extract(event_json, '$.event_type') = 'extension_event';

CREATE UNIQUE INDEX IF NOT EXISTS inbox_operation_result
    ON inbox_events(session_id,
        COALESCE(json_extract(event_json, '$.operation_id'),
                 json_extract(event_json, '$.tool_call_id')))
    WHERE json_extract(event_json, '$.event_type')
        IN ('model_call_finished', 'tool_call_finished');

CREATE TABLE IF NOT EXISTS events (
    session_id TEXT NOT NULL,
    event_index INTEGER NOT NULL,
    event_id TEXT NOT NULL UNIQUE,
    event_json TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (session_id, event_index),
    FOREIGN KEY (session_id)
        REFERENCES agent_sessions(session_id)
);

CREATE INDEX IF NOT EXISTS events_request
    ON events(session_id, json_extract(event_json, '$.request.request_id'))
    WHERE json_extract(event_json, '$.event_type')
        = 'tool_call_dispatched';

CREATE INDEX IF NOT EXISTS inbox_pending_kind
    ON inbox_events(session_id, json_extract(event_json, '$.event_type'), inbox_index)
    WHERE consumed_event_index IS NULL;

CREATE TABLE IF NOT EXISTS tool_executions (
    session_id TEXT NOT NULL,
    tool_call_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('started', 'completed')),
    outcome TEXT,
    result_json TEXT,
    started_at TEXT NOT NULL,
    execution_owner TEXT NOT NULL,
    completed_at TEXT,
    PRIMARY KEY (session_id, tool_call_id),
    FOREIGN KEY (session_id)
        REFERENCES agent_sessions(session_id)
);
COMMIT;
"""
