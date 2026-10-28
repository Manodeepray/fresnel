-- ProceduralInterp — PostgreSQL schema
-- Durable records: experiments, runs, alerts, interventions

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id   TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    description     TEXT DEFAULT '',
    tags            TEXT[] DEFAULT '{}',
    sweep_config    JSONB,
    created_at      DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    experiment_id   TEXT NOT NULL REFERENCES experiments(experiment_id),
    name            TEXT,
    state           TEXT NOT NULL DEFAULT 'idle',
    config          JSONB NOT NULL,
    current_step    INTEGER DEFAULT 0,
    total_steps     INTEGER,
    loss            DOUBLE PRECISION,
    pid             INTEGER,
    log_path        TEXT,
    tags            TEXT[] DEFAULT '{}',
    notes           TEXT DEFAULT '',
    created_at      DOUBLE PRECISION NOT NULL,
    updated_at      DOUBLE PRECISION NOT NULL,
    ended_at        DOUBLE PRECISION
);

CREATE INDEX IF NOT EXISTS idx_runs_experiment ON runs(experiment_id);
CREATE INDEX IF NOT EXISTS idx_runs_state ON runs(state);

CREATE TABLE IF NOT EXISTS interventions (
    intervention_id TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES runs(run_id),
    type            TEXT NOT NULL,
    step            INTEGER NOT NULL,
    params          JSONB NOT NULL DEFAULT '{}',
    checkpoint_path TEXT,           -- checkpoint saved before executing
    status          TEXT NOT NULL DEFAULT 'pending',
    created_at      DOUBLE PRECISION NOT NULL,
    applied_at      DOUBLE PRECISION
);

CREATE INDEX IF NOT EXISTS idx_interventions_run ON interventions(run_id);

CREATE TABLE IF NOT EXISTS judge_verdicts (
    verdict_id      TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES runs(run_id),
    step            INTEGER NOT NULL,
    criterion       TEXT NOT NULL,
    score           DOUBLE PRECISION,
    verdict         TEXT,
    reasoning       TEXT,
    model           TEXT,
    created_at      DOUBLE PRECISION NOT NULL
);
