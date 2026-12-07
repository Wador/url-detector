CREATE TABLE IF NOT EXISTS predictions (
    id            SERIAL PRIMARY KEY,
    ts            TIMESTAMPTZ NOT NULL DEFAULT now(),
    url           TEXT NOT NULL,
    label         INT NOT NULL,
    score         DOUBLE PRECISION NOT NULL,
    model_version TEXT,
    features      JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS drift_metrics (
    id             SERIAL PRIMARY KEY,
    ts             TIMESTAMPTZ NOT NULL DEFAULT now(),
    n_rows         INT,
    n_drifted      INT,
    drifted_share  DOUBLE PRECISION,
    dataset_drift  BOOLEAN
);
