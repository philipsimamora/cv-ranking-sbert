#!/bin/bash
set -e

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL
    CREATE EXTENSION IF NOT EXISTS pgcrypto;

    -- Application role (read/write, append-only on audit_logs)
    DO \$\$
    BEGIN
        IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = '${DB_APP_USER}') THEN
            CREATE ROLE ${DB_APP_USER} LOGIN PASSWORD '${DB_APP_PASSWORD}';
        END IF;
        IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = '${DB_AUDITOR_USER}') THEN
            CREATE ROLE ${DB_AUDITOR_USER} LOGIN PASSWORD '${DB_AUDITOR_PASSWORD}';
        END IF;
    END
    \$\$;

    -- Core schema matching SDD Section 4.1
    CREATE TABLE IF NOT EXISTS users (
        id SERIAL PRIMARY KEY,
        username VARCHAR(100) UNIQUE NOT NULL,
        password_hash VARCHAR(255) NOT NULL,
        role VARCHAR(32) NOT NULL CHECK (role IN ('admin', 'hiring_manager', 'recruiter', 'validator')),
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    CREATE TABLE IF NOT EXISTS jobs (
        id SERIAL PRIMARY KEY,
        title VARCHAR(200) NOT NULL,
        category VARCHAR(100) NOT NULL,
        description TEXT NOT NULL,
        mandatory_skills JSONB NOT NULL,
        embedding JSONB,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    CREATE TABLE IF NOT EXISTS resumes (
        id SERIAL PRIMARY KEY,
        candidate_code VARCHAR(64) UNIQUE NOT NULL,
        clean_text TEXT NOT NULL,
        embedding JSONB,
        predicted_category VARCHAR(100),
        confidence DOUBLE PRECISION,
        model_version VARCHAR(100),
        uploaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        retention_until TIMESTAMPTZ NOT NULL
    );

    CREATE TABLE IF NOT EXISTS rankings (
        id SERIAL PRIMARY KEY,
        job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
        resume_id INTEGER NOT NULL REFERENCES resumes(id) ON DELETE CASCADE,
        rank_position INTEGER NOT NULL,
        cosine_score DOUBLE PRECISION NOT NULL,
        skill_coverage DOUBLE PRECISION NOT NULL,
        final_score DOUBLE PRECISION NOT NULL,
        matched_skills JSONB NOT NULL,
        missing_skills JSONB NOT NULL,
        model_version VARCHAR(100) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    CREATE TABLE IF NOT EXISTS audit_logs (
        id SERIAL PRIMARY KEY,
        ranking_id INTEGER NOT NULL,
        recruiter_username VARCHAR(100) NOT NULL,
        decision VARCHAR(20) NOT NULL CHECK (decision IN ('shortlist', 'hold', 'reject')),
        reason_text TEXT NOT NULL CHECK (length(trim(reason_text)) > 0),
        rank_position INTEGER NOT NULL,
        is_random_sample BOOLEAN NOT NULL DEFAULT FALSE,
        review_seconds DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    CREATE TABLE IF NOT EXISTS data_subject_requests (
        id SERIAL PRIMARY KEY,
        candidate_code VARCHAR(64) NOT NULL,
        request_type VARCHAR(20) NOT NULL CHECK (request_type IN ('access', 'rectify', 'delete')),
        status VARCHAR(32) NOT NULL DEFAULT 'completed',
        handled_by VARCHAR(100) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    );

    -- RBAC Data Privileges (SDD Section 4.5 #2)
    GRANT CONNECT ON DATABASE ${POSTGRES_DB} TO ${DB_APP_USER}, ${DB_AUDITOR_USER};
    GRANT USAGE ON SCHEMA public TO ${DB_APP_USER}, ${DB_AUDITOR_USER};

    -- cv_app: CRUD on operational tables
    GRANT SELECT, INSERT, UPDATE, DELETE ON users, jobs, resumes, rankings, data_subject_requests TO ${DB_APP_USER};
    -- cv_app: APPEND-ONLY on audit_logs (strictly NO UPDATE, NO DELETE)
    REVOKE ALL ON audit_logs FROM ${DB_APP_USER};
    GRANT SELECT, INSERT ON audit_logs TO ${DB_APP_USER};
    GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO ${DB_APP_USER};

    -- cv_auditor: READ-ONLY across all tables
    REVOKE ALL ON ALL TABLES IN SCHEMA public FROM ${DB_AUDITOR_USER};
    GRANT SELECT ON ALL TABLES IN SCHEMA public TO ${DB_AUDITOR_USER};
EOSQL
