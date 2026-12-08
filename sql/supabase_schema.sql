BEGIN;
SET LOCAL search_path TO public;

CREATE TABLE IF NOT EXISTS peer_reviews (
    id bigint generated always as identity primary key,
    created_at timestamptz not null default now(),
    reviewer_name text not null,
    role_tag text not null,
    affiliation_or_handle text,
    preset_tested text not null,
    rating integer not null check (rating between 1 and 5),
    comment text not null,
    CONSTRAINT peer_reviews_name_length CHECK (
        char_length(btrim(reviewer_name)) >= 2
        AND char_length(reviewer_name) <= 80
        AND reviewer_name !~ '[[:cntrl:]]'
    ),
    CONSTRAINT peer_reviews_role_tag CHECK (role_tag IN (
        'Aerospace / Control Systems Engineer',
        'Physics / Math Educator',
        'Engineering Student',
        'University Admissions / General Reviewer'
    )),
    CONSTRAINT peer_reviews_affiliation_length CHECK (char_length(affiliation_or_handle) <= 120),
    CONSTRAINT peer_reviews_preset_length CHECK (
        preset_tested ~ '[^[:space:]]' AND char_length(preset_tested) <= 120
    ),
    CONSTRAINT peer_reviews_comment_length CHECK (
        char_length(regexp_replace(comment, '^[[:space:]]+|[[:space:]]+$', '', 'g')) >= 10
        AND char_length(comment) <= 1000
    )
);

CREATE INDEX IF NOT EXISTS peer_reviews_newest_idx ON peer_reviews (created_at DESC, id DESC);

ALTER TABLE peer_reviews ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS peer_reviews_anon_read ON peer_reviews;
CREATE POLICY peer_reviews_anon_read ON peer_reviews FOR SELECT TO anon USING (true);

DROP POLICY IF EXISTS peer_reviews_anon_submit ON peer_reviews;
CREATE POLICY peer_reviews_anon_submit ON peer_reviews FOR INSERT TO anon WITH CHECK (true);

-- PostgreSQL fills the identity and timestamp. Public clients supply the six review fields.
REVOKE ALL ON TABLE peer_reviews FROM PUBLIC, anon, authenticated;
REVOKE ALL ON SEQUENCE peer_reviews_id_seq FROM PUBLIC, anon, authenticated;
GRANT SELECT ON TABLE peer_reviews TO anon;
GRANT INSERT (reviewer_name, role_tag, affiliation_or_handle, preset_tested, rating, comment)
    ON TABLE peer_reviews TO anon;

COMMIT;
