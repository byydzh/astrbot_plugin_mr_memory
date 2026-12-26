"""Offline acceptance checks. Never run the full projection in the recall path."""

from .projection import full


def check_invariants(db):
    def count(sql):
        return db.execute("SELECT count(*) FROM (" + sql + ")").fetchone()[0]

    failures = {
        "mirrors": count("""SELECT id FROM node WHERE region='K' AND kind IN ('episode','event','semantic')
                         UNION ALL SELECT src FROM edge WHERE rel='same_l1'"""),
        "orphans": count("""SELECT e.src FROM edge e LEFT JOIN node a ON a.id=e.src LEFT JOIN node b ON b.id=e.dst
            WHERE a.id IS NULL OR b.id IS NULL OR (a.region!='E' OR b.region!='E' OR e.rel NOT IN ('adjacent','REPLY_TO','RESPONDS_TO',
            'before','bot','next','received','reply_back','reply_to','same_author_later','voice')) AND NOT EXISTS
            (SELECT 1 FROM edge_support s WHERE (s.src,s.dst,s.rel)=(e.src,e.dst,e.rel))"""),
        "invalid_support": count("""SELECT owner FROM edge_support s LEFT JOIN node n ON n.id=s.owner
            LEFT JOIN edge e ON (e.src,e.dst,e.rel)=(s.src,s.dst,s.rel)
            WHERE n.id IS NULL OR e.src IS NULL OR n.region='E' OR n.revision!=s.owner_rev
            OR n.status IN ('INVALIDATED','HISTORICAL','RETRACTED','SUPERSEDED')"""),
        "projection": full(db)[1],
        "vectors": count("""SELECT n.id FROM node n LEFT JOIN network_vector v ON v.id=n.id
            WHERE n.region!='E' AND n.status IN ('ACTIVE','CONFLICTED') AND v.id IS NULL
            UNION ALL SELECT v.id FROM network_vector v LEFT JOIN node n ON n.id=v.id
            WHERE n.id IS NULL OR n.revision!=v.revision OR length(v.vector)!=4*(SELECT dimensions FROM network_scope)"""),
        "withdrawn": count("""WITH gone AS (SELECT id FROM withdrawn UNION SELECT id FROM node WHERE status='INVALIDATED')
            SELECT id FROM node WHERE id IN gone AND (body!='' OR subjects!='[]' OR status!='INVALIDATED')
            UNION ALL SELECT id FROM subject WHERE id IN gone UNION ALL SELECT id FROM network_vector WHERE id IN gone
            UNION ALL SELECT id FROM change WHERE id IN gone UNION ALL SELECT src FROM edge WHERE src IN gone OR dst IN gone
            UNION ALL SELECT id FROM network_l1_pending WHERE id IN gone
            UNION ALL SELECT id FROM network_l1_clock WHERE id IN gone
            UNION ALL SELECT src FROM edge_basis WHERE src IN gone OR dst IN gone
            UNION ALL SELECT src FROM derived_shortcut WHERE via IN gone OR src IN gone OR dst IN gone"""),
    }
    if any(failures.values()):
        raise AssertionError(failures)
    return failures
