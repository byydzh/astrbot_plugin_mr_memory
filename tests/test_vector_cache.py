"""The cache is a read optimisation, including across rollback and invalidation."""
from contextlib import closing
import sqlite3

import numpy as np
import pytest

from mr_memory.network import vector_cache as vc
from mr_memory.network.recall import search
from mr_memory.network.storage import opened
from mr_memory.store import Store


def test_warm_snapshot_matches_sql_across_mutations(tmp_path, monkeypatch):
    monkeypatch.setattr(vc, "_memory", lambda: (1024**3, 700 * 1024**2))
    pool = vc.VectorPool(-1)
    with closing(Store(tmp_path / "g.db", "p:GroupMessage:1", vector_pool=pool)) as store:
        store.bind_network_space("m", 2)
        db, cache = store.db, store.vector_cache
        db.execute("PRAGMA journal_mode=WAL")
        x, y = np.eye(2, dtype="<f4")
        keys = ["M|x", "S|y", "K|z", "E|message:1"]
        with db:
            for k in keys:
                db.execute("INSERT INTO node VALUES(?,?,'kind','',0,'[]','ACTIVE',1)", (k,k[0]))
                db.execute("INSERT INTO subject VALUES('u1',?)", (k,))
            db.executemany("INSERT INTO network_vector VALUES(?,1,?)", [(k,x.tobytes()) for k in keys[:-1]])
            db.execute("INSERT INTO memory_embeddings(umo,owner_type,owner_key,model,dimensions,vector) VALUES(?,'message','1','m',2,?)", (store.umo,x.tobytes()))

        def compare():
            with closing(sqlite3.connect(store.path.as_uri() + "?mode=ro", uri=True)) as read:
                read.execute("PRAGMA query_only=ON")
                read.execute("BEGIN")
                net = opened(read)
                for terms, people, both in [([x],["u1"],True), ([y,x],["u1"],False), ([x],[],False)]:
                    exact = search(net,terms,"m",4,people,both=both)
                    assert search(net,terms,"m",4,people,both=both,cache=cache) == exact
                return exact

        assert compare()["E"] == ["E|message:1"]
        original = cache.index
        assert original is not None
        with db:
            db.execute("UPDATE node SET status='INVALIDATED' WHERE id='M|x'")
            db.execute("UPDATE node SET revision=2 WHERE id='S|y'")
            db.execute("UPDATE memory_embeddings SET vector=?", (y.tobytes(),))
            db.execute("INSERT OR REPLACE INTO network_vector VALUES('K|z',1,?)", (y.tobytes(),))
        hits = compare()
        assert not hits["M"] and not hits["S"] and hits["K"] == ["K|z"]
        assert cache.index is original
        for key in ("E|message:1","K|z"):
            pos = original.positions[key]
            assert np.array_equal(original.arrays[0][pos], y)
        db.execute("DELETE FROM memory_embeddings")
        db.rollback()
        assert compare() == hits
        with db:
            db.execute("INSERT OR REPLACE INTO network_vector VALUES('S|y',2,?)", (x.tobytes(),))
            db.execute("DELETE FROM memory_embeddings")
            db.execute("UPDATE node SET status='QUARANTINED' WHERE id='M|x'")
            db.execute("DELETE FROM subject WHERE id='K|z'")
            db.execute("DELETE FROM node WHERE id='K|z'")
        assert compare() == {"M":[],"S":["S|y"],"E":[],"K":[]}
        with db:
            db.execute("UPDATE node SET status='CONFLICTED' WHERE id='M|x'")
        assert compare()["M"] == ["M|x"]
        with db:
            db.execute("UPDATE node SET status='RETRACTED' WHERE id='S|y'")
            db.executemany("INSERT INTO mr_vector_delta(id) VALUES('M|x')", [()] * 4400)
        assert not compare()["S"] and cache.index is not original
        assert db.execute("SELECT count(*) FROM mr_vector_delta").fetchone()[0] < 4352
        monkeypatch.setattr(vc, "_memory", lambda: (1024**3, 1024))
        assert compare()["M"] == ["M|x"] and cache.index is None
    assert not pool.entries


def test_pool_budget_eviction_and_disable(tmp_path, monkeypatch):
    mib = 1024**2
    monkeypatch.setattr(vc, "_memory", lambda: (100*mib, 50*mib))
    pool = vc.VectorPool(1)
    a,b = vc.VectorCache(pool),vc.VectorCache(pool)
    assert vc.VectorPool(-1).limit() == 20*mib
    assert a._reserve(100, 512)
    a.loading = False
    assert b._reserve(100, 512)
    assert list(pool.entries) == [b]
    assert not a._reserve(500, 640)
    assert b in pool.entries
    with closing(Store(tmp_path / "off.db", "p:GroupMessage:1", vector_pool=vc.VectorPool(0))) as store:
        assert store.vector_cache is None
    with pytest.raises(ValueError):
        vc.VectorPool(-2)
