"""Bounded exact-search blocks. SQLite owns visibility, versions and all vectors."""

import sys
import threading
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

import numpy as np


BLOCK = 384


# The read connection and version cursor must use the same SQLite snapshot.
# Keep only addresses, including deletions. A sleeping reader that missed the
# window reloads from SQLite. Rolled-back writes leave no invalidations.
def install(db):
    statements = [
        """CREATE TABLE IF NOT EXISTS mr_vector_delta(seq INTEGER PRIMARY KEY, id TEXT NOT NULL);""",
        """CREATE TRIGGER IF NOT EXISTS mr_vector_trim AFTER INSERT ON mr_vector_delta
           WHEN NEW.seq % 256 = 0 BEGIN
             DELETE FROM mr_vector_delta WHERE seq <= NEW.seq - 4096;
           END;""",
    ]
    for table, update in (
        ("node", "UPDATE OF id,status,revision"),
        ("network_vector", "UPDATE"),
        ("memory_embeddings", "UPDATE"),
    ):
        old = "'E|message:'||OLD.owner_key" if table == "memory_embeddings" else "OLD.id"
        new = old.replace("OLD.", "NEW.")
        for op, ids in (("INSERT", [new]), ("DELETE", [old]), (update, [old, new])):
            guard = ""
            if table == "memory_embeddings":
                guard = "WHEN " + " OR ".join(
                    f"{side}.owner_type='message'" for side, expr in (("OLD", old), ("NEW", new)) if expr in ids
                )
            log = f"INSERT INTO mr_vector_delta(id) VALUES({ids[0]});"
            if len(ids) == 2:
                log += f"INSERT INTO mr_vector_delta(id) SELECT {new} WHERE {new} IS NOT {old};"
            statements.append(f"""CREATE TRIGGER IF NOT EXISTS mr_vector_{table}_{op.split()[0]}
                AFTER {op} ON {table} {guard} BEGIN {log} END;""")
    db.executescript("\n".join(statements))


_UPPER = """SELECT n.id,v.vector,NULL FROM network_vector v JOIN node n ON n.id=v.id
    WHERE n.revision=v.revision AND n.status IN ('ACTIVE','CONFLICTED')"""
_RAW = """SELECT n.id,m.vector,m.dimensions FROM memory_embeddings m JOIN node n ON n.id='E|message:'||m.owner_key
    WHERE m.umo=(SELECT umo FROM network_scope) AND m.owner_type='message' AND m.model=?
    AND n.status IN ('ACTIVE','CONFLICTED')"""
_ALL = _UPPER + " UNION ALL " + _RAW
_ONE = _UPPER + " AND v.id=? UNION ALL " + _RAW + " AND m.owner_key=?"


def blocks(db, model, width):
    cur = db.execute(_ALL, (model,))
    while rows := cur.fetchmany(BLOCK):
        if any(len(b) != width * 4 or dim not in (None, width) for _, b, dim in rows):
            raise ValueError("索引中的向量宽度与群库记录不匹配")
        mat = np.frombuffer(b"".join(r[1] for r in rows), dtype="<f4").reshape(len(rows), width)
        yield [r[0] for r in rows], mat


def _memory():
    """Use the effective Linux memory ceiling, including container limits."""
    try:
        info = dict(line.split()[:2] for line in Path("/proc/meminfo").read_text().splitlines())
        total, free = int(info["MemTotal:"]) * 1024, int(info["MemAvailable:"]) * 1024
    except (OSError, KeyError, ValueError):
        try:
            import psutil
            mem = psutil.virtual_memory()
            return mem.total, mem.available
        except (ImportError, OSError):
            return None
    for limit, usage in (("memory.max", "memory.current"),
                         ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")):
        try:
            cap = int((Path("/sys/fs/cgroup") / limit).read_text())
            used = int((Path("/sys/fs/cgroup") / usage).read_text())
        except (OSError, ValueError):
            continue
        total, free = min(total, cap), min(free, cap - used)
    return total, free


class VectorPool:
    """One budget per plugin instance, shared by all of its group stores."""
    def __init__(self, mib):
        self.mib = int(mib)
        if self.mib < -1:
            raise ValueError("向量缓存预算须为 -1、0 或正整数")
        self.entries = OrderedDict()
        self.lock = threading.Lock()

    def limit(self):
        mem = _memory()
        if mem is None:
            return max(0, self.mib) * 1024**2
        total, free = mem
        budget = total // 5 if self.mib == -1 else self.mib * 1024**2
        # Count resident blocks as reclaimable, but not allocations still in flight.
        resident = sum(v for k, v in self.entries.items() if not k.loading)
        return min(budget, max(0, free + resident - total // 4))


class _Uncacheable(Exception):
    pass


class _Index:
    def __init__(self, model, width):
        self.model, self.width = model, width
        self.version = None
        self.keys = []
        self.key_bytes = 0
        self.positions = {}
        self.arrays = []

    def put(self, key, row):
        # Account for Python keys, list/dict slots and positions in the block budget.
        if key in self.positions:
            raise _Uncacheable
        self.key_bytes += sys.getsizeof(key)
        pos = len(self.keys)
        b, i = divmod(pos, BLOCK)
        if b == len(self.arrays):
            self.arrays.append(np.empty((BLOCK, self.width), dtype="<f4"))
        self.arrays[b][i] = row
        self.positions[key] = pos
        self.keys.append(key)

    def remove(self, key):
        if key not in self.positions:
            return
        self.key_bytes -= sys.getsizeof(key)
        pos = self.positions.pop(key)
        last = self.keys.pop()
        if last != key:
            b, i = divmod(pos, BLOCK)
            self.arrays[b][i] = self.arrays[-1][len(self.keys) % BLOCK]
            self.keys[pos] = last
            self.positions[last] = pos
        if len(self.keys) % BLOCK == 0:
            self.arrays.pop()

    def refresh(self, db, changes, version):
        if self.version is None:
            for keys, mat in blocks(db, self.model, self.width):
                for k, row in zip(keys, mat):
                    self.put(k, row)
        else:
            for k in changes:
                self.remove(k)
                owner = k[10:] if k.startswith("E|message:") else None
                for key, blob, dim in db.execute(_ONE, (k, self.model, owner)):
                    if len(blob) != self.width * 4 or dim not in (None, self.width):
                        raise ValueError("索引中的向量宽度与群库记录不匹配")
                    self.put(key, np.frombuffer(blob, dtype="<f4"))
        self.version = version

    def metadata(self):
        return (self.key_bytes + sys.getsizeof(self.positions) + sys.getsizeof(self.keys)
                + len(self.positions) * sys.getsizeof(0) + sys.getsizeof(self.arrays)
                + sum(sys.getsizeof(a) - a.nbytes for a in self.arrays))

    def batches(self):
        for i, mat in enumerate(self.arrays):
            keys = self.keys[i * BLOCK:(i + 1) * BLOCK]
            yield keys, mat[:len(keys)]


class VectorCache:
    """One owner per open Store. A lease protects a reader from cross-group eviction."""

    def __init__(self, pool):
        self.pool = pool
        self.index = None
        self.busy = False
        self.loading = False
        self.closed = False

    def _drop(self):
        self.pool.entries.pop(self, None)
        self.index = None

    def close(self):
        with self.pool.lock:
            self.closed = True
            if not self.busy:
                self._drop()

    def _reserve(self, rows, width, metadata=0):
        cost = ((rows + BLOCK - 1) // BLOCK) * BLOCK * width * 4 + metadata
        with self.pool.lock:
            pool = self.pool.entries
            budget = self.pool.limit()
            old = pool.get(self, 0)
            required = cost if cost <= budget else 0
            used = sum(pool.values()) - old
            for other in list(pool):
                if used + required <= budget:
                    break
                if other is not self and not other.busy:
                    used -= pool[other]
                    other._drop()
            if used + cost > budget:
                return False
            self.loading = True
            pool[self] = cost
            pool.move_to_end(self)
            return True

    def _sync(self, db, model, width):
        version = db.execute("SELECT coalesce(max(seq),0) FROM mr_vector_delta").fetchone()[0]
        changes = set()
        if self.index is not None:
            last = self.index.version
            if (self.index.model, self.index.width) != (model, width) or version < last:
                self.index = None
            elif version != last:
                rows = db.execute("SELECT seq,id FROM mr_vector_delta WHERE seq>?", (last,)).fetchall()
                if len(rows) != version - last:
                    self.index = None
                else:
                    changes = {r[1] for r in rows}
        if self.index is None:
            with self.pool.lock:
                self._drop()
            count = db.execute("""SELECT (SELECT count(*) FROM network_vector) +
                (SELECT count(*) FROM memory_embeddings WHERE umo=(SELECT umo FROM network_scope)
                 AND model=? AND owner_type='message')""", (model,)).fetchone()[0]
        else:
            count = len(self.index.keys) + len(changes - self.index.positions.keys())
        metadata = self.index.metadata() if self.index else 0
        if not self._reserve(count, width, metadata):
            raise _Uncacheable
        if self.index is None:
            self.index = _Index(model, width)
        self.index.refresh(db, changes, version)
        if not self._reserve(len(self.index.keys), width, self.index.metadata()):
            raise _Uncacheable

    @contextmanager
    def read(self, db, model, width):
        snapshot = db.in_transaction and db.execute("PRAGMA query_only").fetchone()[0]
        with self.pool.lock:
            use = snapshot and not self.closed and not self.busy
            if use:
                self.busy = True
        if not use:
            yield blocks(db, model, width)
            return
        ready = False
        try:
            try:
                self._sync(db, model, width)
                ready = True
            except _Uncacheable:
                with self.pool.lock:
                    self._drop()
            self.loading = False
            yield self.index.batches() if ready else blocks(db, model, width)
        finally:
            with self.pool.lock:
                if not ready or self.closed:
                    self._drop()
                self.loading = False
                self.busy = False
