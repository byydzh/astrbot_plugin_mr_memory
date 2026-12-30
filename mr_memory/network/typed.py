"""Project model-confirmed anchors using the same physical views as the batch graph."""

from datetime import timedelta
from itertools import groupby

import numpy as np

from .graph import Graph, L1
from .storage import upsert_vectors
from .support import remove


class AlignedGraph(Graph):
    def _link(self, a, b, rel, at, direct, negative=False):
        if rel == "formed_from" and direct and not a.startswith("E|"):
            left = self.read(a)
            right = self.read(b)
            if not left or not right:
                raise ValueError("Missing evidence endpoint")
            region = left["region"]
            same = region == right["region"]
            if left["kind"] not in L1:
                if right["region"] == "E":
                    rel = "backed_by" if region == "S" else "witness"
                elif region in ("M", "K") and (same or right["kind"] in L1):
                    rel = "anchor" if right["kind"] in L1 else "inherits"
                    direct = False
                elif region == "S":
                    rel = "backed_by" if right["kind"] in L1 else "interprets"
                    direct = False
        super()._link(a, b, rel, at, direct, negative)

    def project_local(self, keys, at):
        """Use a rolling day for chronological neighbours. Common sources have no age limit."""
        db = self.db
        day = int(timedelta(days=1).total_seconds())
        affected = set()
        for key in keys:
            n = self.read(key)
            if n["kind"] not in L1:
                continue
            old = db.execute("SELECT at FROM network_l1_clock WHERE id=?", (key,)).fetchone()
            stamp = db.execute("""SELECT max(n.at) FROM edge e JOIN node n ON n.id=e.dst
                WHERE e.src=? AND e.rel='source' AND n.status='ACTIVE'""", (key,)).fetchone()[0]
            if stamp is not None:
                db.execute("INSERT OR REPLACE INTO network_l1_clock VALUES(?,?)", (key, stamp))
            for t in {stamp, old[0] if old else None} - {None}:
                affected.update(r[0] for r in db.execute(
                    "SELECT id FROM network_l1_clock WHERE at BETWEEN ? AND ?", (t, t + day)))
            # Changed evidence also affects later, distant co-witnesses and former neighbours.
            affected.update(r[0] for r in db.execute("""
                SELECT b.src FROM edge a JOIN edge b ON a.dst=b.dst
                  WHERE a.src=? AND a.rel='source' AND b.rel='source'
                UNION SELECT src FROM edge WHERE dst=? AND rel='local'""", (key, key)))

        for a in sorted(affected):
            row = db.execute("""SELECT c.at,v.vector FROM network_l1_clock c JOIN node n ON n.id=c.id
                JOIN network_vector v ON n.id=v.id AND n.revision=v.revision
                WHERE c.id=? AND n.status IN ('ACTIVE','CONFLICTED')""", (a,)).fetchone()
            if not row:
                continue
            stamp, vec = row
            selected = dict(db.execute("""SELECT b.src,count(*) FROM edge a JOIN edge b ON b.dst=a.dst
                JOIN network_l1_clock c ON c.id=b.src JOIN node n ON n.id=c.id
                WHERE a.src=? AND a.rel='source' AND b.rel='source' AND (c.at,c.id)<(?,?)
                  AND n.status IN ('ACTIVE','CONFLICTED') GROUP BY b.src""", (a, stamp, a)))
            prev = db.execute("""SELECT c.id,c.at,v.vector FROM network_l1_clock c JOIN node n ON n.id=c.id
                JOIN network_vector v ON n.id=v.id AND n.revision=v.revision
                WHERE c.at>=? AND c.at<? AND n.status IN ('ACTIVE','CONFLICTED')
                ORDER BY c.at DESC""", (stamp - day, stamp))
            q = np.frombuffer(vec, dtype="<f4")
            # Keep the time/similarity frontier: a farther neighbour must add
            # semantic proximity. Equal timestamps compete together, never by ID.
            best = -float("inf")
            for _, group in groupby(prev, key=lambda r: r[1]):
                scores = {b: float(q @ np.frombuffer(v, dtype="<f4")) for b, _, v in group}
                peak = max(scores.values())
                if peak > best:
                    for b, score in scores.items():
                        if score == peak:
                            selected.setdefault(b, 0)
                    best = peak
            old_links = {r[0] for r in db.execute("SELECT dst FROM edge WHERE src=? AND rel='local'", (a,))}
            remove(db, [(a, b, "local") for b in old_links - selected.keys()], self.touched)
            for b, shared in selected.items():
                self._link(a, b, "local", at, bool(shared))
                db.execute("""UPDATE edge SET strength=?,direct=? WHERE src=? AND dst=? AND rel='local'""",
                           (shared, int(bool(shared)), a, b))

    def project_claims(self, rec, ops, lookup, at):
        self.db.execute(
            "create table if not exists derived_shortcut(via text,src text,dst text,preexisting integer,primary key(via,src,dst)) without rowid"
        )
        if "vectors" in ops:
            upsert_vectors(self.db, lookup.values(), ops["vectors"])
            self.project_local([*lookup.values(), *rec["retired"]], at)
        projected = []
        for model in ops["changes"]:
            key = lookup[model["id"]]
            node = self.read(key)
            if node["status"] not in ("ACTIVE", "CONFLICTED") or node["region"] not in ("M", "K") or node["kind"] in L1:
                continue
            basis = [lookup.get(x, x) for x in model["basis"]]
            anchors = set()
            parents = []
            for x in basis:
                r = self.read(x)
                if r["kind"] in L1:
                    anchors.add(x)
                elif r["region"] == node["region"]:
                    parents.append(x)
            inherited = {
                z[0]
                for p in parents
                for z in self.db.execute(
                    "select dst from edge where src=? and rel in ('anchor','inherited_anchor')", (p,)
                )
            }
            for x in sorted(inherited - anchors):
                self._link(key, x, "inherited_anchor", at, False)
            if node["region"] == "K":
                for x in sorted(anchors | inherited):
                    for (raw,) in self.db.execute(
                        "select dst from edge where src=? and rel='source' order by dst", (x,)
                    ).fetchall():
                        self._link(key, raw, "witness", at, False)
            if node["kind"] != "bridge" or node["region"] != "M" or node["status"] != "ACTIVE":
                continue
            # Revisions keep their shortcuts even when neither anchor arrived tonight.
            # Link consecutive anchors rather than materialising a clique.
            def stamp(x):
                row = self.db.execute("SELECT at FROM network_l1_clock WHERE id=?", (x,)).fetchone()
                return row[0] if row else self.read(x)["at"]

            ordered = sorted(anchors, key=lambda x: (stamp(x), x))
            for b, a in zip(ordered, ordered[1:]):
                prior = self.db.execute("""SELECT 1 FROM edge_support WHERE src=? AND dst=? AND rel='bridge'
                         AND owner=?""", (a, b, a)).fetchone()
                self.db.execute("INSERT INTO derived_shortcut VALUES(?,?,?,?)", (key, a, b, int(bool(prior))))
                self._owner = key
                try:
                    self._link(a, b, "bridge", at, False)
                finally:
                    self._owner = None
                projected.append([key, a, b, "support"])
        rec["bridge_shortcuts"] = projected
