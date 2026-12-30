"""Project new evidence into a bounded tool response. State lives for one conversation."""
from datetime import datetime

from .base import packed
from .recall_view import prose, transcript


DIRECTORY = "图内主体对照[地址,当前群名片,已绑定的同人地址]"
ROUND_CHARS = 12000
PARALLEL_READS = 2


class RecallEvidence:
    def __init__(self, packet, roster=(), recent_ids=()):
        self.previews = {(r["id"], r.get("revision", 1)) for r in packet["旧图入口"]}
        self.previews.update(recent_ids)
        self.directory = {r[0] for r in packet[DIRECTORY]} | {r[1] for r in roster}
        self.reads = set()
        self.images = set()
        self.references = set()

    def addresses(self):
        return self.references | self.images | {k for k, _ in self.previews}

    def project(self, raw, offset, budget, *, page_offset=0):
        """Commit only material actually delivered, in function-call order."""
        out = {}
        room = budget - len(packed({"deferred": len(packed(raw))}))
        deferred = 0
        bodies = []
        cursors = dict(raw.get("next_offset", {}))
        # Do not let a large page consume the cursor that makes its tail reachable.
        possible = {k: page_offset + len(v) for k, v in raw.items()
                    if k.startswith("walk:") or k in ("people", "semantic")}
        if possible:
            room -= len(packed({"next_offset": possible | cursors})) + 1

        def fits(value, key=""):
            nonlocal room, deferred
            size = len(packed(value)) + len(packed(key)) + 3
            if size > room:
                deferred += 1
                return False
            room -= size
            return True

        for key, value in raw.items():
            if key == "next_offset":
                continue
            if key.startswith(("E|", "M|", "S|", "K|")):
                version = (key, value.get("revision", 1))
                if (*version, offset) in self.reads and "body" in value:
                    value = {"already_read": True}
                elif "body" in value:
                    body = value["body"]
                    value = {**value, "body": ""}
                    if offset < len(body):
                        value["next_read_offset"] = len(body)
                    if fits(value, key):
                        out[key] = value
                        bodies.append((key, version, body))
                    continue
                if fits(value, key):
                    out[key] = value
            elif key.startswith("walk:") or key in ("people", "semantic"):
                if not fits([], key):
                    cursors[key] = page_offset
                    continue
                result = []
                if key.startswith("walk:"):
                    self.references.add(key[5:])
                for row in value:
                    version = (row["id"], row.get("revision", 1))
                    if version in self.previews:
                        row = ({k: v for k, v in row.items() if k != "preview"}
                               if key.startswith("walk:") else row["id"])
                    elif "preview" in row:
                        row = {**row, "preview": prose(row["preview"], 220)}
                    if fits(row):
                        result.append(row)
                        self.previews.add(version)
                    else:
                        # Resume at the rank of the first unserved item. Already
                        # delivered peers in that rank will fold to references.
                        advance = len(result)
                        if key == "semantic":
                            region = version[0][0]
                            advance = sum(v["id"][0] == region for v in value[:advance])
                        cursors[key] = page_offset + advance
                        break
                out[key] = result
            elif key == "raw":
                matches = value["matches"]
                result = {"matches": matches if fits(matches) else {}}
                for keys in result["matches"].values():
                    self.references.update(keys)
                if value.get("next_offset") and fits(value["next_offset"]):
                    result["next_offset"] = value["next_offset"]
                messages, refs = [], []
                for r in value["exchange"]:
                    version = (r["id"], r.get("revision", 1))
                    if version in self.previews:
                        if fits(r["id"]):
                            refs.append(r["id"])
                        continue
                    row = dict(id=r["id"], sender_id=r["speaker"], sender_name=r["name"], role=r["role"],
                               sent_at=r["at"], sent_at_local=datetime.fromtimestamp(r["at"]).astimezone().isoformat(timespec="seconds"),
                               text=r["preview"])
                    if r["media"]:
                        row["media"] = r["media"]
                    if fits(row):
                        messages.append(row)
                        self.previews.add(version)
                result["exchange"] = transcript(messages)
                if refs:
                    result["refs"] = refs
                out[key] = result
            elif key == DIRECTORY:
                out[key] = []
                for row in value:
                    if row[0] not in self.directory and fits(row):
                        out[key].append(row)
                        self.directory.add(row[0])
            elif fits(value, key):
                out[key] = value
        if cursors:
            out["next_offset"] = cursors
        # Keep the paths and authors alongside long originals. Share the space
        # left by the actual metadata instead of clipping every read at a fixed length.
        bodies.sort(key=lambda entry: len(entry[2]))
        for index, (key, version, body) in enumerate(bodies):
            value = out[key]
            share = room // (len(bodies) - index)
            remaining = len(body) - offset
            if remaining <= 0:
                continue
            # Size the escaped JSON string, including quotes/newlines in the original.
            page = body[offset:offset + max(0, share)]
            if len(packed(page)) - 2 > share:
                lo, hi = 0, len(page)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if len(packed(page[:mid])) - 2 <= share:
                        lo = mid
                    else:
                        hi = mid - 1
                page = page[:lo]
            if not page:
                room += len(packed(out.pop(key))) + len(packed(key)) + 3
                deferred += 1
                continue
            value["body"] = page
            room -= len(packed(page)) - 2
            if len(page) == remaining:
                del value["next_read_offset"]
            else:
                value["next_read_offset"] = offset + len(page)
            self.reads.add((*version, offset))
            self.previews.add(version)
        if deferred:
            out["deferred"] = deferred
        return out
