"""Project new evidence into a bounded tool response. State lives for one conversation."""
from .base import packed


DIRECTORY = "图内主体对照[地址,当前群名片,已绑定的同人地址]"
ROUND_CHARS = 12000
CALLS_PER_ROUND = 2


class RecallEvidence:
    def __init__(self, packet):
        self.previews = {row["id"] for row in packet["旧图入口"]}
        self.openings = self.previews.copy()
        self.directory = {packed(row) for row in packet[DIRECTORY]}
        self.reads = set()
        self.exchanges = set()
        self.images = set()

    def project(self, raw, offset, budget):
        """Keep link endpoints and new full reads even when their previews appeared before."""
        out = {}
        room = budget - 220  # field names, truncation notice and JSON delimiters
        deferred = 0

        def fits(value, key=""):
            nonlocal room, deferred
            cost = len(packed(value)) + len(packed(key)) + 3
            if cost > room:
                deferred += 1
                return False
            room -= cost
            return True

        def rows(values, seen=None, identity=None, *, links=False):
            result = []
            for row in values:
                key = identity(row) if identity else None
                if seen is not None and key in seen:
                    # The association with this new query/subject still matters.
                    if isinstance(row, dict) and fits(row["id"]):
                        result.append(row["id"])
                    continue
                if links and row["id"] in self.previews:
                    row = {k: v for k, v in row.items() if k != "preview"}
                if fits(row):
                    result.append(row)
                    if seen is not None:
                        seen.add(key)
            return result

        for key, value in raw.items():
            if key.startswith(("E|", "M|", "S|", "K|")):
                if (key, offset) in self.reads:
                    if fits(value, key):
                        out[key] = {"already_read": True}
                    continue
                if "body" in value:
                    body = value["body"]
                    page = body[offset:offset + min(3000, max(0, room - 600))]
                    value = {**value, "body": page}
                    if offset + len(page) < len(body):
                        value["next_read_offset"] = offset + len(page)
                if fits(value, key):
                    out[key] = value
                    if "body" in value and (value["body"] or "next_read_offset" not in value):
                        self.reads.add((key, offset))
                        self.previews.add(key)
            elif key.startswith("walk:"):
                if fits([], key):
                    out[key] = rows(value, links=True)
            elif key == "raw":
                matches = value["matches"]
                out[key] = {"matches": matches if fits(matches) else {},
                            "exchange": rows(value["exchange"], self.exchanges, lambda r: r["id"])}
            elif key == "people":
                self.openings.update(self.previews)
                out[key] = rows(value, self.openings, lambda r: r["id"])
            elif key == "semantic":
                out[key] = rows(value, self.previews, lambda r: r["id"])
            elif key == DIRECTORY:
                out[key] = rows(value, self.directory, packed)
            elif fits(value, key):
                out[key] = value
        if deferred:
            out["deferred"] = deferred
        return out
