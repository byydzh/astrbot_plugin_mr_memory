"""Project new evidence into a bounded tool response. State lives for one conversation."""
from datetime import datetime

from .base import packed
from .recall_view import prose, transcript


DIRECTORY = "图内主体对照[地址,当前群名片,已绑定的同人地址]"
ROUND_CHARS = 12000
CALLS_PER_ROUND = 2


class RecallEvidence:
    def __init__(self, packet, roster=(), recent_ids=()):
        self.previews = {(r["id"], r.get("revision", 1)) for r in packet["旧图入口"]}
        self.previews.update(recent_ids)
        self.directory = {r[0] for r in packet[DIRECTORY]} | {r[1] for r in roster}
        self.reads = set()
        self.images = set()

    def project(self, raw, offset, budget):
        """Commit only material actually delivered, in function-call order."""
        out = {}
        room = budget - 300
        deferred = 0

        def fits(value, key=""):
            nonlocal room, deferred
            size = len(packed(value)) + len(packed(key)) + 3
            if size > room:
                deferred += 1
                return False
            room -= size
            return True

        for key, value in raw.items():
            if key.startswith(("E|", "M|", "S|", "K|")):
                version = (key, value.get("revision", 1))
                if (*version, offset) in self.reads and "body" in value:
                    value = {"already_read": True}
                elif "body" in value:
                    body = value["body"]
                    page = body[offset:offset + min(3000, max(0, room - 600))]
                    value = {**value, "body": page}
                    while page and len(packed(value)) + len(packed(key)) + 48 > room:
                        page = page[:len(page) // 2]
                        value["body"] = page
                    if not page and offset < len(body):
                        deferred += 1
                        continue
                    if offset + len(page) < len(body):
                        value["next_read_offset"] = offset + len(page)
                if fits(value, key):
                    out[key] = value
                    if "body" in value and (value["body"] or "next_read_offset" not in value):
                        self.reads.add((*version, offset))
                        self.previews.add(version)
            elif key.startswith("walk:") or key in ("people", "semantic"):
                result = []
                for row in value:
                    version = (row["id"], row.get("revision", 1))
                    if version in self.previews:
                        row = ({k: v for k, v in row.items() if k != "preview"}
                               if key.startswith("walk:") else row["id"])
                    elif "preview" in row:
                        row = {**row, "preview": prose(row["preview"], 200)}
                    if fits(row):
                        result.append(row)
                        self.previews.add(version)
                out[key] = result
            elif key == "raw":
                matches = value["matches"]
                result = {"matches": matches if fits(matches) else {}}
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
        if deferred:
            out["deferred"] = deferred
        return out
