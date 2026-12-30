"""One read-only round while AstrBot is finishing the preceding reply."""

import asyncio
import time

from .base import packed


def watermark(store):
    db = store.db
    return (db.execute("SELECT coalesce(max(seq),0) FROM mr_vector_delta").fetchone()[0],
            db.execute("SELECT coalesce(max(id),0) FROM messages").fetchone()[0],
            (db.execute("SELECT graph_rev FROM network_scope").fetchone()[0],
             tuple(map(tuple, db.execute("SELECT a,b FROM identity ORDER BY a,b")))))


def still_visible(store, mark, seen=None):
    # Queue drafts depend on the evidence shown to the model. In particular,
    # coalescing another reply's generated/sent records does not edit this one.
    seq, high, identities = mark
    end, _, now = watermark(store)
    if now[1] != identities[1] or end < seq:
        return False
    if now[0] != identities[0] and (seen is None or end == seq):
        return False
    rows = store.db.execute("SELECT id FROM mr_vector_delta WHERE seq>?", (seq,)).fetchall()
    if len(rows) != end - seq:
        return False
    for key, in rows:
        if seen is not None and key not in seen:
            continue
        if not key.startswith("E|message:") or not key[10:].isdecimal():
            return False
        if int(key[10:]) <= high and not store.db.execute("""
            SELECT 1 FROM messages m JOIN node n ON n.id=? WHERE m.id=?
            AND m.revision_no=1 AND m.is_deleted=0 AND n.status='ACTIVE'
            AND NOT EXISTS (SELECT 1 FROM withdrawn WHERE id=n.id)
        """, (key, key[10:])).fetchone():
            return False
    return True


def fingerprint(agent, current, recent):
    view = {k: v for k, v in current['request_context'].items() if k not in ('time', 'sent')}
    return (agent.store, agent.provider, agent.embedder.model_id, agent.member_prefix, agent.member_accounts,
            current['id'], current['message_id'], current['sender_id'], current['question'],
            current['sent_at'], current['content'], view,
            [(r.get('id'), r.get('sender_id'), r.get('plain_text')) for r in recent])


class WaitingRecall:
    def __init__(self):
        self.resume = asyncio.get_running_loop().create_future()
        self.events = []
        self.context_offsets = set()
        self.started = False
        self.adopted = False
        self.task = None

    async def emit(self, phase, title, status="completed", **data):
        self.events.append((phase, title, status, data, time.time()))

    async def align(self, signature, mark, seen):
        from .recall import snapshot, visible_turn

        agent, current, recent = await self.resume
        if (signature != fingerprint(agent, current, recent)
                or not await snapshot(agent.store, still_visible, mark, seen)):
            return None
        self.adopted = True
        for phase, title, status, data, at in self.events:
            await agent._emit(phase, title, status, prefetched_at=at, **data)
        self.events.clear()
        count = current['main_context']['sections']['conversation']
        turns = [visible_turn(agent.request_context, i) for i in reversed(range(min(2, count)))]
        requested = {str(i) if not off else f"{i}@{off}": visible_turn(agent.request_context, i, off)
                     for i, off in sorted(self.context_offsets)}
        note = ("排队已结束。请用刚提交的前文核对本题指代，需要时继续查图。"
                "前文可能是其他人的话题，无关就略去。只交付本题有用的背景。"
                "按发言者区分本人原话、转述和机器人回答，不能用机器人回复证明群友说过某句话。"
                "保留跟本题有关的偏好和适用边界，避免把无关经历当成建议。"
                "为防串人，用名字或群内称呼代替‘他’‘她’。未检索到不等于从未发生。"
                + packed({"前台已有": current['main_context']['sections'],
                          "请求信息": current['request_context'], "最近前文": turns, "main_context": requested}))
        await agent._emit("input", "已核对锁后会话与预查依据", conversation=count)
        return agent, note
