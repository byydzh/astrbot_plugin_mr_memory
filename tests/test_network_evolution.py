"""Structural contracts, independent of the corpus and the names used during evaluation."""

import json
import time
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mr_memory.store import Store
from mr_memory.network import live, waiting, writer, vector_cache
from mr_memory.network.graph import prepare
from mr_memory.network.invariants import check_invariants
from mr_memory.network.storage import opened, upsert_vectors


@pytest.fixture
def scope(tmp_path):
    with closing(Store(tmp_path / "scope.db", "p:GroupMessage:g")) as s:
        s.bind_network_space("space", 2)
        vector_cache.install(s.db)
        yield s


def append(s, mid, role="USER", text="a", reply=None, event=None):
    msg = dict(
        platform_id="p",
        group_id="g",
        sender_id="u" if role == "USER" else "bot",
        sender_name="name",
        sent_at=100 + mid,
        message_id=str(mid),
        role=role,
        plain_text=text,
    )
    if reply:
        msg["reply_to"] = str(reply)
    if event:
        msg["content"] = [
            dict(type="response_to", message_id=str(reply)),
            dict(type="bot_event", event=event),
        ]
    return s.append_message(msg)


def apply(s, batch, changes, edges=(), **options):
    db = s.db
    net = opened(db)
    with net.db:
        old = {k for (k,) in db.execute("SELECT id FROM node")}
        result = net.apply(str(batch), batch, [], old, dict(changes=changes, edges=list(edges), **options))
        keys = [e["id"] for e in result["edits"]]
        upsert_vectors(db, keys, [[1, 0]] * len(keys))
    check_invariants(db)
    return keys


def test_revisions_release_support_and_reproject_while_history_is_readable(scope):
    s = scope
    db = s.db
    for i in (1, 2, 3):
        append(s, i)
    a, b, c = [f"E|message:{i}" for i in (1, 2, 3)]
    old = dict(id="+a", region="M", kind="event", subjects=["u0001"], basis=[a], text="v1")
    (k,) = apply(s, 1, [old])
    mark = waiting.watermark(s)
    with pytest.raises(ValueError):
        apply(s, 2, [dict(old, id=k, revision=9, text="wrong", basis=[b])])
    check_invariants(db)
    assert waiting.still_visible(s, mark)
    apply(
        s,
        2,
        [dict(old, id=k, revision=1, text="v2", basis=[b])],
        [dict(source=k, target=a, relation="corrects", basis=[b])],
    )
    assert not waiting.still_visible(s, mark)
    assert not waiting.still_visible(s, mark, {k})
    assert waiting.still_visible(s, mark, {c})
    assert not db.execute("SELECT 1 FROM edge WHERE src=? AND dst=? AND rel='source'", (k, a)).fetchone()
    with db:
        prepare(db)
    assert tuple(db.execute("SELECT bin,active FROM edge WHERE rel='corrects'").fetchone()) == ("negative", 1)
    (new,) = apply(
        s, 3, [dict(old, basis=[c])], [dict(source="+a", target=k, relation="supersedes", basis=[c])]
    )
    assert opened(db).read(k)["status"] == "HISTORICAL"
    assert [k, b, "source"] in opened(db).read(k)["historical_links"]
    assert not db.execute("SELECT 1 FROM edge WHERE active AND (src=? OR dst=?)", (k, k)).fetchone()
    assert db.execute("SELECT 1 FROM edge WHERE active AND src=?", (new,)).fetchone()
    assert not db.execute("SELECT 1 FROM edge_support WHERE owner=?", (k,)).fetchone()
    with db:
        live.invalidate(s, [3])
    check_invariants(db)
    assert not opened(db).read(new)


def test_interaction_pair_is_symmetric_and_not_a_kind(scope):
    append(scope, 1)
    first = dict(
        id="+1", region="S", kind="understanding", basis=["E|message:1"], subjects=["a", "b"], text="shared"
    )
    k, *_ = apply(
        scope, 1, [first, dict(first, id="+2", subjects=["a"]), dict(first, id="+3", subjects=["b"])]
    )
    for a, b in (("a", "b"), ("b", "a")):
        assert opened(scope.db).openings([a], per_actor=1, targets=[b])[0]["id"] == k


@pytest.mark.parametrize("reverse", [False, True])
def test_delivery_identity_and_reflection(scope, reverse):
    from mr_memory.network.reflection import trace_rows

    s = scope
    append(s, 1)
    rid = s.record_run("foreground", 101, dict(request_id="1"))
    s.append_run_step(rid, 1, 102, "graph", "completed", "", dict(addresses=["S|one"], paths=[]))
    s.append_run_step(rid, 2, 102, "tool", "completed", "", dict(result={"read": {"id": "M|two"}}))
    s.append_run_step(rid, 3, 102, "inject", "completed", "", dict(text="context"))
    events = [("SYSTEM", "generated"), ("BOT", "sent")]
    if reverse:
        events.reverse()
    for i, (role, event) in enumerate(events, 2):
        append(s, i, role, "same", 1, event)
    append(s, 4, text="feedback")
    append(s, 5, "SYSTEM", "same", 4, "generated")
    append(s, 6, "BOT", "other", 4, "sent")
    assert s.db.execute("SELECT count(*) FROM messages").fetchone()[0] == 6
    assert s.db.execute("SELECT count(*) FROM node WHERE region='E'").fetchone()[0] == 5
    assert (
        s.db.execute("SELECT count(*) FROM message_relations WHERE relation='SAME_DELIVERY'").fetchone()[0]
        == 1
    )
    trace = trace_rows(s, {"E|message:1": {"at": 101}, "E|message:4": {"at": 104}}, 4)[rid]
    assert trace["read"] == ["M|two"] and trace["hits"] == ["S|one"] and trace["handoff"] == "context"
    assert trace["answer"][0][1] == "same" and trace["feedback"][0][-1] == "feedback"
    check_invariants(s.db)


def test_delayed_reply_reaches_the_actual_answer_instead_of_the_latest_three_messages(scope):
    from mr_memory.network.reflection import trace_rows

    append(scope, 1)
    rid = scope.record_run("foreground", 101, dict(request_id="1"))
    append(scope, 2, "BOT", "answer", 1, "sent")
    for mid in range(3, 8):
        append(scope, mid, text="talk")
    append(scope, 8, "BOT", "different answer", 7, "sent")
    last = append(scope, 100000, text="correction", reply=2)["id"]
    rows = {f"E|message:{mid}": {"at": 100 + mid} for mid in range(1, 9)}
    follow = trace_rows(scope, rows, last)[rid]["feedback"]
    assert [r[0] for r in follow] == [3, 4, 5, 6, 7]
    evidence = trace_rows(scope, {f"E|message:{last}": {"at": 100100}}, last)
    assert evidence[rid]["feedback"][-1][-1] == "correction"


def nightly(answers, *, batch=500, budget=500000):
    async def turn(*args, **kwargs):
        value = next(script)
        if callable(value):
            value = value()
        if isinstance(value, SimpleNamespace):
            return value
        return SimpleNamespace(completion_text=json.dumps(value), usage={"input_other": 100, "output": 20})

    script = iter(answers)
    agent = SimpleNamespace(max_output_tokens=4000, timeout_seconds=5, _model_turn=AsyncMock(side_effect=turn))
    return SimpleNamespace(
        config=dict(embedding_enabled=True, distillation_max_messages=batch, private_daily_token_budget=budget),
        agent=lambda *a, **kw: agent,
        embedder=SimpleNamespace(
            model_id="space", dimensions=2, texts=AsyncMock(side_effect=lambda rows: [[1., 0.] for _ in rows]),
            query=AsyncMock(return_value=[1., 0.]),
        ),
    )


def test_two_bridges_release_one_at_a_time(scope):
    append(scope, 1)
    append(scope, 2)
    old = dict(id="+a", region="M", kind="episode", subjects=["u0001"], text="one", basis=["E|message:1"])
    (first,) = apply(scope, 100, [old])
    (second,) = apply(scope, 4000000, [dict(old, basis=["E|message:2"])])
    bridge = dict(old, kind="bridge", basis=[first, second])
    a, b = apply(scope, 4000001, [bridge, dict(bridge, id="+b")], incoming_l1=[second])

    def count():
        return scope.db.execute("select count(*) from edge_support where rel='bridge'").fetchone()[0]

    assert count() == 2
    apply(scope, 4000002, [dict(bridge, id=a, revision=1, status="RETRACTED")])
    assert count() == 1
    assert scope.db.execute("SELECT count(*) FROM edge WHERE rel='bridge'").fetchone()[0] == 1
    apply(scope, 4000003, [dict(bridge, id=b, revision=1, status="RETRACTED")])
    assert count() == 0
    assert scope.db.execute("SELECT count(*) FROM edge WHERE rel='bridge'").fetchone()[0] == 0


@pytest.mark.asyncio
async def test_night_resumes_old_tickets_and_settles_each_extraction(scope):
    db = scope.db
    for i in range(1, 638):
        append(scope, i, text="topic " + str(i))
    assert len(scope.recent(637)) == 637
    assert len(scope.context(message_id=637, before=120)) == 121
    prefix = time.strftime("night-call-%Y%m%d-")
    with db:
        db.executemany("INSERT INTO batch VALUES(?,0,'{}')", [(prefix + str(i),) for i in range(1, 9)])

    def items(n):
        return {"items": [["episode", ["u0001"], str(i) + "文" * 1400, [i], ["x", "y", "z"], []]
                          for i in range(1, n + 1)]}

    def live_reply():
        append(scope, 638, "SYSTEM", "same", 1, "generated")
        append(scope, 639, "BOT", "same", 1, "sent")
        return {"changes": [dict(id="+a", region="S", kind="understanding", subjects=["u0001"],
                                 text="initial", basis=["m1", "m18"])], "edges": [], "unresolved": ["unclear"]}

    requested = [f"r{i}" for i in range(1, 19)] + [f"m{i}" for i in range(1, 6)]
    plugin = nightly([items(18), items(7), {"inspect": [*requested, "r1"]},
                      {"inspect": ["m6"]}, live_reply, {"changes": [], "edges": []}])

    async def step():
        result = await writer.consolidate(plugin, scope, True)
        check_invariants(db)
        return result

    assert (await step())["written_count"] == 18
    assert (await step())["written_count"] == 7
    assert db.execute("SELECT count(*) FROM network_l1_pending").fetchone()[0] == 25
    assert (await step())["unresolved"] == ["unclear"]
    assert db.execute("SELECT count(*) FROM network_consumed").fetchone()[0] == 500
    assert db.execute("SELECT count(*) FROM network_l1_pending").fetchone()[0] == 7
    assert (await step())["status"] == "completed"
    assert db.execute("SELECT count(*) FROM message_processing WHERE status='DISTILLED'").fetchone()[0] == 637
    assert db.execute("SELECT count(*) FROM network_work").fetchone()[0] == 0
    assert db.execute("SELECT count(*) FROM batch WHERE k LIKE 'night-call-%'").fetchone()[0] == 8
    calls = plugin.agent()._model_turn.await_args_list
    assert len(calls) == 6
    inspected = json.loads(calls[4].args[0][0]["content"])
    assert inspected["查旧补充"] == [*requested, "m6"]
    assert db.execute("SELECT body FROM node WHERE region='S' AND status='ACTIVE'").fetchone()[0] == "initial"
    assert scope.usage_total("background") == 720
    assert scope.pending_status()["count"] == 2


@pytest.mark.asyncio
async def test_budget_and_changed_evidence_leave_real_work_pending(scope):
    append(scope, 1)
    def edit():
        append(scope, 1, text="edited")
        return {"changes": [], "edges": []}

    plugin = nightly([{"items": [["episode", ["u0001"], "first", [1]]]}, edit,
                      {"items": [["episode", ["u0001"], "edited", [1]]]}, {"changes": [], "edges": []}], budget=1)
    assert (await writer.consolidate(plugin, scope, True))["status"] == "budget_exhausted"
    plugin.agent()._model_turn.assert_not_called()
    plugin.config["private_daily_token_budget"] = 5000
    assert (await writer.consolidate(plugin, scope, True))["written_count"] == 1
    assert 0 < plugin.agent()._model_turn.await_args.kwargs["max_output_tokens"] < 4000
    plugin.config["private_daily_token_budget"] = 0
    with pytest.raises(writer.StaleMaterial):
        await writer.consolidate(plugin, scope, True)
    assert not scope.db.execute("SELECT 1 FROM network_consumed").fetchone()
    assert scope.db.execute("SELECT status FROM message_processing").fetchone()[0] == "PENDING"
    await writer.consolidate(plugin, scope, True)
    await writer.consolidate(plugin, scope, True)
    assert not scope.db.execute("SELECT 1 FROM network_l1_pending").fetchone()
    assert not scope.pending_status()["count"]
    check_invariants(scope.db)


@pytest.mark.asyncio
async def test_night_splits_only_to_fit_group_allowance_and_settles_last_part(scope):
    append(scope, 1)
    long = "话" * 1500
    plugin = nightly([{"items": [["episode", ["u0001"], long + suffix, [1]] for suffix in "ab"]},
                      {"changes": [], "edges": []}, {"changes": [], "edges": []}], budget=11000)
    await writer.consolidate(plugin, scope, True)
    await writer.consolidate(plugin, scope, True)
    assert scope.db.execute("SELECT count(*) FROM network_l1_pending").fetchone()[0] == 1
    assert not scope.db.execute("SELECT 1 FROM network_consumed").fetchone()
    assert (await writer.consolidate(plugin, scope, True))["status"] == "completed"
    assert scope.db.execute("SELECT count(*) FROM network_consumed").fetchone()[0] == 1
    check_invariants(scope.db)


@pytest.mark.asyncio
async def test_night_does_not_repay_for_a_generation_when_encoding_fails(scope):
    append(scope, 1)
    plugin = nightly([{"items": [["event", ["u0001"], "one", [1]]]}])
    plugin.embedder.texts.side_effect = ValueError("not a vector")
    with pytest.raises(RuntimeError, match="向量编码失败"):
        await writer.consolidate(plugin, scope, True)
    assert plugin.agent()._model_turn.await_count == 1
    assert scope.pending_status()["count"] == 1


@pytest.mark.asyncio
async def test_bad_packet_cannot_block_another_extraction_or_burn_repeated_repair(scope):
    append(scope, 1)
    broken = {"changes": [{"id": "bogus", "basis": []}], "edges": []}
    plugin = nightly([{"items": [["event", ["u0001"], "event", [1]]]}, broken, broken,
                      {"items": [["event", ["u0001"], "new", [1]]]}, {"changes": [], "edges": []},
                      {"changes": [], "edges": []}], budget=0)
    await writer.consolidate(plugin, scope, True)
    with pytest.raises(ValueError, match="unknown address"):
        await writer.consolidate(plugin, scope, True)
    plugin.config.update(learning_window_enabled=False, background_interval_seconds=60)
    delayed = await writer.consolidate(plugin, scope, False)
    assert delayed["status"] == "error" and delayed["next_start"] > time.time()
    assert plugin.agent()._model_turn.await_count == 3
    append(scope, 2)
    assert (await writer.consolidate(plugin, scope, False))["phase"] == "extract"
    assert (await writer.consolidate(plugin, scope, False))["phase"] == "integration"
    assert dict(scope.db.execute("SELECT message_id,status FROM message_processing")) == {1: "FAILED", 2: "DISTILLED"}
    await writer.consolidate(plugin, scope, True)
    assert not scope.pending_status()["count"]
    check_invariants(scope.db)


@pytest.mark.asyncio
async def test_window_excludes_messages_sent_after_window_start(scope, monkeypatch):
    append(scope, 1)  # sent_at = 101 (before window_start = 102)
    append(scope, 2)  # sent_at = 102 (at/after window_start)
    broken = {"changes": [{"id": "bogus", "basis": []}], "edges": []}
    plugin = nightly([
        {"items": [["event", ["u0001"], "before window", [1]]]},
        broken,
        broken,
        {"changes": [], "edges": []},
        {"items": [["event", ["u0001"], "during window", [1, 2]]]},
        {"changes": [], "edges": []},
    ], budget=0)
    plugin.config.update(
        learning_window_enabled=True,
        auto_distillation_min_pending=1,
        maintenance_interval_seconds=0,
        background_interval_seconds=60,
    )
    monkeypatch.setattr(writer, "work_window", lambda _cfg: {"open": True, "window_start": 102})
    assert (await writer.consolidate(plugin, scope, False))["phase"] == "extract"
    with pytest.raises(ValueError, match="unknown address"):
        await writer.consolidate(plugin, scope, False)
    # Even while batch 1 is FAILED, messages arriving at/after window_start stay untouched.
    append(scope, 3)  # sent_at = 103
    delayed = await writer.consolidate(plugin, scope, False)
    assert delayed["status"] == "error"
    assert dict(scope.db.execute("SELECT message_id,status FROM message_processing")) == {
        1: "FAILED",
        2: "PENDING",
        3: "PENDING",
    }
    # After batch 1's retry backoff passes, it settles without pulling in window messages.
    scope.db.execute("UPDATE message_processing SET updated_at=datetime('now','-120 seconds') WHERE message_id=1")
    scope.db.commit()
    assert (await writer.consolidate(plugin, scope, False))["phase"] == "integration"
    assert (await writer.consolidate(plugin, scope, False))["status"] == "idle"
    assert dict(scope.db.execute("SELECT message_id,status FROM message_processing")) == {
        1: "DISTILLED",
        2: "PENDING",
        3: "PENDING",
    }
    # Manual force still consolidates them immediately.
    assert (await writer.consolidate(plugin, scope, True))["phase"] == "extract"
    assert (await writer.consolidate(plugin, scope, True))["phase"] == "integration"
    assert not scope.pending_status()["count"]
    check_invariants(scope.db)


@pytest.mark.asyncio
async def test_actual_output_truncation_grows_within_configured_room(scope):
    append(scope, 1)
    cutoff = SimpleNamespace(completion_text='{"items":[', usage={"output": 3000},
                             raw_completion={"stop_reason": "max_tokens"})
    plugin = nightly([cutoff, {"items": [["event", ["u0001"], "ok", [1]]]}])
    plugin.agent().max_output_tokens = 50000
    result = await writer.consolidate(plugin, scope, True)
    assert result["written_count"] == 1
    calls = plugin.agent()._model_turn.await_args_list
    assert calls[0].kwargs["max_output_tokens"] < calls[1].kwargs["max_output_tokens"] <= 50000
    assert scope.usage_total("background") == 3120


def test_source_fanout_does_not_isolate_successor(scope):
    for mid in range(1, 8):
        append(scope, mid)
    l1 = dict(
        id="+e",
        region="M",
        kind="event",
        subjects=["u0001"],
        text="event",
        basis=[f"E|message:{i}" for i in range(1, 8)],
    )
    (episode,) = apply(scope, 1, [l1])
    old = dict(id="+k", region="K", kind="scope", subjects=["u0001"], text="old", basis=[episode])
    (key,) = apply(scope, 2, [old])
    (current,) = apply(
        scope,
        3,
        [dict(old, text="current")],
        [dict(source="+k", target=key, relation="supersedes", basis=[episode])],
    )
    db = scope.db
    assert db.execute("select count(*) from edge where src=? and rel='source'", (episode,)).fetchone()[0] == 7
    assert (
        db.execute(
            "select count(*) from edge where src=? and rel='source' and active", (episode,)
        ).fetchone()[0]
        == 7
    )
    assert (
        db.execute(
            "select active from edge where src=? and dst=? and rel='anchor'", (current, episode)
        ).fetchone()[0]
        == 1
    )
    assert not db.execute("select 1 from edge where (src=? or dst=?) and active", (key, key)).fetchone()


def test_url_paths_are_not_mentions(scope):
    from mr_memory.network.recall import actors
    append(scope, 1)
    current = {"plain_text": "https://example.org/name"}
    assert actors(scope, current, [])[0] == []
    current["plain_text"] += "，name 在吗"
    assert actors(scope, current, [])[0] == ["u0001"]


def test_explicit_people_and_semantic_queries_reach_older_interpretations(scope):
    from mr_memory.network.recall import lookup
    append(scope, 1)
    keys = apply(scope, 1, [dict(id=f"+{i}", region="S", kind="understanding", subjects=["u0001"],
                                 basis=["E|message:1"], text=str(i)) for i in range(6)])
    request = {"people": ["u0001"]}
    front = lookup(scope, request, [[1., 0.]], "space")
    assert front["next_offset"] == {"people": 4, "semantic": 4}
    rest = lookup(scope, dict(request, offset=4), [[1., 0.]], "space")
    for field in ("people", "semantic"):
        assert {r["id"] for r in front[field] + rest[field]} == set(keys)


def test_integration_candidates_surface_multiple_subject_s_fragments(scope):
    from mr_memory.network.integration import candidates

    append(scope, 1)
    s_pair, s_one, s_two, s_three = apply(
        scope,
        1,
        [
            dict(id="+p", region="S", kind="relationship", subjects=["u0001", "u0002"], basis=["E|message:1"], text="pair"),
            dict(id="+1", region="S", kind="understanding", subjects=["u0001"], basis=["E|message:1"], text="solo 1"),
            dict(id="+2", region="S", kind="understanding", subjects=["u0001"], basis=["E|message:1"], text="solo 2"),
            dict(id="+3", region="S", kind="understanding", subjects=["u0001"], basis=["E|message:1"], text="solo 3"),
        ],
    )
    op = dict(
        id="M|delta:live:1",
        subjects=["u0001", "u0002"],
        runs=[],
        replies=[],
        cohort="delta:integrate-1-",
    )
    found = candidates(scope.db, [op], [[[1.0, 0.0]]], {})[op["id"]]
    assert s_pair in found
    assert set(found) == {s_pair, s_one, s_two, s_three}



def test_old_projection_reopens_all_supported_paths_once(scope):
    from mr_memory.network.support import migrate
    from mr_memory.network.recall import lookup

    append(scope, 1)
    rows = [dict(id=f"+{i}", region="S", kind="preference", subjects=["u0001"],
                 basis=["E|message:1"], text=str(i)) for i in range(15)]
    keys = apply(scope, 1, rows, [dict(source=r["id"], target="E|message:1", relation="corrects")
                                  for r in rows])
    db = scope.db
    db.execute("INSERT OR IGNORE INTO batch VALUES('support-v1',0,'{}')")
    db.execute("DELETE FROM batch WHERE k='routing-v2'")
    db.execute("UPDATE edge SET active=0 WHERE rel='corrects'")
    migrate(db)
    rev = db.execute("SELECT graph_rev FROM network_scope").fetchone()[0]
    migrate(db)
    assert db.execute("SELECT graph_rev FROM network_scope").fetchone()[0] == rev
    check_invariants(db)
    hits = lookup(scope, {"walk": ["E|message:1"], "limit": len(keys)}, [], "space")
    assert {v["id"] for v in hits["walk:E|message:1"] if v["active"] and v["bin"] == "negative"} == set(keys)
    assert not db.execute("SELECT 1 FROM edge WHERE bin='source_only' AND active").fetchone()


def test_daily_shared_sources_and_revised_bridges(scope):
    for i in (1, 2, 3, 4):
        append(scope, i)
    db = scope.db
    db.execute("UPDATE node SET at=200000 WHERE id='E|message:4'")
    rows = [dict(id=f"+{i}", region="M", kind="episode", subjects=["u0001"],
                 basis=["E|message:1", f"E|message:{i}"], text=str(i)) for i in (2, 3, 4)]
    a, b, c = apply(scope, 1, rows, vectors=[[1., 0.]] * 3)
    assert {r[0] for r in db.execute("SELECT dst FROM edge WHERE src=? AND rel='local' AND active", (c,))} == {a, b}
    bridge = dict(rows[0], kind="bridge", basis=[a, b])
    k, = apply(scope, 2, [bridge])
    apply(scope, 3, [dict(bridge, id=k, revision=1)], incoming_l1=[])
    assert tuple(db.execute("SELECT bin,active FROM edge WHERE rel='bridge'").fetchone()) == ("inside", 1)
    # A night after an upgrade also repairs already stored links with no re-encoding.
    from mr_memory.network.support import migrate, remove
    remove(db, [(c, a, "local"), (c, b, "local")], set())
    db.execute("INSERT OR IGNORE INTO batch VALUES('support-v1',0,'{}')")
    db.execute("DELETE FROM batch WHERE k='routing-v2'")
    migrate(db)
    check_invariants(db)
    assert {r[0] for r in db.execute("SELECT dst FROM edge WHERE src=? AND rel='local' AND active", (c,))} == {a, b}
    apply(scope, 4, [dict(rows[-1], id=c, revision=1, basis=["E|message:4"])], vectors=[[1., 0.]])
    assert not db.execute("SELECT 1 FROM edge WHERE src=? AND rel='local'", (c,)).fetchone()


def test_independent_cues_and_feedback_survive_a_stronger_hit(scope):
    from mr_memory.network.integration import candidates, packet, nearest_old

    append(scope, 1)
    keys = apply(scope, 1, [dict(id=f"+{i}", region="K", kind="content", subjects=[],
                                 basis=["E|message:1"], text=str(i)) for i in range(6)])
    upsert_vectors(scope.db, keys, [[1., 0.], [.99, 0.], [.98, 0.], [0., .85], [-1., 0.], [0., -1.]])
    trace = {3: dict(read=[keys[4]], hits=[keys[5]], handoff="a", answer=[], feedback=[])}
    op = dict(id="M|delta:pending:1", kind="episode", revision=1, text="t", basis=["E|message:1"],
              subjects=[], runs=[3], replies=[], cohort="delta:integrate-1-")
    result = candidates(scope.db, [op], [[[1., 0.], [0., 1.]]], trace)
    assert {keys[0], *keys[3:]} <= set(result[op["id"]])
    data, ids = packet(scope.db, [op], result, trace)
    assert {ids[k] for k in next(v for k,v in data.items() if k.startswith("反思"))[3][-1]} == set(keys[4:])
    assert set(nearest_old(scope, [1., 0.], set(keys[:3]))) == {keys[3], keys[5]}



def test_walk_has_no_beam_or_hop_ceiling_and_keeps_polarity(scope):
    from mr_memory.network.recall import entrance
    append(scope, 1)
    rows = [dict(id=f"+{i}", region="S", kind="understanding", subjects=["u0001"],
                 basis=["E|message:1"], text=str(i)) for i in range(8)]
    links = [dict(source=a["id"], target=b["id"], relation="corrects" if not i else "related")
             for i, (a, b) in enumerate(zip(rows, rows[1:]))]
    keys = apply(scope, 1, rows, links)
    entries, paths = entrance(opened(scope.db), [[keys[0]]], {}, {}, set(), 0)
    assert [v["id"] for v in entries] == keys
    assert paths[0][-1] == "negative"
    assert [p[0] for p in paths] == list(range(1, len(keys)))


def test_out_of_order_chat_across_a_gap_keeps_exact_adjacency(scope):
    from mr_memory.network.raw_recall import literal_exchange
    for mid in (1, 6000, 2000):
        append(scope, mid, text="line" + str(mid))
    db = scope.db
    assert {tuple(r) for r in db.execute("SELECT src,dst FROM edge WHERE rel='adjacent' AND active")} == {
        ("E|message:2", "E|message:3"), ("E|message:3", "E|message:1")}
    result = literal_exchange(opened(db), scope.umo, ["line2000"], [], (7000, 0))
    assert [v["id"] for v in result["exchange"]] == ["E|message:1", "E|message:3", "E|message:2"]

