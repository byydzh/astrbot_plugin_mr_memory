"""Structural contracts, independent of the corpus and the names used during evaluation."""

import json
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


def test_night_budget_persists_and_counts_inspections(scope):
    for _ in range(8):
        assert writer.integration_available(scope, True)
    assert not writer.integration_available(scope, True)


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
async def test_split_inspect_and_complete_only_at_last_commit(scope):
    for i in range(1, 14):
        append(scope, i, text="topic " + str(i))
    answers = [
        {"items": [["episode", ["u0001"], str(i), [i], ["meaning"], []] for i in range(1, 14)]},
        {"inspect": ["r1"]},
        {"changes": [], "edges": [], "unresolved": ["not enough evidence"]},
        {"changes": [], "edges": []},
    ]
    agent = SimpleNamespace(
        max_output_tokens=4000,
        timeout_seconds=5,
        _model_turn=AsyncMock(
            side_effect=[
                SimpleNamespace(completion_text=json.dumps(item), usage={"output": 20}) for item in answers
            ]
        ),
    )
    plugin = SimpleNamespace(
        config=dict(embedding_enabled=True, distillation_max_messages=50, private_daily_token_budget=200000),
        agent=lambda *a, **kw: agent,
        embedder=SimpleNamespace(
            model_id="space",
            dimensions=2,
            texts=AsyncMock(side_effect=lambda rows: [[1.0, 0.0] for _ in rows]),
        ),
    )

    async def step():
        result = await writer.consolidate(plugin, scope, True)
        check_invariants(scope.db)
        return result

    assert (await step())["written_count"] == 13
    assert (await step())["unresolved"]
    assert scope.db.execute("select count(*) from network_l1_pending").fetchone()[0] == 1
    assert (
        scope.db.execute("select count(*) from message_processing where status='DISTILLED'").fetchone()[0]
        == 0
    )
    assert (await step())["status"] == "completed"
    assert (
        scope.db.execute("select count(*) from message_processing where status='DISTILLED'").fetchone()[0]
        == 13
    )
    assert scope.db.execute("select count(*) from batch where k like 'night-call-%'").fetchone()[0] == 3
    assert agent._model_turn.await_count == 4
    assert "查旧补充" in agent._model_turn.await_args_list[2].args[0][0]["content"]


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
        == 3
    )
    assert (
        db.execute(
            "select active from edge where src=? and dst=? and rel='anchor'", (current, episode)
        ).fetchone()[0]
        == 1
    )
    assert not db.execute("select 1 from edge where (src=? or dst=?) and active", (key, key)).fetchone()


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
    assert len([k for k in (s_one, s_two, s_three) if k in found]) >= 2

