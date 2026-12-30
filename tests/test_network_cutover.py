import asyncio
import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from mr_memory.store import Store
from mr_memory import manual_messages as manual
from mr_memory.network import writer, recall
from mr_memory.network.storage import SCHEMA
from mr_memory.network.storage import opened
from mr_memory.network.projection import full
from mr_memory.network.raw_recall import current_pictures, original_image
from tests import seed_legacy_scope


def test_repeated_explore_closes_and_replies_to_every_parallel_call(monkeypatch, tmp_path):
    packet = {"旧图入口": [], "人物候选": [], "路径": [], recall.DIRECTORY: []}
    monkeypatch.setattr(recall, "tools", lambda vision: object())
    scans = []
    started = asyncio.Event()
    async def snapshot(store, fn, *args):
        if fn is recall.locate:
            return packet
        scans.append(args[0])
        if args[0].get("read"):
            await asyncio.wait_for(started.wait(), 1)
        if args[0].get("queries"):
            started.set()
        return {}
    monkeypatch.setattr(recall, "snapshot", snapshot)
    def response(n):
        return SimpleNamespace(completion_text="" if n < 3 else "依据已交付", usage={},
                               tools_call_name=["explore_memory"] * (3 if n == 1 else 1 if n == 2 else 0),
                               tools_call_args=([{"queries": ["同一线索"]}, {"read": ["S|1"]}, {"walk": ["M|2"]}]
                                                if n == 1 else [{"queries": ["同一线索"]}] if n == 2 else []),
                               tools_call_ids=[f"{n}-{i}" for i in range(3 if n == 1 else 1 if n == 2 else 0)])
    async def turn(conv, prompt, menu, n, *, tool_choice):
        if n == 3:
            assert tool_choice is None
            assert "禁止再调用任何工具" in conv[-1]["content"]
            bodies = {r["tool_call_id"]: json.loads(r["content"]) for r in conv if r["role"] == "tool"}
            assert list(bodies) == ["1-0", "1-1", "1-2", "2-0"]
            assert prompt.startswith("<mr_member_directory>\n名册")
            assert "remaining_s" in conv[-1]["content"]
            assert bodies["1-2"] == {} and bodies["2-0"]["already_served"]
        return response(n)
    db_path = tmp_path / "read.db"
    sqlite3.connect(db_path).close()
    agent = SimpleNamespace(store=SimpleNamespace(bind_network_space=lambda *_: None, path=db_path),
                            embedder=SimpleNamespace(query=AsyncMock(return_value=[1.0]), model_id="m", dimensions=1),
                            max_turns=6, timeout_seconds=4, _model_turn=turn, _emit=AsyncMock())
    agent.member_prefix = "名册"
    assert asyncio.run(recall.reconstruct(agent, {"plain_text": "测试"}, [])).status == "completed"
    assert len(scans) == 3 and {"walk": ["M|2"]} in scans


def test_recall_tool_budget_preserves_full_reads_links_and_long_text_continuation():
    from mr_memory.network.recall_evidence import DIRECTORY, RecallEvidence
    person = ["u1", "昵称", []]
    known = {"id": "S|1", "preview": "摘要"}
    state = RecallEvidence({"旧图入口": [known], DIRECTORY: [person]})
    edge = {"id": "S|1", "src": "M|2", "dst": "S|1", "rel": "supports", "preview": "摘要"}
    raw = {"S|1": {"id": "S|1", "body": "新" * 7100}, "walk:M|2": [edge],
           "semantic": [known] * 20, DIRECTORY: [person], "raw": {"matches": {}, "exchange": []}}
    a = state.project(raw, 0, 6000)
    assert len(recall.packed(a)) <= 6000
    assert a["semantic"][0] == "S|1" and a[DIRECTORY] == []
    assert a["walk:M|2"][0]["rel"] == "supports" and "preview" not in a["walk:M|2"][0]
    assert state.project({"S|1": {"already_read": True}}, 0, 6000)["S|1"] == {"already_read": True}
    assert len(a["S|1"]["body"]) > 3000
    page = state.project({"S|1": raw["S|1"]}, a["S|1"]["next_read_offset"], 6000)
    assert a["S|1"]["body"] + page["S|1"]["body"] == raw["S|1"]["body"]
    wide = {"walk:S|1": [dict(id=f"M|{i}", preview="字" * 220) for i in range(20)],
            "next_offset": {"walk:S|1": 30}}
    partial = state.project(wide, 0, 650, page_offset=10)
    assert 0 < len(partial["walk:S|1"]) < 20
    assert partial["next_offset"]["walk:S|1"] == 10 + len(partial["walk:S|1"])
    assert len(recall.packed(partial)) <= 650
    hits = [dict(id=f"{region}|semantic:{i}", preview="字" * 220)
            for i in range(5) for region in "MK"]
    partial = state.project({"semantic": hits}, 0, 900, page_offset=10)
    assert len(partial["semantic"]) == 3
    assert partial["next_offset"]["semantic"] == 11


def test_slow_lookup_reserves_final_turn_and_allows_explicit_empty(monkeypatch, tmp_path):
    db_path = tmp_path / "clock.db"
    sqlite3.connect(db_path).close()
    async def snap(store, fn, *args):
        if fn is recall.locate:
            return {"旧图入口": [], "人物候选": [], "路径": [], recall.DIRECTORY: []}
        await asyncio.Event().wait()
    async def turn(conv, prompt, menu, n, *, tool_choice):
        if n == 1:
            assert tool_choice is None
            return SimpleNamespace(completion_text="", tools_call_name=["explore_memory"],
                                   tools_call_args=[{"read": ["M|1"]}], tools_call_ids=["c1"])
        assert n == 2 and tool_choice is None
        assert json.loads(next(v["content"] for v in conv if v["role"] == "tool"))["status"] == "incomplete"
        return SimpleNamespace(completion_text="无可补充")
    monkeypatch.setattr(recall, "snapshot", snap)
    monkeypatch.setattr(recall, "tools", lambda vision: object())
    agent = SimpleNamespace(store=SimpleNamespace(path=db_path, bind_network_space=lambda *_: None),
                            embedder=SimpleNamespace(query=AsyncMock(return_value=[1.0]), model_id="m", dimensions=1),
                            max_turns=4, timeout_seconds=0.5, _emit=AsyncMock(), _model_turn=turn)
    result = asyncio.run(recall.reconstruct(agent, {"plain_text":"你好"}, []))
    assert result.status == "completed" and result.background == ""


@pytest.mark.parametrize("first, retry, error", [
    ("text", None, None),
    ("tool", "text", None),
    ("blank", "text", None),
    ("tool", "tool", "硬禁用工具后仍返回了工具调用"),
    ("blank", "blank", "硬禁用工具后仍返回了空正文"),
    ("tool", "timeout", TimeoutError),
])
def test_closing_reuses_tools_and_only_retries_rejected_delivery(monkeypatch, first, retry, error):
    menu = object()
    monkeypatch.setattr(recall, "tools", lambda vision: menu)
    locate = AsyncMock(return_value={"旧图入口": [], "人物候选": [], "路径": [], recall.DIRECTORY: []})
    monkeypatch.setattr(recall, "snapshot", locate)
    requests = []

    async def turn(conv, prompt, tools, n, *, tool_choice):
        assert tools is menu and n == len(requests) + 1
        assert "确实无可补充时只答「无可补充」" in conv[-1]["content"]
        requests.append((tool_choice, json.dumps(conv, ensure_ascii=False), prompt))
        reply = (first, retry)[n - 1]
        if reply == "timeout":
            await asyncio.Event().wait()
        response = SimpleNamespace(completion_text="背景" if reply != "blank" else " \n", usage={"output": 7})
        if reply == "tool":
            response.tools_call_name = ["explore_memory"]
            response.tools_call_args = [{"read": ["M|1"]}]
            response.tools_call_ids = ["rejected"]
        return response

    agent = SimpleNamespace(store=SimpleNamespace(bind_network_space=lambda *_: None),
                            embedder=SimpleNamespace(query=AsyncMock(return_value=[1.0]), model_id="m", dimensions=1),
                            max_turns=1, timeout_seconds=0.25 if retry == "timeout" else 4,
                            _emit=AsyncMock(), _model_turn=turn)
    run = recall.reconstruct(agent, {"plain_text": "测试"}, [])
    if error is TimeoutError:
        with pytest.raises(TimeoutError):
            asyncio.run(run)
    elif error:
        with pytest.raises(ValueError, match=error):
            asyncio.run(run)
    else:
        result = asyncio.run(run)
        assert result.background == "背景" and result.tool_calls == []
        assert result.usage["output"] == 7 * len(requests)
    assert [r[0] for r in requests] == ([None, "none"] if retry else [None])
    assert len({r[1:] for r in requests}) == 1
    assert all("rejected" not in r[1] for r in requests)
    locate.assert_awaited_once()
    retries = [call for call in agent._emit.await_args_list if call.args[0] == "retry"]
    assert len(retries) == int(retry is not None)
    if retries:
        assert retries[0].kwargs["reason"] == ("返回了工具调用" if first == "tool" else "返回了空正文")


def test_recall_folds_witness_and_handle_but_reopens_new_revision():
    from mr_memory.network.recall_evidence import DIRECTORY, RecallEvidence
    key = "E|message:21"
    state = RecallEvidence({"旧图入口": [], DIRECTORY: []}, [["account", "u1", []]])
    record = dict(id=key, name="阿林", speaker="u1", role="USER", at=1670000000,
                  revision=1, preview="昨晚去跑步", media=[])
    raw = {"raw": {"matches": {"跑步": [key]}, "exchange": [record]},
           "semantic": [{"id": key, "revision": 1, "preview": record["preview"]}],
           DIRECTORY: [["u1", "阿林", []]]}
    first = state.project(raw, 0, 6000)
    assert first["semantic"] == [key] and first[DIRECTORY] == []
    assert recall.packed(first).count(record["preview"]) == 1
    assert state.project(raw, 0, 6000)["raw"]["refs"] == [key]
    full = {key: {"id": key, "revision": 1, "body": "昨晚去跑步，跑了三公里"}}
    assert state.project(full, 0, 6000)[key]["body"] == full[key]["body"]
    assert state.project(full, 0, 6000)[key] == {"already_read": True}
    full[key].update(revision=2, body="更正为五公里")
    assert state.project(full, 0, 6000)[key]["body"] == "更正为五公里"


def test_recall_transcripts_preserve_authors_and_hide_media_bytes():
    from mr_memory.agent import _expand_message_tables
    from mr_memory.network.recall_view import message, prose, transcript
    from mr_memory.request_context import RequestContext
    svg = "<svg>" + "path " * 1700 + "</svg>"
    encoded = "data:image/png;base64," + "QUJD" * 2000
    long_url = "https://example.org/" + "identifier-" * 32
    assert prose(long_url) == long_url
    assert prose("开头" + "略" * 3000 + "结尾", 4) == "开头…结尾"
    source = [dict(id=i, sender_id=str(i % 2), sender_name="同名", role="USER", sent_at=1700000000+i,
                   plain_text="前" + svg + encoded + "后", content=[]) for i in range(10)]
    rows = [message(r, {"0":"u1", "1":"u2"}, 420) for r in source]
    table = transcript(rows)
    assert "local_dates" in table and _expand_message_tables(table) == rows
    assert {r["sender_id"] for r in rows} == {"u1", "u2"}
    assert "后" in rows[0]["text"] and len(rows[0]["text"]) < 100
    assert "path " not in str(table) and "QUJD" not in str(table)
    ctx = RequestContext(SimpleNamespace(contexts=[{"role":"assistant","content":[
        {"type":"text","text":"可见"}, {"thought":True,"text":"私有"}, {"inlineData":{"data":encoded}}]}]))
    assert recall.visible_turn(ctx, 0) == {"role":"assistant", "text":"可见"}
    assert recall.visible_turn(ctx, 1)["status"] == "out_of_range"
    ctx.sections["conversation"][0]["content"][0]["text"] = "词" * 900 + "末尾"
    first = recall.visible_turn(ctx, 0)
    assert recall.visible_turn(ctx, 0, first["next_read_offset"])["text"] == "末尾"


def test_explicit_reads_and_more_literal_hits_are_reachable(tmp_path):
    with closing(Store(tmp_path / "scope.db", "test:GroupMessage:one")) as store:
        for i in range(1, 20):
            store.append_message(dict(platform_id="test", group_id="one", sender_id="alice",
                                      sender_name="Alice", sent_at=i, message_id=str(i), plain_text="topic"))
        keys = [f"E|message:{i}" for i in range(1, 20)]
        request = {"read": keys, "walk": keys, "queries": ["a", "b", "c", "d", "topic"],
                   "people": ["missing" + str(i) for i in range(8)] + ["u0001"]}
        result = recall.lookup(store, request, [], "", (20, 20))
        assert result[keys[-1]]["body"] == "topic" and "walk:" + keys[-1] in result
        assert result["raw"]["matches"]["topic"] == keys[-3:][::-1]
        request["offset"] = result["raw"]["next_offset"]["topic"]
        assert recall.lookup(store, request, [], "", (20, 20))["raw"]["matches"]["topic"] == keys[-6:-3][::-1]
        assert len(recall.lookup(store, {"queries": ["topic"], "limit": 9}, [], "", (20,20))["raw"]["matches"]["topic"]) == 9
        assert store.recent(0) == []


def test_exact_witness_without_embedding_opens_image_and_exchange(tmp_path):
    store = Store(tmp_path / "scope.db", "test:GroupMessage:one")
    photo = tmp_path / "media_image_capture.png"
    photo.write_bytes(b"\x89PNG\r\n\x1a\nfixture")
    def post(number, text, *, sender="alice", content=None, reply=None):
        return store.append_message(dict(platform_id="test", group_id="one", sender_id=sender,
            sender_name=sender, sent_at=number, message_id=str(number), plain_text=text,
            content=content or [], reply_to=reply))
    try:
        photo_id = post(100, "", content=[{"type":"image", "path":str(photo)}])["id"]
        anchor = post(101, "昨天说的 XY-42 有结果了", content=[{"type":"reply","content":[{"type":"image"}]}])["id"]
        post(102, "xy-42 别人的独立记录", sender="bob")
        response = post(130, "看过这张图了", sender="bob", reply="101")["id"]
        post(150, "XY-42 已撤回")
        store.db.execute("UPDATE messages SET is_deleted=1 WHERE sent_at=150")
        current = post(200, "我的 XY-42 去哪了")["id"]
        post(201, "xy-42 后来的讨论")
        cutoff = (200,current)
        result = recall.lookup(store, {"queries":["xy-42","另一个词"], "people":["u0001"]}, [], "", cutoff)["raw"]
        assert result["matches"] == {"xy-42":[f"E|message:{anchor}"], "另一个词":[]}
        rows = {r["id"]:r for r in result["exchange"]}
        assert rows[f"E|message:{photo_id}"]["media"] == ["image"]
        assert rows[f"E|message:{anchor}"]["media"] == ["quoted_image"]
        assert rows[f"E|message:{response}"]["name"] == "bob"
        assert all(r["at"]<200 for r in rows.values())
        assert original_image(store,f"E|message:{photo_id}",cutoff,tmp_path).startswith("data:image/png;")
        quote = [{"type":"reply", "content":[{"type":"image","path":str(photo)}]}]
        photos = []
        for n in range(3):
            shot = tmp_path / f"media_image_{n}.png"
            shot.write_bytes(photo.read_bytes() + bytes([n]))
            photos.append({"type": "image", "path": str(shot)})
        assert len(current_pictures(photos, tmp_path)) == 6
        pixels = current_pictures(quote, tmp_path)
        assert pixels[0]["text"] == "本轮引用消息附图"
        assert pixels[1]["image_url"]["url"] == original_image(store,f"E|message:{photo_id}",cutoff,tmp_path)
        assert original_image(store,f"E|message:{photo_id}",cutoff,tmp_path/"other") is None
        store.db.execute("INSERT INTO withdrawn VALUES(?)",(f"E|message:{photo_id}",))
        assert original_image(store,f"E|message:{photo_id}",cutoff,tmp_path) is None
    finally:
        store.close()


def test_catchup_bridge_uses_witness_dates_and_releases_retired_support(tmp_path):
    store = Store(tmp_path / "bridge.db", "test:GroupMessage:bridge")
    db = store.db
    db.executescript(SCHEMA)
    keys = ["M|episode:1", "M|episode:2"]
    with db:
        for k, stamp in zip(keys, [1704153600, 1712102400]):
            db.execute("INSERT INTO node VALUES(?,'M','episode','既有经历',?,'[]','ACTIVE',1)", (k, stamp))
            db.execute("INSERT INTO network_l1_clock VALUES(?,?)", (k, stamp))
    net = opened(db)
    op = dict(id="+b", region="M", kind="bridge", text="两条经历有明确联系", subjects=[], basis=keys)
    result = net.apply("catchup", 1720000000, [], keys, dict(changes=[op], edges=[], incoming_l1=[keys[1]]))
    bridge = result["edits"][0]["id"]
    assert tuple(db.execute("SELECT via,src,dst FROM derived_shortcut").fetchone()) == (
        bridge,
        keys[1],
        keys[0],
    )
    assert db.execute("SELECT active FROM edge WHERE rel='bridge'").fetchone()[0] == 1
    net.apply(
        "retire",
        1720001000,
        [],
        [bridge, *keys],
        dict(changes=[dict(op, id=bridge, revision=1, status="RETRACTED")], edges=[], incoming_l1=[]),
    )
    assert not db.execute("SELECT 1 FROM derived_shortcut").fetchone()
    assert not db.execute("SELECT 1 FROM edge WHERE rel='bridge'").fetchone()
    store.close()


@pytest.mark.parametrize(("width", "migrated"), [(512, False), (640, True)])
def test_scope_consumes_once_and_reopens_with_evidence(tmp_path, width, migrated):
    async def exercise():
        umo = "test:GroupMessage:one"
        vec = np.zeros(width, dtype="<f4")
        vec[0] = 1
        if migrated:
            path = tmp_path / "scope.db"
            seed_legacy_scope(path, umo)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TABLE network_scope(umo TEXT PRIMARY KEY,model TEXT NOT NULL,watermark INTEGER NOT NULL)")
                db.executescript(SCHEMA)
                db.execute("INSERT INTO network_scope VALUES(?,?,0)", (umo, "fixture"))
                db.execute("INSERT INTO node VALUES('M|old','M','field','旧主题',1,'[]','ACTIVE',1)")
                db.execute("INSERT INTO network_vector VALUES('M|old',1,?)", (vec.tobytes(),))
        store = Store(tmp_path / "scope.db", umo)
        assert store.network_enabled
        if migrated:
            assert tuple(store.db.execute("SELECT model,dimensions FROM network_scope").fetchone()) == ("fixture", width)
            assert store.db.execute("SELECT vector FROM network_vector WHERE id='M|old'").fetchone()[0] == vec.tobytes()
        raw = store.append_message(
            dict(
                platform_id="test",
                group_id="one",
                sender_id="alice",
                sender_name="小林",
                sent_at=11,
                message_id="a",
                plain_text="我平时叫时缎。",
            )
        )
        bad = dict(
            request_id="bad", messages=[{"text": "第一条"}, {"text": "第二条", "reply_to_message_id": 99}]
        )
        with pytest.raises(ValueError):
            manual.submit(store, bad)
        assert store.db.execute("SELECT count(*) FROM messages").fetchone()[0] == 1
        body = dict(
            request_id="note",
            trigger="now",
            messages=[
                {"text": "补录原话", "mentioned_account_ids": ["alice"], "reply_to_message_id": raw["id"]}
            ],
        )
        assert manual.submit(store, body) == ("note", True)
        assert manual.submit(store, body) == ("note", False)
        with pytest.raises(ValueError):
            manual.submit(store, dict(body, trigger="next_window"))
        store.put_vector("message", str(raw["id"]), "fixture", vec.tobytes(), width)
        assert f"E|message:{raw['id']}" in recall.search(opened(store.db), [vec], "fixture", 4)["E"]
        with pytest.raises(ValueError, match="空间不匹配"):
            store.bind_network_space("different-model", width)
        with pytest.raises(ValueError, match="空间不匹配"):
            store.bind_network_space("fixture", width + 1)
        emb = SimpleNamespace(
            model_id="fixture",
            dimensions=width,
            query=AsyncMock(return_value=vec.tolist()),
            texts=AsyncMock(side_effect=lambda t: [vec.tolist() for _ in t]),
        )
        answers = [
            {"items": [["episode", ["u0001"], "群友说明自己的称呼", [1, 2]]]},
            {
                "changes": [
                    {
                        "id": "+a",
                        "region": "S",
                        "kind": "understanding",
                        "text": "小林曾说明称谓",
                        "subjects": ["u0001"],
                        "basis": ["m1", "r1"],
                    }
                ],
                "edges": [],
            },
        ]
        agent = SimpleNamespace(
            max_output_tokens=4000,
            timeout_seconds=3,
            _model_turn=AsyncMock(
                side_effect=[
                    SimpleNamespace(completion_text=json.dumps(v), usage={"output": 33}) for v in answers
                ]
            ),
        )
        cfg = dict(
            embedding_enabled=True,
            distillation_max_messages=10,
            private_daily_token_budget=100000,
            learning_window_enabled=False,
            auto_distillation_min_pending=2,
            maintenance_interval_seconds=100,
        )
        plugin = SimpleNamespace(agent=lambda *args, **kw: agent, embedder=emb, config=cfg)
        first = await writer.consolidate(plugin, store, True)
        assert first["written_count"] == 1 and manual.receipt(store, "note")["state"] == "running"
        from mr_memory.identity import import_unlearned_messages
        with pytest.raises(ValueError, match="四区整理"):
            import_unlearned_messages(store, None)
        store.close()
        store = Store(tmp_path / "scope.db", umo)
        second = await writer.consolidate(plugin, store, True)
        assert second["written_count"] == 1
        receipt = manual.receipt(store, "note")
        assert receipt["state"] == "completed" and len(receipt["runs"]) == 2
        assert receipt["runs"][1]["changes"][0]["after"] == "小林曾说明称谓"
        assert any(e["active_after"] == 1 for e in receipt["runs"][1]["edges"])
        assert (await writer.consolidate(plugin, store, True))["status"] == "idle"
        assert full(store.db)[1] == 0
        card = None if migrated else "本群名片"
        entrances = recall.locate(store, "fixture", [vec], dict(
            sender_id="alice", sender_name=card or "平台名", platform_nickname="平台名",
            group_card=card, plain_text="我来了"), [])
        assert entrances["当前"]["group_card"] == card
        assert entrances["当前"]["platform_nickname"] == "平台名"
        assert entrances["当前"]["sender_name"] == (card or "平台名")
        assert list(entrances)[-2:] == ["近期", "当前"]
        assert len(json.dumps([entrances["旧图入口"], entrances["路径"]], ensure_ascii=False)) <= recall.ROUND_CHARS
        assert entrances["人物候选"] == ["u0001"]
        assert any(v["region"] == "S" for v in entrances["旧图入口"])
        store.forget("alice")
        assert not any(
            v["region"] == "S"
            for v in recall.locate(store, "fixture", [vec], dict(plain_text="我来了"), [])["旧图入口"]
        )
        store.close()

    asyncio.run(exercise())
