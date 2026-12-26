/* Diagnostic single-run hierarchical network visualizer:
   Organizes every run by cognitive abstraction layer (L2 High-Level -> L1 Episodic -> L0 Raw Evidence)
   and domain (M / S / K), with barycenter alignment, distinct layer geometry, step scrubbing,
   and global backbone / 1-hop neighborhood overlay on the exact same hierarchy. */
(function (root) {
  "use strict";

  const REGION_META = {
    M: { name: "M 经历/跨期", short: "M" },
    S: { name: "S 社会/人物", short: "S" },
    K: { name: "K 知识/边界", short: "K" },
    E: { name: "E 原话", short: "E" },
  };

  const LAYER_META = {
    L2: {
      code: "L2",
      title: "L2 · 高层抽象层",
      sub: "M 跨期桥/场 · S 人物理解 · K 知识边界",
      y: -178,
      h: 148,
    },
    L1: {
      code: "L1",
      title: "L1 · 一级经历与观察层",
      sub: "M 事件/经历/语义 · S 局部观察",
      y: 2,
      h: 142,
    },
    L0: {
      code: "L0",
      title: "L0 · 原始群聊证据层",
      sub: "E 原始发言与送达记录",
      y: 168,
      h: 118,
    },
  };

  const L1_KINDS = new Set(["episode", "event", "semantic", "observation"]);
  const L2_KINDS = new Set([
    "bridge",
    "field",
    "understanding",
    "relationship",
    "situated_knowledge",
    "familiarity",
    "longitudinal_familiarity",
    "shared_social_state",
    "shared_social_state_verified",
    "atmosphere",
    "content",
    "scope",
    "veto",
    "rapport",
  ]);

  const KIND_LABELS = {
    episode: "L1 经历",
    event: "L1 事件",
    semantic: "L1 语义",
    bridge: "L2 跨期桥",
    field: "L2 主题场",
    understanding: "L2 人物理解",
    observation: "L1 观察",
    relationship: "L2 关系",
    situated_knowledge: "L2 情境认识",
    familiarity: "L2 熟识度",
    longitudinal_familiarity: "L2 长期熟识",
    shared_social_state: "L2 共识态",
    shared_social_state_verified: "L2 已核共识",
    atmosphere: "L2 氛围",
    content: "L2 知识",
    scope: "L2 范围",
    veto: "L2 否决边界",
    message: "L0 原话",
  };

  const DIFF_LABELS = {
    added: "新增节点",
    revised: "同址修订",
    retracted: "已退役",
    context: "关联依据",
  };

  const EDGE_ACTION_LABELS = {
    added: "新增边",
    activated: "激活边",
    deactivated: "失活边",
    removed: "移除边",
  };

  const el = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };

  const btn = (label, fn, cls) => {
    const node = el("button", label, cls);
    node.type = "button";
    node.addEventListener("click", fn);
    return node;
  };

  function parseRegion(addr, kind) {
    const s = String(addr || "");
    if (s.startsWith("M|")) return "M";
    if (s.startsWith("S|")) return "S";
    if (s.startsWith("K|")) return "K";
    if (s.startsWith("E|")) return "E";
    if (["understanding", "observation", "relationship", "situated_knowledge", "familiarity", "atmosphere"].includes(kind))
      return "S";
    if (["content", "scope", "veto"].includes(kind)) return "K";
    if (kind === "message") return "E";
    return "M";
  }

  function inferLayer(addr, region, kind) {
    const s = String(addr || "");
    if (region === "E" || s.startsWith("E|") || kind === "message") return "L0";
    if (L2_KINDS.has(kind)) return "L2";
    if (L1_KINDS.has(kind)) return "L1";
    // Infer accurately from Plan D address conventions before hydration completes
    if (s.startsWith("M|b:") || s.startsWith("M|f:") || s.startsWith("M|bridge:") || s.startsWith("M|field:"))
      return "L2";
    if (s.startsWith("M|episode:") || s.startsWith("M|event:") || s.startsWith("M|semantic:") || s.startsWith("M|delta:live-"))
      return "L1";
    if (s.startsWith("K|episode:") || s.startsWith("K|event:") || s.startsWith("K|semantic:") || s.startsWith("K|delta:live-"))
      return "L1";
    if (s.startsWith("K|") || s.startsWith("S|")) return "L2";
    if (s.startsWith("M|delta:integrate-")) return "L2";
    return "L1";
  }

  function layerRank(layer) {
    return layer === "L2" ? 2 : layer === "L1" ? 1 : 0;
  }

  function edgeDirectionClass(aLayer, bLayer, rel, bin) {
    if (bin === "negative" || ["limits", "corrects", "disputes", "counterexample", "local_veto"].includes(rel))
      return "negative";
    if (bin === "far" || rel === "bridge") return "far";
    if (aLayer !== bLayer) return "vertical";
    return "lateral";
  }

  function shortTitle(body, addr, max = 14) {
    const raw = String(body || "")
      .replace(/\s+/g, " ")
      .replace(/^[【\[（(][^】\]）)]{1,12}[】\]）)]\s*/, "")
      .trim();
    if (!raw) {
      const s = String(addr || "");
      if (s.startsWith("E|message:")) return `#${s.slice(10)}`;
      const parts = s.split("|");
      return parts.length > 1 ? parts[1].slice(-14) : s.slice(0, 14);
    }
    return raw.length > max ? raw.slice(0, max - 1) + "…" : raw;
  }

  function expandTableRows(exchange) {
    if (!exchange) return [];
    if (Array.isArray(exchange)) return exchange.filter((x) => x && typeof x === "object");
    if (typeof exchange !== "object") return [];
    const cols = exchange.message_columns || exchange.columns;
    const rows = exchange.message_rows || exchange.rows;
    const defaults = exchange.message_defaults || exchange.defaults || {};
    if (!Array.isArray(cols) || !Array.isArray(rows)) return [];
    return rows.map((cells) => {
      const obj = { ...defaults };
      cols.forEach((col, i) => {
        if (col === "fields" && cells[i] && typeof cells[i] === "object") Object.assign(obj, cells[i]);
        else obj[col] = cells[i];
      });
      return obj;
    });
  }

  function extractRunGraph(run, normalizedSteps) {
    const nodes = new Map();
    const edges = new Map();
    const stages = [];
    const stepToStage = new Map();
    const actors = [];

    const ensureNode = (id, patch = {}) => {
      if (!id || typeof id !== "string" || !id.includes("|")) return null;
      let n = nodes.get(id);
      if (!n) {
        const reg = parseRegion(id, patch.kind);
        const kind = patch.kind || (id.startsWith("E|") ? "message" : "");
        n = {
          id,
          region: reg,
          kind,
          layer: inferLayer(id, reg, kind),
          label: "",
          body: "",
          preview: "",
          revision: patch.revision ?? null,
          status: patch.status || "ACTIVE",
          subjects: patch.subjects || [],
          firstStage: patch.stage ?? 0,
          stages: new Set(),
          roles: new Set(),
          hop: patch.hop ?? null,
          wasRead: false,
          diffKind: null,
          before: null,
          after: null,
          basis: [],
          inRun: true,
          overlay: false,
          ghost: false,
        };
        nodes.set(id, n);
      }
      if (patch.kind) n.kind = patch.kind;
      if (patch.region) n.region = patch.region;
      n.layer = inferLayer(id, n.region, n.kind);
      if (patch.revision != null) n.revision = patch.revision;
      if (patch.status) n.status = patch.status;
      if (Array.isArray(patch.subjects) && patch.subjects.length) n.subjects = patch.subjects;
      if (patch.body && patch.body.length >= n.body.length) n.body = patch.body;
      if (patch.preview && patch.preview.length > n.preview.length) n.preview = patch.preview;
      if (patch.stage != null) {
        n.stages.add(patch.stage);
        if (patch.stage < n.firstStage) n.firstStage = patch.stage;
      }
      if (patch.role) n.roles.add(patch.role);
      if (patch.hop != null && (n.hop == null || patch.hop < n.hop)) n.hop = patch.hop;
      if (patch.wasRead) n.wasRead = true;
      if (patch.diffKind) n.diffKind = patch.diffKind;
      if (patch.before !== undefined) n.before = patch.before;
      if (patch.after !== undefined) n.after = patch.after;
      if (Array.isArray(patch.basis) && patch.basis.length) n.basis = patch.basis;
      const text = n.body || n.preview || n.after || "";
      if (text) n.label = text;
      return n;
    };

    const ensureEdge = (src, dst, rel, patch = {}) => {
      if (!src || !dst || src === dst || !src.includes("|") || !dst.includes("|")) return null;
      const key = `${src}\u0000${dst}\u0000${rel || ""}`;
      let e = edges.get(key);
      if (!e) {
        e = {
          key,
          src,
          dst,
          rel: rel || "",
          bin: patch.bin || (rel === "bridge" ? "far" : src[0] === dst[0] ? "inside" : "cross"),
          active: patch.active !== false,
          hop: patch.hop ?? null,
          stage: patch.stage ?? 0,
          stages: new Set(),
          origin: patch.origin || "init",
          action: patch.action || null,
          inRun: true,
          overlay: false,
          ghost: false,
        };
        edges.set(key, e);
      }
      if (patch.bin) e.bin = patch.bin;
      if (patch.active != null) e.active = Boolean(patch.active);
      if (patch.stage != null) {
        e.stages.add(patch.stage);
        if (patch.stage < e.stage) e.stage = patch.stage;
      }
      if (patch.action) e.action = patch.action;
      if (patch.origin && e.origin === "overlay") e.origin = patch.origin;
      return e;
    };

    const isDiffRun = Boolean((run.changes && run.changes.length) || (run.edges && run.edges.length));

    if (isDiffRun) {
      stages.push({ index: 0, label: "本次改图差分", kind: "diff", count: (run.changes || []).length });
      for (const ch of run.changes || []) {
        const addr = ch.address;
        if (!addr) continue;
        const afterNode = ch.after_node || {};
        const beforeNode = ch.before_node || null;
        const status = afterNode.status || "ACTIVE";
        const diffKind =
          status === "RETRACTED" || status === "INVALIDATED" || status === "HISTORICAL" || status === "SUPERSEDED"
            ? "retracted"
            : ch.before == null
            ? "added"
            : "revised";
        ensureNode(addr, {
          kind: afterNode.kind || beforeNode?.kind,
          revision: afterNode.revision,
          status,
          subjects: afterNode.subjects || [],
          body: ch.after || afterNode.body || "",
          stage: 0,
          role: diffKind,
          diffKind,
          before: ch.before,
          after: ch.after,
          basis: ch.basis_addresses || [],
        });
        for (const b of ch.basis_addresses || []) {
          if (typeof b === "string" && b.includes("|")) {
            ensureNode(b, { stage: 0, role: "basis" });
            ensureEdge(addr, b, "basis", {
              bin: addr[0] === b[0] ? "inside" : "cross",
              active: true,
              stage: 0,
              origin: "basis",
              action: "added",
            });
          }
        }
      }
      for (const ed of run.edges || []) {
        const src = ed.source;
        const dst = ed.target;
        if (!src || !dst) continue;
        ensureNode(src, { stage: 0, role: "touched" });
        ensureNode(dst, { stage: 0, role: "touched" });
        const rel = ed.relation || "";
        const bin =
          rel === "bridge"
            ? "far"
            : ["limits", "corrects", "disputes", "counterexample", "local_veto"].includes(rel)
            ? "negative"
            : src[0] === dst[0]
            ? "inside"
            : "cross";
        ensureEdge(src, dst, rel, {
          bin,
          active: ed.active_after === 1 || ed.active_after === true,
          stage: 0,
          origin: "diff",
          action: ed.action || "added",
        });
      }
      return { mode: "diff", nodes, edges, stages, stepToStage, actors };
    }

    // Foreground recall run
    const steps = normalizedSteps || [];
    const graphStep = steps.find((s) => s.phase === "graph");
    if (graphStep) {
      const d = graphStep.data || {};
      const act = Array.isArray(d.actors) ? d.actors : [];
      actors.push(...act);
      const addrs = Array.isArray(d.addresses) ? d.addresses : [];
      const paths = Array.isArray(d.paths) ? d.paths : [];
      const hopTargets = new Set();
      for (const p of paths) {
        if (Array.isArray(p) && p.length >= 4) {
          const [depth, src, dst, rel, bin] = p;
          hopTargets.add(dst);
          ensureNode(src, { stage: 0, role: depth === 1 ? "seed" : "hop", hop: depth === 1 ? 0 : depth - 1 });
          ensureNode(dst, { stage: 0, role: "hop", hop: depth });
          ensureEdge(src, dst, rel, { bin: bin || "inside", active: true, hop: depth, stage: 0, origin: "init" });
        }
      }
      for (const addr of addrs) {
        ensureNode(addr, { stage: 0, role: hopTargets.has(addr) ? "hop" : "seed", hop: hopTargets.has(addr) ? 1 : 0 });
      }
      stages.push({
        index: 0,
        stepId: graphStep.id,
        label: `初始入口 (${addrs.length})`,
        kind: "init",
      });
      stepToStage.set(graphStep.id, 0);
    }

    let toolIdx = 0;
    for (const step of steps) {
      if (step.phase !== "tool" && step.phase !== "read") continue;
      const res = step.data?.result;
      const args = step.data?.arguments || {};
      if (!res || typeof res !== "object") continue;
      toolIdx += 1;
      const stageIdx = stages.length;
      const argsHints = [];
      if (args.queries?.length) argsHints.push(`查词:${args.queries[0].slice(0, 8)}`);
      if (args.read?.length) argsHints.push(`读:${args.read.length}`);
      if (args.walk?.length) argsHints.push(`走:${args.walk.length}`);
      if (args.people?.length) argsHints.push(`人:${args.people.length}`);
      stages.push({
        index: stageIdx,
        stepId: step.id,
        label: `第 ${toolIdx} 次查图${argsHints.length ? " · " + argsHints.slice(0, 2).join("/") : ""}`,
        kind: "tool",
      });
      stepToStage.set(step.id, stageIdx);

      for (const [k, v] of Object.entries(res)) {
        if (/^[EMSK]\|/.test(k)) {
          if (v && typeof v === "object" && !v.unavailable) {
            ensureNode(k, {
              kind: v.kind,
              revision: v.revision,
              status: v.status,
              subjects: v.subjects,
              body: v.body || v.preview || "",
              preview: v.preview || "",
              stage: stageIdx,
              role: "read",
              wasRead: true,
            });
          } else {
            ensureNode(k, { stage: stageIdx, role: "read", wasRead: true });
          }
        } else if (k.startsWith("walk:") && Array.isArray(v)) {
          const anchor = k.slice(5);
          ensureNode(anchor, { stage: stageIdx, role: "walk_anchor" });
          for (const row of v) {
            if (!row || typeof row !== "object") continue;
            if (row.id) {
              ensureNode(row.id, {
                kind: row.kind,
                revision: row.revision,
                status: row.status,
                preview: row.preview || "",
                stage: stageIdx,
                role: "walk",
              });
            }
            if (row.src && row.dst) {
              ensureEdge(row.src, row.dst, row.rel, {
                bin: row.bin,
                active: row.active !== 0 && row.active !== false,
                stage: stageIdx,
                origin: "walk",
              });
            }
          }
        }
      }

      for (const field of ["semantic", "people"]) {
        if (!Array.isArray(res[field])) continue;
        for (const item of res[field]) {
          if (typeof item === "string") {
            ensureNode(item, { stage: stageIdx, role: field });
          } else if (item && typeof item === "object" && item.id) {
            ensureNode(item.id, {
              kind: item.kind,
              revision: item.revision,
              status: item.status,
              subjects: item.subjects,
              body: item.body || "",
              preview: item.preview || "",
              stage: stageIdx,
              role: field,
            });
          }
        }
      }

      if (res.raw && typeof res.raw === "object") {
        const rows = expandTableRows(res.raw.exchange);
        for (const r of rows) {
          if (r.id) {
            const text = r.text || r.preview || "";
            ensureNode(r.id, {
              kind: "message",
              preview: r.sender_name || r.name ? `${r.sender_name || r.name}：${text}` : text,
              stage: stageIdx,
              role: "raw",
            });
          }
        }
        for (const refId of res.raw.refs || []) {
          if (typeof refId === "string") ensureNode(refId, { stage: stageIdx, role: "raw" });
        }
        if (res.raw.matches && typeof res.raw.matches === "object") {
          for (const list of Object.values(res.raw.matches)) {
            if (Array.isArray(list)) {
              for (const mid of list) ensureNode(mid, { stage: stageIdx, role: "raw" });
            }
          }
        }
      }

      if (Array.isArray(res.paths)) {
        for (const p of res.paths) {
          if (Array.isArray(p) && p.length >= 4) {
            const [depth, src, dst, rel, bin] = p;
            ensureNode(src, { stage: stageIdx, role: "walk" });
            ensureNode(dst, { stage: stageIdx, role: "walk" });
            ensureEdge(src, dst, rel, { bin: bin || "inside", active: true, hop: depth, stage: stageIdx, origin: "walk" });
          }
        }
      }
    }

    return { mode: "recall", nodes, edges, stages, stepToStage, actors };
  }

  function drawShape(ctx, shape, x, y, r) {
    ctx.beginPath();
    if (shape === "hex") {
      for (let i = 0; i < 6; i++) {
        const ang = (Math.PI / 3) * i - Math.PI / 6;
        const px = x + Math.cos(ang) * (r * 1.12);
        const py = y + Math.sin(ang) * (r * 1.12);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
    } else if (shape === "square") {
      const s = r * 1.68;
      ctx.roundRect(x - s / 2, y - s / 2, s, s, 3);
    } else {
      ctx.arc(x, y, r, 0, Math.PI * 2);
    }
  }

  class RunGraphPanel {
    constructor(host, helpers) {
      this.host = host;
      this.helpers = helpers || {};
      this.data = null;
      this.mode = "recall";
      this.layoutMode = "hierarchy"; // "hierarchy" (default!) | "flow"
      this.activeStage = null;
      this.coreOnly = true;
      this.showBackbone = false;
      this.backboneData = null;
      this.expandedNeighbors = new Map();
      this.selectedNodeId = null;
      this.hoverNodeId = null;

      this.renderNodes = [];
      this.renderEdges = [];
      this.nodeMap = new Map();
      this.cam = { x: 0, y: 0, zoom: 1 };
      this.width = 760;
      this.height = 460;
      this.dpr = 1;
      this.dragNode = null;
      this.panStart = null;
      this.moved = false;
      this.hydrated = new Set();
      this.hydrateSeq = 0;

      this.buildDOM();
      this.bindCanvasEvents();
    }

    buildDOM() {
      this.root = el("section", null, "rg-card");
      const head = el("div", null, "rg-head");
      const titleBox = el("div", null, "rg-title-box");
      this.titleEl = el("h4", "单次调用层级网络结构");
      this.statsEl = el("div", "", "rg-stats");
      titleBox.append(this.titleEl, this.statsEl);

      const controls = el("div", null, "rg-controls");
      this.btnHier = btn("层级结构 L2/L1/L0", () => this.setLayout("hierarchy"), "rg-pill active");
      this.btnFlow = btn("执行流向", () => this.setLayout("flow"), "rg-pill");
      this.btnCoreOnly = btn("聚焦核心变更", () => this.toggleCoreOnly(), "rg-pill active");
      this.btnCoreOnly.hidden = true;
      this.btnBackbone = btn("叠加全网骨架", () => this.toggleBackbone(), "rg-pill");
      this.btnFit = btn("适配", () => {
        this.fit();
        this.draw();
      }, "rg-pill ghost");
      this.btnStarMap = btn("星图中高亮 ↗", () => this.openInStarMap(), "rg-pill accent");
      controls.append(this.btnHier, this.btnFlow, this.btnCoreOnly, this.btnBackbone, this.btnFit, this.btnStarMap);
      head.append(titleBox, controls);

      this.stageBar = el("div", null, "rg-stage-bar");

      const body = el("div", null, "rg-body");
      this.stageWrap = el("div", null, "rg-canvas-wrap");
      this.canvas = document.createElement("canvas");
      this.canvas.className = "rg-canvas";
      this.tooltip = el("div", null, "rg-tooltip");
      this.tooltip.hidden = true;
      this.legend = el("div", null, "rg-legend");
      this.stageWrap.append(this.canvas, this.tooltip, this.legend);

      this.inspector = el("aside", null, "rg-inspector");
      body.append(this.stageWrap, this.inspector);

      this.root.append(head, this.stageBar, body);
      this.host.replaceChildren(this.root);
      this.ctx = this.canvas.getContext ? this.canvas.getContext("2d") : null;
    }

    palette() {
      const dark = document.documentElement.dataset.theme !== "light";
      return dark
        ? {
            bg: "#070b14",
            grid: "rgba(148, 163, 184, 0.045)",
            bandL2: "rgba(167, 139, 250, 0.055)",
            bandL1: "rgba(56, 189, 248, 0.045)",
            bandL0: "rgba(148, 163, 184, 0.04)",
            bandLine: "rgba(148, 163, 184, 0.16)",
            colLine: "rgba(148, 163, 184, 0.10)",
            bandTitle: "#e2e8f0",
            bandSub: "rgba(148, 163, 184, 0.72)",
            M: "#a78bfa",
            S: "#34d399",
            K: "#fb7185",
            E: "#38bdf8",
            added: "#22c55e",
            revised: "#f59e0b",
            retracted: "#ef4444",
            vertical: "#38bdf8",
            far: "#f59e0b",
            negative: "#fb7185",
            lateral: "#94a3b8",
            deactivated: "#fb923c",
            removed: "#ef4444",
            ghostEdge: "rgba(148, 163, 184, 0.28)",
            ghostDead: "rgba(248, 113, 113, 0.36)",
            ghostNode: "rgba(148, 163, 184, 0.30)",
            backboneEdge: "rgba(148, 163, 184, 0.14)",
            backboneNode: "rgba(148, 163, 184, 0.22)",
            readRing: "#fbbf24",
            selectRing: "#ffffff",
            pillBg: "rgba(9, 14, 26, 0.92)",
            pillBorder: "rgba(148, 163, 184, 0.32)",
            pillText: "#f1f5f9",
            nodeStroke: "#070b14",
          }
        : {
            bg: "#f6f9fd",
            grid: "rgba(15, 23, 42, 0.04)",
            bandL2: "rgba(124, 58, 237, 0.045)",
            bandL1: "rgba(2, 132, 199, 0.04)",
            bandL0: "rgba(100, 116, 139, 0.035)",
            bandLine: "rgba(15, 23, 42, 0.13)",
            colLine: "rgba(15, 23, 42, 0.08)",
            bandTitle: "#0f172a",
            bandSub: "rgba(71, 85, 105, 0.78)",
            M: "#7c3aed",
            S: "#059669",
            K: "#e11d48",
            E: "#0284c7",
            added: "#16a34a",
            revised: "#d97706",
            retracted: "#dc2626",
            vertical: "#0284c7",
            far: "#d97706",
            negative: "#e11d48",
            lateral: "#64748b",
            deactivated: "#ea580c",
            removed: "#dc2626",
            ghostEdge: "rgba(100, 116, 139, 0.34)",
            ghostDead: "rgba(220, 38, 38, 0.36)",
            ghostNode: "rgba(100, 116, 139, 0.36)",
            backboneEdge: "rgba(15, 23, 42, 0.10)",
            backboneNode: "rgba(15, 23, 42, 0.18)",
            readRing: "#d97706",
            selectRing: "#0f172a",
            pillBg: "rgba(255, 255, 255, 0.94)",
            pillBorder: "rgba(15, 23, 42, 0.18)",
            pillText: "#0f172a",
            nodeStroke: "#ffffff",
          };
    }

    update(run, normalizedSteps) {
      const next = extractRunGraph(run, normalizedSteps);
      const sig = `${run.id}:${next.mode}:${next.nodes.size}:${next.edges.size}:${next.stages.length}`;
      if (this.lastSig === sig) return;
      this.lastSig = sig;
      this.run = run;
      this.data = next;
      this.mode = next.mode;
      this.activeStage = null;
      this.selectedNodeId = null;
      this.expandedNeighbors.clear();
      this.coreOnly = next.mode === "diff" && next.edges.size > 48;
      this.btnCoreOnly.hidden = next.mode !== "diff";
      this.btnCoreOnly.classList.toggle("active", this.coreOnly);

      if (next.nodes.size === 0) {
        this.root.hidden = true;
        return;
      }
      this.root.hidden = false;
      this.titleEl.textContent =
        next.mode === "diff" ? "本次夜间改图 · L2/L1/L0 层级演化结构" : "本次调用 · L2/L1/L0 层级召回结构";

      this.renderStageBar();
      this.renderLegend();
      this.rebuildScene(true);
      this.renderInspector();
      this.hydrateMissingLabels();
    }

    syncStep(stepId) {
      if (!this.data || !stepId) return;
      if (this.data.stepToStage.has(stepId)) {
        const idx = this.data.stepToStage.get(stepId);
        if (this.activeStage !== idx) {
          this.activeStage = idx;
          this.renderStageBar();
          this.draw();
        }
      }
    }

    setLayout(mode) {
      if (this.layoutMode === mode) return;
      this.layoutMode = mode;
      this.btnHier.classList.toggle("active", mode === "hierarchy");
      this.btnFlow.classList.toggle("active", mode === "flow");
      this.computePositions();
      this.fit();
      this.draw();
    }

    toggleCoreOnly() {
      this.coreOnly = !this.coreOnly;
      this.btnCoreOnly.classList.toggle("active", this.coreOnly);
      this.rebuildScene(true);
    }

    async toggleBackbone() {
      if (this.showBackbone) {
        this.showBackbone = false;
        this.btnBackbone.classList.remove("active");
        this.rebuildScene(true);
        return;
      }
      if (!this.backboneData && this.helpers.fetchBackbone) {
        this.btnBackbone.disabled = true;
        this.btnBackbone.textContent = "加载全网骨架…";
        try {
          this.backboneData = await this.helpers.fetchBackbone();
        } finally {
          this.btnBackbone.disabled = false;
          this.btnBackbone.textContent = "叠加全网骨架";
        }
      }
      if (!this.backboneData) return;
      this.showBackbone = true;
      this.btnBackbone.classList.add("active");
      this.rebuildScene(true);
    }

    async expandNodeNeighbors(nodeId) {
      if (!nodeId || !this.helpers.fetchNeighbors) return;
      if (this.expandedNeighbors.has(nodeId)) {
        this.expandedNeighbors.delete(nodeId);
        this.rebuildScene(false);
        this.renderInspector();
        return;
      }
      const data = await this.helpers.fetchNeighbors(nodeId);
      if (!data) return;
      this.expandedNeighbors.set(nodeId, data);
      this.rebuildScene(true);
      this.renderInspector();
    }

    openInStarMap() {
      if (!this.data || !this.helpers.openInStarMap) return;
      const runNodes = [...this.data.nodes.values()].map((n) => ({
        key: n.id,
        id: n.id,
        kind: n.kind || "episode",
        label: n.label || n.id,
        title: n.label || n.id,
      }));
      const runEdges = [...this.data.edges.values()].map((e) => ({
        source_key: e.src,
        target_key: e.dst,
        relation: e.rel,
        slot: e.bin,
        active: e.active,
      }));
      this.helpers.openInStarMap(this.selectedNodeId, { nodes: runNodes, edges: runEdges }, this.run?.id);
    }

    async hydrateMissingLabels() {
      if (!this.data || !this.helpers.fetchNode) return;
      const seq = ++this.hydrateSeq;
      const missing = [...this.data.nodes.values()]
        .filter((n) => (!n.label || !n.kind) && !this.hydrated.has(n.id))
        .slice(0, 36);
      if (!missing.length) return;
      const queue = [...missing];
      let layerChanged = false;
      const worker = async () => {
        while (queue.length && seq === this.hydrateSeq) {
          const n = queue.shift();
          this.hydrated.add(n.id);
          try {
            const detail = await this.helpers.fetchNode(n.id);
            if (!detail || seq !== this.hydrateSeq) continue;
            if (detail.summary) n.body = detail.summary;
            if (detail.summary || detail.title) n.label = detail.summary || detail.title;
            if (detail.kind) n.kind = detail.kind;
            const nextLayer = inferLayer(n.id, n.region, n.kind);
            if (nextLayer !== n.layer) {
              n.layer = nextLayer;
              layerChanged = true;
            }
            if (detail.revision != null) n.revision = detail.revision;
            if (detail.status) n.status = detail.status;
            const rn = this.nodeMap.get(n.id);
            if (rn) {
              rn.shortLabel = shortTitle(n.label, n.id);
              rn.fullLabel = n.label || n.id;
              rn.kind = n.kind;
              rn.layer = n.layer;
              rn.revision = n.revision;
            }
          } catch {
            /* ignore unavailable */
          }
        }
      };
      await Promise.all(Array.from({ length: Math.min(5, queue.length) }, worker));
      if (seq === this.hydrateSeq) {
        if (layerChanged) {
          this.computePositions();
          this.fit();
        }
        this.updateStats();
        this.draw();
        this.renderInspector();
      }
    }

    renderStageBar() {
      this.stageBar.replaceChildren();
      if (!this.data || this.data.stages.length <= 1) {
        this.stageBar.hidden = true;
        return;
      }
      this.stageBar.hidden = false;
      this.stageBar.append(
        btn("全过程", () => {
          this.activeStage = null;
          this.renderStageBar();
          this.draw();
        }, `rg-stage-btn${this.activeStage === null ? " active" : ""}`)
      );
      for (const st of this.data.stages) {
        this.stageBar.append(
          btn(st.label, () => {
            this.activeStage = st.index;
            this.renderStageBar();
            this.draw();
          }, `rg-stage-btn${this.activeStage === st.index ? " active" : ""}`)
        );
      }
    }

    renderLegend() {
      this.legend.replaceChildren();
      const items =
        this.mode === "diff"
          ? [
              ["hex", "六边形=L2高层"],
              ["circle", "圆形=L1经历"],
              ["square", "方形=L0原话"],
              ["added", "新增"],
              ["revised", "修订"],
              ["vertical", "跨层支撑"],
              ["deactivated", "失活/移除(虚线)"],
            ]
          : [
              ["hex", "六边形=L2高层"],
              ["circle", "圆形=L1经历"],
              ["square", "方形=L0原话"],
              ["read", "金环=已read"],
              ["vertical", "蓝=跨层支撑"],
              ["far", "琥珀=跨期桥"],
              ["negative", "玫红=纠偏限制"],
              ["ghost", "虚线=全网未走邻域"],
            ];
      for (const [k, label] of items) {
        const chip = el("span", null, "rg-leg-item");
        chip.append(el("i", null, `rg-dot d-${k}`), el("span", label));
        this.legend.append(chip);
      }
    }

    rebuildScene(resetLayout) {
      if (!this.data) return;
      const nMap = new Map();
      const eMap = new Map();

      let backboneOverlap = 0;
      if (this.showBackbone && this.backboneData) {
        for (const bn of this.backboneData.nodes || []) {
          const id = bn.id || bn.key;
          if (!id) continue;
          if (this.data.nodes.has(id)) backboneOverlap += 1;
          const reg = parseRegion(id, bn.kind);
          const layer = inferLayer(id, reg, bn.kind);
          nMap.set(id, {
            id,
            region: reg,
            kind: bn.kind || "",
            layer,
            shortLabel: shortTitle(bn.label || bn.title, id),
            fullLabel: bn.label || bn.title || id,
            inRun: false,
            overlay: true,
            ghost: false,
            backbone: true,
            deg: 0,
            r: layer === "L2" ? 5.5 : 4.2,
            x: 0,
            y: 0,
          });
        }
        for (const be of this.backboneData.edges || []) {
          const key = `${be.source_key}\u0000${be.target_key}\u0000${be.relation || ""}`;
          eMap.set(key, {
            key,
            src: be.source_key,
            dst: be.target_key,
            rel: be.relation || "",
            bin: be.slot || "inside",
            active: be.active !== false,
            inRun: false,
            backbone: true,
            ghost: false,
          });
        }
      }

      const skipNode = (n) => {
        if (!this.coreOnly || this.mode !== "diff") return false;
        if (n.diffKind) return false;
        return n.layer === "L0" && !n.roles.has("basis");
      };

      const skipEdge = (e) => {
        if (!this.coreOnly || this.mode !== "diff") return false;
        if (["same_l1", "adjacent"].includes(e.rel)) return true;
        if (e.src.startsWith("E|") && e.dst.startsWith("E|")) return true;
        return false;
      };

      for (const n of this.data.nodes.values()) {
        if (skipNode(n)) continue;
        const prev = this.nodeMap.get(n.id);
        const baseR = n.layer === "L2" ? 9.5 : n.layer === "L1" ? 7.5 : 6.2;
        nMap.set(n.id, {
          ...n,
          shortLabel: shortTitle(n.label, n.id),
          fullLabel: n.label || n.id,
          inRun: true,
          overlay: false,
          ghost: false,
          backbone: Boolean(nMap.get(n.id)?.backbone),
          deg: 0,
          r: n.wasRead || n.diffKind === "revised" ? baseR + 1.5 : baseR,
          x: prev ? prev.x : 0,
          y: prev ? prev.y : 0,
        });
      }

      for (const e of this.data.edges.values()) {
        if (skipEdge(e)) continue;
        if (!nMap.has(e.src) || !nMap.has(e.dst)) continue;
        eMap.set(e.key, { ...e, inRun: true, ghost: false, backbone: false });
      }

      for (const [anchorId, g] of this.expandedNeighbors.entries()) {
        for (const gn of g.nodes || []) {
          const id = gn.id || gn.key;
          if (!id || nMap.has(id)) continue;
          const reg = parseRegion(id, gn.kind);
          const layer = inferLayer(id, reg, gn.kind);
          nMap.set(id, {
            id,
            region: reg,
            kind: gn.kind || "",
            layer,
            shortLabel: shortTitle(gn.label || gn.title, id),
            fullLabel: gn.label || gn.title || id,
            inRun: false,
            overlay: true,
            ghost: true,
            backbone: false,
            anchorId,
            deg: 0,
            r: layer === "L2" ? 6.5 : 5.2,
            x: 0,
            y: 0,
          });
        }
        for (const ge of g.edges || []) {
          const key = `${ge.source_key}\u0000${ge.target_key}\u0000${ge.relation || ""}`;
          if (eMap.has(key)) continue;
          if (!nMap.has(ge.source_key) || !nMap.has(ge.target_key)) continue;
          eMap.set(key, {
            key,
            src: ge.source_key,
            dst: ge.target_key,
            rel: ge.relation || "",
            bin: ge.slot || "inside",
            active: ge.active !== false,
            inRun: false,
            ghost: true,
            backbone: false,
            anchorId,
          });
        }
      }

      this.nodeMap = nMap;
      this.renderNodes = [...nMap.values()];
      this.renderEdges = [...eMap.values()];
      for (const e of this.renderEdges) {
        const a = nMap.get(e.src);
        const b = nMap.get(e.dst);
        if (a) a.deg += 1;
        if (b) b.deg += 1;
        e.dirClass = edgeDirectionClass(a?.layer, b?.layer, e.rel, e.bin);
      }

      this.backboneOverlap = backboneOverlap;
      this.updateStats();

      this.resize();
      if (resetLayout) {
        this.computePositions();
        this.fit();
      }
      this.draw();
    }

    updateStats() {
      if (!this.data) return;
      const runNodes = [...this.data.nodes.values()];
      const lc = { L2: 0, L1: 0, L0: 0 };
      for (const n of runNodes) lc[n.layer] = (lc[n.layer] || 0) + 1;
      const runEdges = this.renderEdges.filter((e) => e.inRun);
      const vertCnt = runEdges.filter((e) => e.dirClass === "vertical").length;
      const farCnt = runEdges.filter((e) => e.dirClass === "far").length;
      const negCnt = runEdges.filter((e) => e.dirClass === "negative").length;

      const parts = [
        `L2高层:${lc.L2} · L1经历:${lc.L1} · L0原话:${lc.L0}`,
        `跨层边:${vertCnt} · 跨期桥:${farCnt} · 负向边:${negCnt}`,
      ];
      if (this.mode === "diff") {
        const revCnt = runNodes.filter((n) => n.diffKind === "revised").length;
        const addCnt = runNodes.filter((n) => n.diffKind === "added").length;
        parts.push(`新增 ${addCnt} / 修订 ${revCnt}`);
      } else {
        const readCnt = runNodes.filter((n) => n.wasRead).length;
        if (readCnt) parts.push(`已read:${readCnt}`);
      }
      if (this.showBackbone && this.backboneData) {
        parts.push(`全网骨架命中 ${this.backboneOverlap || 0}/${(this.backboneData.nodes || []).length}`);
      }
      if (this.expandedNeighbors.size) {
        parts.push(`叠加未走邻域 +${this.renderNodes.filter((n) => n.ghost).length}`);
      }
      this.statsEl.textContent = parts.join(" · ");
    }

    computePositions() {
      const nodes = this.renderNodes;
      if (!nodes.length) return;

      if (this.layoutMode === "flow") {
        // Left-to-right execution stages, vertically stratified by L2 (top) -> L1 (mid) -> L0 (bottom)!
        const cols = new Map();
        for (const n of nodes) {
          let ck;
          if (!n.inRun && n.backbone) ck = -1;
          else if (!n.inRun && n.ghost) ck = 99;
          else if (this.mode === "diff") ck = n.diffKind === "added" ? 1 : n.diffKind === "revised" ? 2 : 0;
          else if (n.firstStage === 0) ck = n.roles.has("seed") ? 0 : Math.min(2, n.hop || 1);
          else ck = 2 + n.firstStage;
          if (!cols.has(ck)) cols.set(ck, []);
          cols.get(ck).push(n);
        }
        const sortedCols = [...cols.keys()].sort((a, b) => a - b);
        const spacingX = 215;
        const startX = -((sortedCols.length - 1) * spacingX) / 2;
        this.flowColumns = sortedCols.map((ck, idx) => {
          const list = cols.get(ck);
          const x = startX + idx * spacingX;
          for (const layerKey of ["L2", "L1", "L0"]) {
            const band = LAYER_META[layerKey];
            const sub = list.filter((n) => n.layer === layerKey).sort((a, b) => Number(b.inRun) - Number(a.inRun) || b.deg - a.deg);
            const perRow = ck === -1 ? 5 : Math.min(4, Math.max(2, Math.ceil(Math.sqrt(sub.length))));
            const rows = Math.max(1, Math.ceil(sub.length / perRow));
            const stepY = Math.min(28, Math.max(15, (band.h - 32) / Math.max(1, rows)));
            const stepX = Math.min(38, Math.max(18, 168 / Math.max(1, perRow)));
            sub.forEach((n, i) => {
              const r = Math.floor(i / perRow);
              const c = i % perRow;
              const rowLen = Math.min(perRow, sub.length - r * perRow);
              n.x = x + (c - (rowLen - 1) / 2) * stepX;
              n.y = band.y - band.h / 2 + 30 + r * stepY;
            });
          }
          let label = "";
          if (ck === -1) label = "全网骨架";
          else if (ck === 99) label = "全网未走邻域";
          else if (this.mode === "diff") label = ["原话/依据", "新增节点", "同址修订"][ck] || `阶段 ${ck}`;
          else if (ck === 0) label = "初始种子";
          else if (ck <= 2) label = `初始扩散 H${ck}`;
          else label = `第 ${ck - 2} 轮查图`;
          return { x, label };
        });
        return;
      }

      // DEFAULT: HIERARCHY LAYOUT (Vertical = L2 -> L1 -> L0, Horizontal = Domain M | S | K with barycenter alignment!)
      this.flowColumns = [];
      const domainX = { M: -275, S: 0, K: 275, E: 0 };
      const domainW = { M: 240, S: 240, K: 240, E: 740 };

      // Pass 1: Place L2 nodes grouped cleanly by domain (M left, S center, K right)
      const byLayer = { L2: [], L1: [], L0: [] };
      for (const n of nodes) (byLayer[n.layer] || byLayer.L1).push(n);

      const placeRowBand = (list, yCenter, bandH, getTargetX, maxSpan) => {
        if (!list.length) return;
        list.sort((a, b) => getTargetX(a) - getTargetX(b) || Number(b.inRun) - Number(a.inRun) || b.deg - a.deg);
        const maxPerRow = Math.max(6, Math.floor(maxSpan / 48));
        const rowCount = Math.min(3, Math.max(1, Math.ceil(list.length / maxPerRow)));
        const headerPad = 46;
        const usableH = Math.max(24, bandH - headerPad - 20);
        const rowGap = rowCount > 1 ? usableH / (rowCount - 1) : 0;
        const topY = yCenter - bandH / 2 + headerPad;
        list.forEach((n, i) => {
          const row = i % rowCount;
          const col = Math.floor(i / rowCount);
          const colsInRow = Math.ceil((list.length - row) / rowCount);
          const frac = colsInRow <= 1 ? 0.5 : col / (colsInRow - 1);
          const anchor = getTargetX(n);
          const spread = Math.min(maxSpan, Math.max(120, colsInRow * 44));
          n.x = anchor * 0.45 + ((frac - 0.5) * spread) * 0.55;
          n.y = topY + row * rowGap;
        });
      };

      // Place L2 strictly inside its 3 domain columns (M | S | K) below header + sub-column label
      for (const reg of ["M", "S", "K"]) {
        const sub = byLayer.L2.filter((n) => n.region === reg).sort(
          (a, b) => Number(b.inRun) - Number(a.inRun) || b.deg - a.deg
        );
        const cx = domainX[reg];
        const w = domainW[reg] - 32;
        const rowCount = Math.min(3, Math.max(1, Math.ceil(sub.length / 6)));
        const band = LAYER_META.L2;
        const topY = band.y - band.h / 2 + 56;
        const gapY = rowCount > 1 ? (band.h - 74) / (rowCount - 1) : 0;
        sub.forEach((n, i) => {
          const rowItems = Math.ceil(sub.length / rowCount);
          const row = Math.floor(i / rowItems);
          const col = i % rowItems;
          const frac = rowItems <= 1 ? 0.5 : col / (rowItems - 1);
          n.x = cx + (frac - 0.5) * w;
          n.y = topY + Math.min(rowCount - 1, row) * gapY;
        });
      }

      // Build neighbor lookup for barycenter alignment of L1 under L2, and L0 under L1+L2
      const adj = new Map();
      for (const e of this.renderEdges) {
        if (!adj.has(e.src)) adj.set(e.src, []);
        if (!adj.has(e.dst)) adj.set(e.dst, []);
        adj.get(e.src).push(e.dst);
        adj.get(e.dst).push(e.src);
      }

      const barycenterX = (n, higherLayers) => {
        const nbs = (adj.get(n.id) || [])
          .map((id) => this.nodeMap.get(id))
          .filter((other) => other && higherLayers.has(other.layer));
        if (nbs.length) return nbs.reduce((acc, o) => acc + o.x, 0) / nbs.length;
        return domainX[n.region] ?? 0;
      };

      // Pass 2: Place L1 aligned under connected L2 parents (falling back to M left / S right)
      placeRowBand(byLayer.L1, LAYER_META.L1.y, LAYER_META.L1.h, (n) => barycenterX(n, new Set(["L2"])), 780);

      // Pass 3: Place L0 aligned directly under connected L1/L2 nodes
      placeRowBand(byLayer.L0, LAYER_META.L0.y, LAYER_META.L0.h, (n) => barycenterX(n, new Set(["L2", "L1"])), 780);

      // Gentle horizontal de-overlap within each layer (staying cleanly below band headers)
      for (let iter = 0; iter < 18; iter++) {
        for (const layerKey of ["L2", "L1", "L0"]) {
          const band = LAYER_META[layerKey];
          const minY = band.y - band.h / 2 + (layerKey === "L2" ? 54 : 44);
          const maxY = band.y + band.h / 2 - 14;
          const list = byLayer[layerKey];
          for (let i = 0; i < list.length; i++) {
            for (let j = i + 1; j < list.length; j++) {
              const a = list[i];
              const b = list[j];
              const dx = b.x - a.x || 0.5;
              const dy = b.y - a.y || 0.2;
              const dist = Math.hypot(dx, dy);
              const minD = a.inRun && b.inRun ? 32 : 18;
              if (dist < minD) {
                const push = ((minD - dist) / dist) * 0.36;
                a.x -= dx * push;
                b.x += dx * push;
                a.y = Math.max(minY, Math.min(maxY, a.y - dy * push * 0.4));
                b.y = Math.max(minY, Math.min(maxY, b.y + dy * push * 0.4));
              }
            }
          }
        }
      }
    }

    resize() {
      if (!this.stageWrap || !this.canvas) return;
      const rect = this.stageWrap.getBoundingClientRect?.() || { width: 760, height: 460 };
      const w = Math.max(320, Math.floor(rect.width || 760));
      const h = Math.max(320, Math.floor(rect.height || 460));
      this.dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.width = w;
      this.height = h;
      this.canvas.width = Math.floor(w * this.dpr);
      this.canvas.height = Math.floor(h * this.dpr);
    }

    fit() {
      if (!this.renderNodes.length) return;
      if (this.layoutMode === "hierarchy") {
        const spanX = 900;
        const spanY = 535;
        this.cam.x = 0;
        this.cam.y = 4;
        this.cam.zoom = Math.max(0.42, Math.min(1.25, Math.min(this.width / spanX, this.height / spanY)));
        return;
      }
      const list = this.renderNodes;
      let minX = Infinity,
        maxX = -Infinity,
        minY = Infinity,
        maxY = -Infinity;
      for (const n of list) {
        if (n.x < minX) minX = n.x;
        if (n.x > maxX) maxX = n.x;
        if (n.y < minY) minY = n.y;
        if (n.y > maxY) maxY = n.y;
      }
      const spanX = Math.max(300, maxX - minX + 160);
      const spanY = Math.max(320, maxY - minY + 130);
      this.cam.x = (minX + maxX) / 2;
      this.cam.y = (minY + maxY) / 2 + 8;
      this.cam.zoom = Math.max(0.35, Math.min(1.4, Math.min(this.width / spanX, this.height / spanY)));
    }

    worldToScreen(wx, wy) {
      return {
        x: (wx - this.cam.x) * this.cam.zoom + this.width / 2,
        y: (wy - this.cam.y) * this.cam.zoom + this.height / 2,
      };
    }

    screenToWorld(sx, sy) {
      return {
        x: (sx - this.width / 2) / this.cam.zoom + this.cam.x,
        y: (sy - this.height / 2) / this.cam.zoom + this.cam.y,
      };
    }

    nodeVisibleAtStage(n) {
      if (!n.inRun) return true;
      if (this.activeStage == null) return true;
      return n.firstStage <= this.activeStage;
    }

    edgeVisibleAtStage(e) {
      if (!e.inRun) return true;
      if (this.activeStage == null) return true;
      return e.stage <= this.activeStage;
    }

    draw() {
      const ctx = this.ctx;
      if (!ctx) return;
      const p = this.palette();
      ctx.save();
      ctx.scale(this.dpr, this.dpr);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, this.width, this.height);

      // Draw 3 horizontal abstraction bands (always visible in BOTH hierarchy & flow views!)
      const bandLeft = -425;
      const bandWidth = 850;
      const bandColors = { L2: p.bandL2, L1: p.bandL1, L0: p.bandL0 };
      const layerCounts = { L2: 0, L1: 0, L0: 0 };
      for (const n of this.renderNodes) {
        if (n.inRun && this.nodeVisibleAtStage(n)) layerCounts[n.layer] = (layerCounts[n.layer] || 0) + 1;
      }

      for (const key of ["L2", "L1", "L0"]) {
        const b = LAYER_META[key];
        const topLeft = this.worldToScreen(bandLeft, b.y - b.h / 2);
        const botRight = this.worldToScreen(bandLeft + bandWidth, b.y + b.h / 2);
        const bw = botRight.x - topLeft.x;
        const bh = botRight.y - topLeft.y;
        ctx.save();
        ctx.fillStyle = bandColors[key];
        ctx.strokeStyle = p.bandLine;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(topLeft.x, topLeft.y, bw, bh, 10);
        ctx.fill();
        ctx.stroke();

        // Layer badge & subtitle in top-left of band (dynamically spaced)
        ctx.fillStyle = p.bandTitle;
        ctx.font = "700 11px system-ui, -apple-system, sans-serif";
        const headerText = `${b.title} (${layerCounts[key]})`;
        ctx.fillText(headerText, topLeft.x + 10, topLeft.y + 15);
        const headerW = ctx.measureText(headerText).width;
        ctx.fillStyle = p.bandSub;
        ctx.font = "500 10px system-ui, -apple-system, sans-serif";
        ctx.fillText(b.sub, topLeft.x + 20 + headerW, topLeft.y + 15);
        ctx.restore();
      }

      // Sub-domain vertical guides in hierarchy mode (M | S | K inside L2)
      if (this.layoutMode === "hierarchy") {
        const b2 = LAYER_META.L2;
        const y0 = this.worldToScreen(0, b2.y - b2.h / 2 + 22).y;
        const y1 = this.worldToScreen(0, b2.y + b2.h / 2 - 4).y;
        ctx.save();
        ctx.strokeStyle = p.colLine;
        ctx.setLineDash([3, 4]);
        for (const divX of [-138, 138]) {
          const sx = this.worldToScreen(divX, 0).x;
          ctx.beginPath();
          ctx.moveTo(sx, y0);
          ctx.lineTo(sx, y1);
          ctx.stroke();
        }
        ctx.setLineDash([]);
        ctx.font = "700 10px system-ui, -apple-system, sans-serif";
        ctx.textAlign = "center";
        for (const [reg, cx] of [["M", -275], ["S", 0], ["K", 275]]) {
          const sx = this.worldToScreen(cx, 0).x;
          ctx.fillStyle = p[reg];
          ctx.fillText(REGION_META[reg].name, sx, y0 + 10);
        }
        ctx.restore();
      } else if (this.flowColumns?.length) {
        ctx.save();
        ctx.font = "700 10.5px system-ui, -apple-system, sans-serif";
        ctx.textAlign = "center";
        for (const col of this.flowColumns) {
          const sx = this.worldToScreen(col.x, 0).x;
          ctx.strokeStyle = p.colLine;
          ctx.setLineDash([3, 5]);
          ctx.beginPath();
          ctx.moveTo(sx, 20);
          ctx.lineTo(sx, this.height - 30);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = p.bandTitle;
          ctx.fillText(col.label, sx, 14);
        }
        ctx.restore();
      }

      const focusId = this.hoverNodeId || this.selectedNodeId;
      const connectedToFocus = new Set();
      if (focusId) {
        connectedToFocus.add(focusId);
        for (const e of this.renderEdges) {
          if (e.src === focusId) connectedToFocus.add(e.dst);
          if (e.dst === focusId) connectedToFocus.add(e.src);
        }
      }

      // Draw edges: backbone -> ghost -> run edges
      const orderedEdges = [...this.renderEdges].sort((a, b) => Number(a.inRun) - Number(b.inRun));
      for (const e of orderedEdges) {
        const a = this.nodeMap.get(e.src);
        const b = this.nodeMap.get(e.dst);
        if (!a || !b) continue;
        const vis = this.edgeVisibleAtStage(e);
        const p1 = this.worldToScreen(a.x, a.y);
        const p2 = this.worldToScreen(b.x, b.y);
        const isFresh = this.activeStage != null && e.inRun && e.stage === this.activeStage;
        const isFocus = focusId && (e.src === focusId || e.dst === focusId);

        let stroke = p.lateral;
        let width = 1.25;
        let dash = [];
        let alpha = vis ? 0.78 : 0.08;

        if (!e.inRun && e.backbone) {
          stroke = p.backboneEdge;
          width = 1;
          alpha = focusId && !isFocus ? 0.2 : 0.65;
        } else if (!e.inRun && e.ghost) {
          stroke = e.active ? p.ghostEdge : p.ghostDead;
          width = 1.25;
          dash = e.active ? [5, 4] : [2, 3];
          alpha = focusId && !isFocus ? 0.2 : 0.92;
        } else {
          if (e.action === "removed") {
            stroke = p.removed;
            dash = [4, 3];
          } else if (e.action === "deactivated" || !e.active) {
            stroke = p.deactivated;
            dash = [3, 3];
          } else if (e.dirClass === "negative") {
            stroke = p.negative;
            width = 2.0;
          } else if (e.dirClass === "far") {
            stroke = p.far;
            width = 2.0;
          } else if (e.dirClass === "vertical") {
            stroke = p.vertical;
            width = 1.55;
          } else {
            stroke = p.lateral;
            width = 1.2;
          }
          if (isFresh) width += 0.85;
          if (focusId && !isFocus) alpha = 0.12;
          else if (isFocus) {
            alpha = 1;
            width += 0.75;
          }
        }

        ctx.save();
        ctx.globalAlpha = alpha;
        ctx.strokeStyle = stroke;
        ctx.lineWidth = width;
        ctx.setLineDash(dash);

        const mx = (p1.x + p2.x) / 2;
        const my = (p1.y + p2.y) / 2;
        const dx = p2.x - p1.x;
        const dy = p2.y - p1.y;
        const len = Math.hypot(dx, dy) || 1;
        // Same-layer edges arch gently upward so they stand out from vertical cross-layer edges
        const isSameLayer = a.layer === b.layer;
        const cx = isSameLayer ? mx : mx - (dy / len) * Math.min(20, len * 0.08);
        const cy = isSameLayer ? my - Math.min(30, Math.max(12, Math.abs(dx) * 0.14)) : my + (dx / len) * Math.min(18, len * 0.08);

        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.quadraticCurveTo(cx, cy, p2.x, p2.y);
        ctx.stroke();

        if ((e.inRun && vis) || isFocus) {
          const t = 0.86;
          const ax = (1 - t) * (1 - t) * p1.x + 2 * (1 - t) * t * cx + t * t * p2.x;
          const ay = (1 - t) * (1 - t) * p1.y + 2 * (1 - t) * t * cy + t * t * p2.y;
          const tx = 2 * (1 - t) * (cx - p1.x) + 2 * t * (p2.x - cx);
          const ty = 2 * (1 - t) * (cy - p1.y) + 2 * t * (p2.y - cy);
          const ang = Math.atan2(ty, tx);
          const sz = isFocus ? 7 : 5.2;
          ctx.setLineDash([]);
          ctx.fillStyle = stroke;
          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(ax - sz * Math.cos(ang - 0.45), ay - sz * Math.sin(ang - 0.45));
          ctx.lineTo(ax - sz * Math.cos(ang + 0.45), ay - sz * Math.sin(ang + 0.45));
          ctx.closePath();
          ctx.fill();
        }
        ctx.restore();
      }

      // Draw nodes with distinct geometry per abstraction layer: L2=hexagon, L1=circle, L0=square
      const orderedNodes = [...this.renderNodes].sort((a, b) => Number(a.inRun) - Number(b.inRun));
      for (const n of orderedNodes) {
        const s = this.worldToScreen(n.x, n.y);
        const vis = this.nodeVisibleAtStage(n);
        const isSel = n.id === this.selectedNodeId;
        const isHov = n.id === this.hoverNodeId;
        const isFresh = this.activeStage != null && n.inRun && n.stages?.has(this.activeStage);
        const dimmed = (focusId && !connectedToFocus.has(n.id)) || !vis;
        const shape = n.layer === "L2" ? "hex" : n.layer === "L0" ? "square" : "circle";

        let fill = p[n.region] || p.M;
        if (!n.inRun && n.backbone) fill = p.backboneNode;
        else if (!n.inRun && n.ghost) fill = p.ghostNode;
        else if (this.mode === "diff" && n.diffKind) fill = p[n.diffKind] || fill;

        const r = Math.max(3.5, n.r * Math.min(1.22, Math.max(0.78, this.cam.zoom)));
        ctx.save();
        ctx.globalAlpha = dimmed ? 0.14 : 1;

        if (isFresh && !dimmed) {
          drawShape(ctx, shape, s.x, s.y, r + 5);
          ctx.fillStyle = fill;
          ctx.globalAlpha = 0.22;
          ctx.fill();
          ctx.globalAlpha = 1;
        }

        drawShape(ctx, shape, s.x, s.y, r);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.lineWidth = isSel || isHov ? 2.4 : 1.3;
        ctx.strokeStyle = isSel || isHov ? p.selectRing : p.nodeStroke;
        ctx.stroke();

        if (n.inRun && n.wasRead) {
          drawShape(ctx, shape, s.x, s.y, r + 3.2);
          ctx.strokeStyle = p.readRing;
          ctx.lineWidth = 1.8;
          ctx.stroke();
        }
        ctx.restore();
      }

      // Draw non-overlapping label pills (never covering band headers or bottom legend)
      ctx.save();
      ctx.font = "600 10.5px system-ui, -apple-system, sans-serif";
      const labelTargets = orderedNodes.filter((n) => {
        if (!this.nodeVisibleAtStage(n)) return false;
        if (n.id === this.selectedNodeId || n.id === this.hoverNodeId) return true;
        if (focusId && connectedToFocus.has(n.id)) return true;
        if (!n.inRun) return false;
        if (n.layer === "L2") return true;
        return n.wasRead || n.roles?.has("seed") || Boolean(n.diffKind) || n.deg >= 2;
      });
      const placed = [];
      for (const n of labelTargets.slice(0, 38)) {
        const s = this.worldToScreen(n.x, n.y);
        const text = n.shortLabel;
        const tw = ctx.measureText(text).width + 10;
        const th = 16;
        const lx = Math.max(8, Math.min(this.width - tw - 8, s.x - tw / 2));
        const ly = s.y + n.r + 4;
        const hi = n.id === this.selectedNodeId || n.id === this.hoverNodeId;
        if (!hi && (ly < 24 || ly + th > this.height - 32)) continue;
        if (!hi && placed.some((b) => !(lx + tw + 6 < b.x || lx - 6 > b.x + b.w || ly + th + 4 < b.y || ly - 4 > b.y + b.h))) {
          continue;
        }
        placed.push({ x: lx, y: ly, w: tw, h: th });
        ctx.fillStyle = p.pillBg;
        ctx.strokeStyle = hi ? p[n.region] || p.selectRing : p.pillBorder;
        ctx.lineWidth = hi ? 1.5 : 1;
        ctx.beginPath();
        ctx.roundRect(lx, ly, tw, th, 4);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = p.pillText;
        ctx.fillText(text, lx + 5, ly + 11.5);
      }
      ctx.restore();
      ctx.restore();
    }

    hitTest(sx, sy) {
      const w = this.screenToWorld(sx, sy);
      let best = null;
      let bestDist = Infinity;
      const pad = 9 / this.cam.zoom;
      for (const n of this.renderNodes) {
        if (!this.nodeVisibleAtStage(n)) continue;
        const d = Math.hypot(w.x - n.x, w.y - n.y);
        if (d <= n.r + pad && d < bestDist) {
          best = n;
          bestDist = d;
        }
      }
      return best;
    }

    showTooltip(n, sx, sy) {
      if (!n) {
        this.tooltip.hidden = true;
        return;
      }
      this.tooltip.replaceChildren();
      const head = el("div", null, "rg-tt-head");
      head.append(
        el("span", n.layer, `rg-layer-pill l-${n.layer.toLowerCase()}`),
        el("span", n.region, `reg-tag r-${n.region.toLowerCase()}`),
        el("span", KIND_LABELS[n.kind] || n.kind || (n.ghost ? "全网未走邻居" : "节点"), "kind-tag")
      );
      if (n.wasRead) head.append(el("span", "已read全文", "rg-tag-gold"));
      if (n.diffKind) head.append(el("span", DIFF_LABELS[n.diffKind], `rg-tag-${n.diffKind}`));
      if (n.ghost) head.append(el("span", "本次未走到", "rg-tag-muted"));
      this.tooltip.append(
        head,
        el("div", n.id, "rg-tt-id"),
        el("div", (n.fullLabel || "").slice(0, 120) + ((n.fullLabel || "").length > 120 ? "…" : ""), "rg-tt-body"),
        el("div", "单击查看详情与跨层依据 · 双击叠加全网 1 跳邻域", "rg-tt-hint")
      );
      this.tooltip.style.left = `${Math.min(this.width - 280, Math.max(10, sx + 14))}px`;
      this.tooltip.style.top = `${Math.min(this.height - 120, Math.max(10, sy + 14))}px`;
      this.tooltip.hidden = false;
    }

    bindCanvasEvents() {
      const xy = (e) => {
        const r = this.canvas.getBoundingClientRect();
        return { sx: e.clientX - r.left, sy: e.clientY - r.top };
      };
      this.canvas.addEventListener("pointerdown", (e) => {
        const { sx, sy } = xy(e);
        this.moved = false;
        const hit = this.hitTest(sx, sy);
        if (hit) this.dragNode = hit;
        else {
          this.panStart = { sx, sy, cx: this.cam.x, cy: this.cam.y };
          this.canvas.classList.add("dragging");
        }
      });
      this.canvas.addEventListener("pointermove", (e) => {
        const { sx, sy } = xy(e);
        if (this.dragNode) {
          const w = this.screenToWorld(sx, sy);
          if (Math.hypot(w.x - this.dragNode.x, w.y - this.dragNode.y) > 2) this.moved = true;
          this.dragNode.x = w.x;
          this.dragNode.y = w.y;
          this.showTooltip(null);
          this.draw();
          return;
        }
        if (this.panStart) {
          const dx = sx - this.panStart.sx;
          const dy = sy - this.panStart.sy;
          if (Math.hypot(dx, dy) > 3) this.moved = true;
          this.cam.x = this.panStart.cx - dx / this.cam.zoom;
          this.cam.y = this.panStart.cy - dy / this.cam.zoom;
          this.showTooltip(null);
          this.draw();
          return;
        }
        const hit = this.hitTest(sx, sy);
        const nextId = hit ? hit.id : null;
        this.canvas.classList.toggle("pointer", Boolean(hit));
        this.showTooltip(hit, sx, sy);
        if (nextId !== this.hoverNodeId) {
          this.hoverNodeId = nextId;
          this.draw();
        }
      });
      const finish = (e) => {
        const { sx, sy } = xy(e);
        const target = this.dragNode;
        const moved = this.moved;
        this.dragNode = null;
        this.panStart = null;
        this.canvas.classList.remove("dragging");
        if (!moved) {
          const hit = target || this.hitTest(sx, sy);
          this.selectedNodeId = hit ? hit.id : null;
          this.draw();
          this.renderInspector();
        }
      };
      this.canvas.addEventListener("pointerup", finish);
      this.canvas.addEventListener("pointerleave", () => {
        this.dragNode = null;
        this.panStart = null;
        this.hoverNodeId = null;
        this.canvas.classList.remove("dragging", "pointer");
        this.showTooltip(null);
        this.draw();
      });
      this.canvas.addEventListener("dblclick", (e) => {
        const { sx, sy } = xy(e);
        const hit = this.hitTest(sx, sy);
        if (hit) {
          this.selectedNodeId = hit.id;
          this.expandNodeNeighbors(hit.id);
        }
      });
      this.canvas.addEventListener(
        "wheel",
        (e) => {
          e.preventDefault();
          const { sx, sy } = xy(e);
          const before = this.screenToWorld(sx, sy);
          const factor = e.deltaY < 0 ? 1.15 : 0.87;
          this.cam.zoom = Math.max(0.28, Math.min(3.6, this.cam.zoom * factor));
          const after = this.screenToWorld(sx, sy);
          this.cam.x += before.x - after.x;
          this.cam.y += before.y - after.y;
          this.draw();
        },
        { passive: false }
      );
      if (typeof ResizeObserver !== "undefined") {
        new ResizeObserver(() => {
          this.resize();
          this.draw();
        }).observe(this.stageWrap);
      }
    }

    async renderInspector() {
      this.inspector.replaceChildren();
      if (!this.data) return;
      if (!this.selectedNodeId) {
        this.renderSummaryInspector();
        return;
      }
      const n = this.nodeMap.get(this.selectedNodeId);
      if (!n) {
        this.renderSummaryInspector();
        return;
      }

      const head = el("div", null, "rg-ins-head");
      const badges = el("div", null, "rg-ins-badges");
      badges.append(
        el("span", n.layer, `rg-layer-pill l-${n.layer.toLowerCase()}`),
        el("span", REGION_META[n.region]?.short || n.region, `reg-tag r-${n.region.toLowerCase()}`),
        el("span", KIND_LABELS[n.kind] || n.kind || "节点", "kind-tag")
      );
      if (n.revision != null) badges.append(el("span", `r${n.revision}`, "rev-tag"));
      if (n.wasRead) badges.append(el("span", "已 read 全文", "rg-tag-gold"));
      if (n.diffKind) badges.append(el("span", DIFF_LABELS[n.diffKind], `rg-tag-${n.diffKind}`));
      if (n.ghost) badges.append(el("span", "全网邻域 · 本次未走到", "rg-tag-muted"));
      head.append(badges, el("code", n.id, "rg-ins-addr"));
      this.inspector.append(head);

      const actions = el("div", null, "rg-ins-actions");
      const expanded = this.expandedNeighbors.has(n.id);
      actions.append(
        btn(
          expanded ? "收起全网 1 跳邻域" : "叠加全网 1 跳邻域",
          () => this.expandNodeNeighbors(n.id),
          `btn small${expanded ? " primary" : ""}`
        )
      );
      if (this.helpers.openInStarMap) {
        actions.append(btn("星图定位 ↗", () => this.openInStarMap(), "btn small ghost"));
      }
      if (n.id.startsWith("E|message:") && this.helpers.showContext) {
        const mid = Number(n.id.slice(10));
        if (Number.isFinite(mid)) {
          actions.append(btn("查看原文上下文", () => this.helpers.showContext(mid), "btn small ghost"));
        }
      }
      this.inspector.append(actions);

      if (this.mode === "diff" && n.diffKind === "revised" && n.before != null) {
        const box = el("div", null, "rg-diff-box");
        box.append(
          el("div", "修订前", "rg-diff-lbl"),
          el("div", n.before, "rg-diff-before"),
          el("div", "修订后", "rg-diff-lbl"),
          el("div", n.after || n.fullLabel, "rg-diff-after")
        );
        this.inspector.append(box);
      } else {
        const bodyText = n.body || n.fullLabel || "";
        const bodyEl = el("div", bodyText || "正在从记忆库读取正文…", "rg-ins-body");
        this.inspector.append(bodyEl);
        if (!bodyText && this.helpers.fetchNode) {
          try {
            const detail = await this.helpers.fetchNode(n.id);
            if (detail && this.selectedNodeId === n.id) {
              n.body = detail.summary || "";
              n.fullLabel = detail.summary || detail.title || n.id;
              n.shortLabel = shortTitle(n.fullLabel, n.id);
              bodyEl.textContent = n.fullLabel;
              this.draw();
            }
          } catch {
            bodyEl.textContent = "该地址当前不可读（可能已失效或仅存于历史）";
          }
        }
      }

      const runEdges = this.renderEdges.filter((e) => e.inRun && (e.src === n.id || e.dst === n.id));
      const ghostEdges = this.renderEdges.filter((e) => !e.inRun && e.ghost && (e.src === n.id || e.dst === n.id));

      const addEdgeList = (title, list, emptyMsg) => {
        const sec = el("div", null, "rg-ins-sec");
        sec.append(el("h5", `${title} (${list.length})`));
        if (!list.length) {
          sec.append(el("p", emptyMsg, "muted"));
        } else {
          const ul = el("div", null, "rg-edge-list");
          for (const e of list.slice(0, 18)) {
            const otherId = e.src === n.id ? e.dst : e.src;
            const other = this.nodeMap.get(otherId);
            const otherRank = layerRank(other?.layer || "L1");
            const myRank = layerRank(n.layer);
            const dir = otherRank > myRank ? "↑" : otherRank < myRank ? "↓" : e.src === n.id ? "→" : "←";
            const row = btn("", () => {
              this.selectedNodeId = otherId;
              this.draw();
              this.renderInspector();
            }, "rg-edge-row");
            const tag = el(
              "span",
              other ? other.layer : "L1",
              `rg-layer-pill l-${(other?.layer || "l1").toLowerCase()}`
            );
            row.append(
              tag,
              el("span", `${dir} ${e.rel || "关联"}`, "rg-erel"),
              el("span", other ? other.shortLabel : shortTitle("", otherId), "rg-etarget")
            );
            if (!e.active) row.append(el("span", "active=0", "rg-dead-pill"));
            ul.append(row);
          }
          sec.append(ul);
        }
        this.inspector.append(sec);
      };

      addEdgeList("本次调用跨层/同层连边", runEdges, "本次调用中没有连接到此节点的边");
      if (expanded) {
        const inactiveCnt = ghostEdges.filter((e) => !e.active).length;
        addEdgeList(
          `全网 1 跳相邻但本次未走到${inactiveCnt ? `（含 ${inactiveCnt} 条 active=0）` : ""}`,
          ghostEdges,
          "该节点的全网 1 跳邻边本次已全部覆盖"
        );
      }
    }

    renderSummaryInspector() {
      const box = el("div", null, "rg-ins-summary");
      const runNodes = [...this.data.nodes.values()];
      box.append(el("h5", "层级结构分布（L2 → L1 → L0）"));

      const total = Math.max(1, runNodes.length);
      const bars = el("div", null, "rg-reg-bars");
      for (const [lk, label] of [
        ["L2", "L2 高层"],
        ["L1", "L1 经历"],
        ["L0", "L0 原话"],
      ]) {
        const cnt = runNodes.filter((n) => n.layer === lk).length;
        const row = el("div", null, "rg-bar-row rg-layer-bar-row");
        const fill = el("span", null, `rg-bar-fill l-${lk.toLowerCase()}`);
        fill.style.width = `${Math.round((cnt / total) * 100)}%`;
        const track = el("div", null, "rg-bar-track");
        track.append(fill);
        row.append(el("span", label, `rg-layer-pill l-${lk.toLowerCase()}`), track, el("strong", String(cnt)));
        bars.append(row);
      }
      box.append(bars);

      const runEdges = this.renderEdges.filter((e) => e.inRun);
      const vertCnt = runEdges.filter((e) => e.dirClass === "vertical").length;
      const latCnt = runEdges.filter((e) => e.dirClass === "lateral").length;
      const farCnt = runEdges.filter((e) => e.dirClass === "far").length;
      const negCnt = runEdges.filter((e) => e.dirClass === "negative").length;
      box.append(
        el(
          "p",
          `纵向跨层边（支撑/依据）${vertCnt} 条 · 同层联想 ${latCnt} 条 · 跨期桥 ${farCnt} 条 · 负向纠偏 ${negCnt} 条。`,
          "rg-ins-note"
        )
      );

      if (this.mode === "recall") {
        const reads = runNodes.filter((n) => n.wasRead);
        const l2Nodes = runNodes.filter((n) => n.layer === "L2");
        const listSource = reads.length ? reads : l2Nodes;
        if (listSource.length) {
          box.append(el("h5", reads.length ? `已打开全文的节点 (${reads.length})` : `本次命中的 L2 高层节点 (${l2Nodes.length})`));
          const list = el("div", null, "rg-edge-list");
          for (const rn of listSource.slice(0, 10)) {
            const r = btn("", () => {
              this.selectedNodeId = rn.id;
              this.draw();
              this.renderInspector();
            }, "rg-edge-row");
            r.append(
              el("span", rn.layer, `rg-layer-pill l-${rn.layer.toLowerCase()}`),
              el("span", rn.region, `reg-tag r-${rn.region.toLowerCase()}`),
              el("span", shortTitle(rn.label, rn.id, 18), "rg-etarget")
            );
            list.append(r);
          }
          box.append(list);
        }
      } else {
        const revised = runNodes.filter((n) => n.diffKind === "revised");
        const added = runNodes.filter((n) => n.diffKind === "added");
        const focusList = revised.length ? revised : added;
        if (focusList.length) {
          box.append(el("h5", revised.length ? `同址修订节点 (${revised.length})` : `新增节点 (${added.length})`));
          const list = el("div", null, "rg-edge-list");
          for (const rn of focusList.slice(0, 10)) {
            const r = btn("", () => {
              this.selectedNodeId = rn.id;
              this.draw();
              this.renderInspector();
            }, "rg-edge-row");
            r.append(
              el("span", rn.layer, `rg-layer-pill l-${rn.layer.toLowerCase()}`),
              el("span", rn.region, `reg-tag r-${rn.region.toLowerCase()}`),
              el("span", shortTitle(rn.label, rn.id, 18), "rg-etarget")
            );
            list.append(r);
          }
          box.append(list);
        }
      }

      box.append(
        el(
          "p",
          "纵轴区分抽象层级（L2 高层 → L1 经历 → L0 原话），横轴分域（M/S/K）并按连接重心对齐。双击任意节点叠加全网 1 跳邻域，对照哪些跨层/同层邻居本次未走到。",
          "rg-ins-tip"
        )
      );
      this.inspector.append(box);
    }
  }

  root.MRRunGraph = { extractRunGraph, RunGraphPanel };
})(typeof window === "undefined" ? globalThis : window);
