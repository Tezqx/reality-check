import { createApp, reactive, computed, onMounted, ref, watch } from "https://unpkg.com/vue@3/dist/vue.esm-browser.prod.js";

const api = async (path, opts = {}) => {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!r.ok) throw new Error(`${path}: ${r.status} ${await r.text()}`);
  const ct = r.headers.get("content-type") || "";
  return ct.includes("json") ? r.json() : r.text();
};

const SIZES = { part: [60, 40], tray: [170, 120] };
const SPEED = 380; // mm/s TCP speed for the animation
const DWELL = 450; // ms at pick/place

const App = {
  setup() {
    const cfg = ref(null);
    const plan = ref(null);
    const scene = reactive({ objects: {}, obstacles: [], hands: [], source: "browser" });
    const result = ref(null);
    const log = ref([]);
    const metrics = ref(null);
    const error = ref("");
    const source = ref("browser");
    const useLLM = ref(false);
    const planText = ref("");
    const krl = ref("");
    const simState = ref(null);
    const exec = reactive({ running: false, paused: false, carrying: null, msg: "", frozen: null, plan: null });
    const arm = reactive({ x: 250, y: 450 });
    const svgRef = ref(null);
    let boxN = 0;

    // ---------- geometry helpers ----------
    const H = computed(() => (cfg.value ? cfg.value.table_h : 700));
    const sy = (y) => H.value - y;
    const ik = (x, y) => {
      const c = cfg.value, L1 = c.link1_mm, L2 = c.link2_mm;
      const dx = x - c.base_x, dy = y - c.base_y;
      let d = Math.hypot(dx, dy);
      d = Math.min(Math.max(d, Math.abs(L1 - L2) + 1), L1 + L2 - 1);
      const c2 = (d * d - L1 * L1 - L2 * L2) / (2 * L1 * L2);
      const q2 = Math.acos(Math.max(-1, Math.min(1, c2)));
      const q1 = Math.atan2(dy, dx) - Math.atan2(L2 * Math.sin(q2), L1 + L2 * Math.cos(q2));
      const ex = c.base_x + L1 * Math.cos(q1), ey = c.base_y + L1 * Math.sin(q1);
      const tx = ex + L2 * Math.cos(q1 + q2), ty = ey + L2 * Math.sin(q1 + q2);
      return { ex, ey, tx, ty };
    };
    const armPose = computed(() => (cfg.value ? ik(arm.x, arm.y) : null));
    const pathPts = (p) => (p ? [p.home, ...p.steps, p.home].map((q) => `${q.x},${sy(q.y)}`).join(" ") : "");

    // ---------- scene presets ----------
    const nominal = () => {
      scene.objects = {};
      for (const [k, v] of Object.entries(plan.value.objects)) scene.objects[k] = { x: v.x, y: v.y, confidence: 1 };
      scene.obstacles = [];
      scene.hands = [];
    };
    const scenarios = {
      normal: () => nominal(),
      tray80: () => { nominal(); scene.objects.tray.x += 80; },
      box: () => { nominal(); scene.obstacles = [{ id: "box1", x: 550, y: 175, w: 90, h: 90 }]; },
      boxOnTray: () => { nominal(); scene.obstacles = [{ id: "box1", x: 700, y: 150, w: 90, h: 90 }]; },
      far: () => { nominal(); scene.objects.part.y += 130; },
      missing: () => { nominal(); delete scene.objects.part; },
      lowconf: () => { nominal(); scene.objects.tray.x += 30; scene.objects.tray.confidence = 0.35; },
    };
    const runScenario = (name) => { stopExec(); arm.x = plan.value.home.x; arm.y = plan.value.home.y; scenarios[name](); check(true); };
    const toggleHand = () => {
      if (scene.hands.length) scene.hands = [];
      else scene.hands = [{ x: 560, y: 330, confidence: 1 }];
      check(true);
    };
    const addBox = () => {
      boxN += 1;
      scene.obstacles.push({ id: `box${boxN + 1}`, x: 1290, y: 120 + (boxN % 4) * 110, w: 80, h: 80 });
      check(true);
    };

    // ---------- checking ----------
    let seq = 0;
    const sceneForCheck = () => {
      const s = JSON.parse(JSON.stringify(scene));
      if (exec.running && exec.frozen) s.objects = exec.frozen; // during motion the part is in the gripper
      return s;
    };
    const check = async (doLog = false) => {
      if (!plan.value || source.value !== "browser") return;
      const my = ++seq;
      try {
        // while moving, re-check the exact plan being executed: no new detours mid-motion, anything new on it stops
        const moving = exec.running && exec.plan;
        const r = await api("/api/check", {
          method: "POST",
          body: JSON.stringify({ plan: moving ? exec.plan : plan.value, scene: sceneForCheck(),
                                 explain_llm: useLLM.value && doLog, log: doLog, allow_reroute: !moving }),
        });
        if (my !== seq) return; // a newer check superseded this one
        // while moving, a non-STOP re-check only confirms the running plan: keep showing the decision that started it
        result.value = moving && r.decision !== "STOP" && exec.startResult ? exec.startResult : r;
        error.value = "";
        if (exec.running) exec.paused = r.decision === "STOP";
        if (doLog && !(moving && r.decision !== "STOP")) loadLog();
      } catch (e) { error.value = String(e); }
    };
    let raf = 0;
    const liveCheck = () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(() => check(false)); };

    const loadLog = async () => { log.value = await api("/api/log?limit=40"); };
    const clearLog = async () => { await api("/api/log", { method: "DELETE" }); loadLog(); };
    const loadMetrics = async () => { metrics.value = null; metrics.value = await api("/api/metrics?n=20&noise_mm=1"); };

    // ---------- drag ----------
    let drag = null;
    const toTable = (evt) => {
      const svg = svgRef.value, pt = svg.createSVGPoint();
      pt.x = evt.clientX; pt.y = evt.clientY;
      const p = pt.matrixTransform(svg.getScreenCTM().inverse());
      return { x: p.x, y: H.value - p.y };
    };
    const startDrag = (evt, kind, key) => {
      if (source.value !== "browser") return;
      if (kind === "object" && exec.running) return; // objects are locked while the robot moves
      const target = kind === "object" ? scene.objects[key] : kind === "obstacle" ? scene.obstacles[key] : scene.hands[key];
      const p = toTable(evt);
      drag = { target, dx: target.x - p.x, dy: target.y - p.y };
      svgRef.value.setPointerCapture(evt.pointerId);
    };
    const onMove = (evt) => {
      if (!drag) return;
      const p = toTable(evt);
      drag.target.x = Math.round(p.x + drag.dx);
      drag.target.y = Math.round(p.y + drag.dy);
      liveCheck();
    };
    const endDrag = () => { if (drag) { drag = null; check(true); } };

    // ---------- execution animation ----------
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    const moveTo = (x, y) => new Promise((resolve) => {
      let last = performance.now();
      const tick = (now) => {
        if (!exec.running) return resolve(false);
        const dt = (now - last) / 1000; last = now;
        if (!exec.paused) {
          const dx = x - arm.x, dy = y - arm.y, d = Math.hypot(dx, dy), stepLen = SPEED * dt;
          if (d <= stepLen) { arm.x = x; arm.y = y; syncCarry(); return resolve(true); }
          arm.x += (dx / d) * stepLen; arm.y += (dy / d) * stepLen; syncCarry();
        }
        requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    });
    const syncCarry = () => { if (exec.carrying && scene.objects[exec.carrying]) { scene.objects[exec.carrying].x = arm.x; scene.objects[exec.carrying].y = arm.y; } };
    const waitWhilePaused = async () => { while (exec.running && exec.paused) await sleep(100); };

    const execute = async () => {
      if (!result.value || result.value.decision === "STOP" || exec.running) return;
      const p = result.value.corrected_plan;
      exec.plan = JSON.parse(JSON.stringify(p));
      exec.startResult = result.value;
      exec.running = true; exec.paused = false; exec.carrying = null;
      exec.frozen = JSON.parse(JSON.stringify(scene.objects));
      exec.msg = `Running ${result.value.decision === "FIX" ? "corrected" : "original"} plan`;
      const route = [...p.steps, { id: "home", action: "move", ...p.home }];
      for (const s of route) {
        await waitWhilePaused();
        if (!(await moveTo(s.x, s.y))) return;
        await waitWhilePaused();
        if (s.action === "pick") { await sleep(DWELL); exec.carrying = "part"; }
        if (s.action === "place") { await sleep(DWELL); exec.carrying = null; }
      }
      exec.running = false; exec.frozen = null; exec.plan = null;
      exec.msg = "Cycle done — new part arriving";
      await sleep(1200);
      if (!exec.running && plan.value.objects.part) {
        scene.objects.part = { x: plan.value.objects.part.x, y: plan.value.objects.part.y, confidence: 1 };
        exec.msg = "";
        check(true);
      }
    };
    const stopExec = () => { exec.running = false; exec.paused = false; exec.carrying = null; exec.frozen = null; exec.plan = null; exec.msg = ""; };

    // ---------- plan / export ----------
    const applyPlan = async () => {
      try { plan.value = await api("/api/plan", { method: "PUT", body: planText.value }); runScenario("normal"); }
      catch (e) { error.value = String(e); }
    };
    const resetPlan = async () => { plan.value = await api("/api/plan/reset", { method: "POST" }); planText.value = JSON.stringify(plan.value, null, 2); runScenario("normal"); };
    const exportKrl = async () => {
      if (!result.value?.corrected_plan) return;
      krl.value = await api("/api/export/krl", { method: "POST", body: JSON.stringify({ plan: result.value.corrected_plan, decision: result.value.decision }) });
    };
    const downloadKrl = () => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(new Blob([krl.value], { type: "text/plain" }));
      a.download = "rc_plan.src"; a.click();
    };

    // ---------- iiQWorks.Sim live mode ----------
    let simTimer = 0;
    const pollSim = async () => {
      try {
        const s = await api("/api/sim/state");
        simState.value = s && s.result ? s : null;
        if (simState.value) {
          const sc = s.scene;
          scene.objects = sc.objects; scene.obstacles = sc.obstacles; scene.hands = sc.hands;
          result.value = s.result;
        }
        error.value = "";
      } catch (e) { error.value = String(e); }
    };
    watch(source, (v) => {
      clearInterval(simTimer);
      if (v === "sim") { stopExec(); pollSim(); simTimer = setInterval(() => { pollSim(); loadLog(); }, 600); }
      else runScenario("normal");
    });

    // ---------- view helpers ----------
    const blocking = computed(() => new Set((result.value?.checks || []).filter((c) => c.kind === "path" && c.status === "STOP").map((c) => c.subject)));
    const avoided = computed(() => new Set((result.value?.checks || []).filter((c) => c.kind === "path" && c.status === "FIX").map((c) => c.subject)));
    const obstacleColor = (id) => (blocking.value.has(id) ? "var(--stop)" : avoided.value.has(id) ? "var(--fix)" : "#8b95a3");
    const objStatus = (name) => (result.value?.checks || []).find((c) => c.kind === "object" && c.subject === name)?.status || "GO";
    const color = (st) => ({ GO: "var(--go)", FIX: "var(--fix)", STOP: "var(--stop)" }[st] || "var(--muted)");
    const fmtTime = (t) => t.split("T")[1].slice(0, 12);

    onMounted(async () => {
      try {
        cfg.value = await api("/api/config");
        plan.value = await api("/api/plan");
        planText.value = JSON.stringify(plan.value, null, 2);
        arm.x = plan.value.home.x; arm.y = plan.value.home.y;
        nominal();
        await check(true);
        loadLog();
      } catch (e) { error.value = "Backend not reachable: " + e; }
    });

    return {
      cfg, plan, scene, result, log, metrics, error, source, useLLM, planText, krl, simState, exec, arm, svgRef,
      SIZES, H, sy, armPose, pathPts, runScenario, toggleHand, addBox, check, loadLog, clearLog, loadMetrics,
      startDrag, onMove, endDrag, execute, stopExec, applyPlan, resetPlan, exportKrl, downloadKrl,
      blocking, avoided, obstacleColor, objStatus, color, fmtTime,
    };
  },
  template: `
<header>
  <h1>REALITY CHECK</h1>
  <span class="sub">Is the plan still true? Checked before every motion.</span>
  <span class="spacer"></span>
  <div class="src">
    <button :class="{on: source==='browser'}" @click="source='browser'">Browser sim</button>
    <button :class="{on: source==='sim'}" @click="source='sim'">Live from simulator</button>
  </div>
</header>
<main v-if="cfg && plan">
  <section>
    <div class="card">
      <h2>Table — top view (mm) · plan vs reality</h2>
      <svg class="table" ref="svgRef" :viewBox="'-170 -60 1540 830'" @pointermove="onMove" @pointerup="endDrag" @pointercancel="endDrag">
        <defs>
          <pattern id="grid" width="100" height="100" patternUnits="userSpaceOnUse">
            <path d="M100 0H0V100" fill="none" stroke="#222831" stroke-width="2"/>
          </pattern>
          <clipPath id="tableClip"><rect x="-170" y="-60" width="1540" height="830"/></clipPath>
        </defs>
        <!-- table + zone -->
        <rect x="0" :y="0" :width="cfg.table_w" :height="cfg.table_h" fill="#1b2027" stroke="#3a424d" stroke-width="3"/>
        <rect x="0" y="0" :width="cfg.table_w" :height="cfg.table_h" fill="url(#grid)"/>
        <text x="8" y="-18" fill="#8b95a3" font-size="22">work zone {{cfg.table_w}} × {{cfg.table_h}} — hands here stop the robot</text>
        <rect x="1250" y="20" width="100" :height="cfg.table_h-40" fill="none" stroke="#2a3038" stroke-dasharray="8 8"/>
        <text x="1300" y="12" fill="#8b95a3" font-size="18" text-anchor="middle">staging</text>
        <!-- reach -->
        <g clip-path="url(#tableClip)">
          <circle :cx="cfg.base_x" :cy="sy(cfg.base_y)" :r="cfg.reach_max_mm" fill="none" stroke="#6aa9ff" stroke-opacity=".35" stroke-width="2" stroke-dasharray="14 10"/>
          <circle :cx="cfg.base_x" :cy="sy(cfg.base_y)" :r="cfg.reach_min_mm" fill="#6aa9ff" fill-opacity=".06" stroke="#6aa9ff" stroke-opacity=".35" stroke-width="2" stroke-dasharray="6 8"/>
        </g>
        <text :x="cfg.base_x + cfg.reach_max_mm*0.71 + 8" :y="sy(cfg.base_y) - cfg.reach_max_mm*0.71" fill="#6aa9ff" fill-opacity=".7" font-size="18">reach {{cfg.reach_max_mm}}</text>

        <!-- plan assumptions (dashed) -->
        <polyline :points="pathPts(plan)" fill="none" stroke="#6aa9ff" stroke-width="3" stroke-dasharray="10 8" opacity=".6"/>
        <g v-for="(o, name) in plan.objects" :key="'exp'+name">
          <rect :x="o.x - SIZES[name][0]/2" :y="sy(o.y) - SIZES[name][1]/2" :width="SIZES[name][0]" :height="SIZES[name][1]"
                fill="none" stroke="#6aa9ff" stroke-width="2.5" stroke-dasharray="7 6"/>
          <text :x="o.x" :y="sy(o.y) + SIZES[name][1]/2 + 22" fill="#6aa9ff" font-size="17" text-anchor="middle">plan: {{name}}</text>
        </g>
        <!-- corrected path -->
        <polyline v-if="result && result.corrected_plan" :points="pathPts(result.corrected_plan)" fill="none"
                  :stroke="color(result.decision)" stroke-width="4" opacity=".9"/>
        <g v-if="result && result.corrected_plan">
          <circle v-for="s in result.corrected_plan.steps" :key="'c'+s.id" :cx="s.x" :cy="sy(s.y)"
                  :r="s.action === 'move' ? 7 : 9" :fill="s.action === 'move' ? 'none' : color(result.decision)"
                  :stroke="color(result.decision)" stroke-width="3"/>
        </g>

        <!-- observed objects -->
        <g v-for="(o, name) in scene.objects" :key="'obs'+name" class="drag" @pointerdown.prevent="startDrag($event,'object',name)">
          <rect :x="o.x - SIZES[name][0]/2" :y="sy(o.y) - SIZES[name][1]/2" :width="SIZES[name][0]" :height="SIZES[name][1]" rx="6"
                :fill="name==='tray' ? 'rgba(200,210,220,.10)' : '#c9d1d9'" :stroke="color(objStatus(name))" stroke-width="5"/>
          <text :x="o.x" :y="sy(o.y) - SIZES[name][1]/2 - 10" fill="#e6e9ee" font-size="19" text-anchor="middle" font-weight="600">{{name}}</text>
        </g>
        <!-- obstacles -->
        <g v-for="(b, i) in scene.obstacles" :key="b.id" class="drag" @pointerdown.prevent="startDrag($event,'obstacle',i)">
          <rect :x="b.x - b.w/2" :y="sy(b.y) - b.h/2" :width="b.w" :height="b.h" rx="4"
                :fill="blocking.has(b.id) ? 'rgba(229,72,77,.35)' : avoided.has(b.id) ? 'rgba(240,160,32,.25)' : 'rgba(139,149,163,.35)'"
                :stroke="obstacleColor(b.id)" stroke-width="4"/>
          <rect v-if="avoided.has(b.id)" :x="b.x - b.w/2 - cfg.clearance_mm" :y="sy(b.y) - b.h/2 - cfg.clearance_mm"
                :width="b.w + 2*cfg.clearance_mm" :height="b.h + 2*cfg.clearance_mm" rx="10" fill="none"
                stroke="var(--fix)" stroke-width="2" stroke-dasharray="6 6" opacity=".7"/>
          <text :x="b.x" :y="sy(b.y) + 6" fill="#e6e9ee" font-size="17" text-anchor="middle">{{b.id}}</text>
        </g>
        <!-- hands -->
        <g v-for="(h, i) in scene.hands" :key="'h'+i" class="drag" @pointerdown.prevent="startDrag($event,'hand',i)">
          <circle :cx="h.x" :cy="sy(h.y)" r="48" fill="rgba(229,72,77,.25)" stroke="var(--stop)" stroke-width="4"/>
          <text :x="h.x" :y="sy(h.y) + 16" font-size="44" text-anchor="middle">✋</text>
        </g>

        <!-- robot -->
        <g v-if="armPose && source==='browser'">
          <line :x1="cfg.base_x" :y1="sy(cfg.base_y)" :x2="armPose.ex" :y2="sy(armPose.ey)" stroke="var(--accent)" stroke-width="34" stroke-linecap="round" opacity=".92"/>
          <line :x1="armPose.ex" :y1="sy(armPose.ey)" :x2="armPose.tx" :y2="sy(armPose.ty)" stroke="var(--accent)" stroke-width="24" stroke-linecap="round" opacity=".92"/>
          <circle :cx="armPose.ex" :cy="sy(armPose.ey)" r="20" fill="#2b2f36" stroke="var(--accent)" stroke-width="5"/>
          <circle :cx="armPose.tx" :cy="sy(armPose.ty)" r="15" fill="#e6e9ee" stroke="#2b2f36" stroke-width="5"/>
        </g>
        <circle :cx="cfg.base_x" :cy="sy(cfg.base_y)" r="42" fill="#2b2f36" stroke="var(--accent)" stroke-width="6"/>
        <text :x="cfg.base_x" :y="sy(cfg.base_y) + 72" fill="#8b95a3" font-size="17" text-anchor="middle">LBR iisy</text>
        <text v-if="exec.paused" x="600" y="70" fill="var(--stop)" font-size="46" font-weight="800" text-anchor="middle">PAUSED — STOP</text>
      </svg>
      <div class="legend">
        <span><i style="background:#6aa9ff"></i>plan assumptions (dashed)</span>
        <span><i style="background:var(--go)"></i>checked path GO</span>
        <span><i style="background:var(--fix)"></i>corrected FIX</span>
        <span><i style="background:var(--stop)"></i>STOP cause</span>
        <span>Drag the part, tray, boxes and the hand.</span>
      </div>
      <div class="toolbar scen" v-if="source==='browser'">
        <button @click="runScenario('normal')">1 · Normal</button>
        <button @click="runScenario('tray80')">2 · Tray moved 80 mm</button>
        <button @click="runScenario('box')">3 · Box on path (detour)</button>
        <button @click="runScenario('boxOnTray')">Box on tray</button>
        <button @click="toggleHand()">4 · {{ scene.hands.length ? 'Remove hand' : 'Hand over table' }}</button>
        <button @click="runScenario('far')">Part moved 130 mm</button>
        <button @click="runScenario('missing')">Part missing</button>
        <button @click="runScenario('lowconf')">Tray low confidence</button>
        <button @click="addBox()">+ Box</button>
      </div>
      <p class="muted" v-else>
        Mirroring the simulator (MuJoCo or iiQWorks.Sim): move <b>part</b>, <b>tray</b>, <b>box1</b> or <b>hand</b> in the 3D view while it runs.
        <span v-if="simState">Last cycle {{ fmtTime(simState.time) }} · phase {{ simState.phase }}</span>
        <span v-else class="err">No cycle received yet — start the simulation in iiQWorks.Sim.</span>
      </p>
    </div>
  </section>

  <aside class="side">
    <div class="card">
      <h2>Decision</h2>
      <div class="status">
        <div class="badge" :class="result ? result.decision : 'none'">{{ result ? result.decision : '—' }}</div>
        <div class="headline">{{ result ? result.headline : 'waiting…' }}</div>
      </div>
      <div class="action" v-if="result">Operator: <b>{{ result.operator_action }}</b></div>
      <div class="notify" v-for="(n, i) in (result ? result.notifications : [])" :key="'n'+i">📣 Message to operator: {{ n }}</div>
      <ul class="checks" v-if="result">
        <li v-for="(c, i) in result.checks" :key="i"><span class="pill" :class="c.status">{{c.status}}</span><span>{{ c.reason }}</span></li>
      </ul>
      <div class="toolbar" v-if="source==='browser'">
        <button class="primary" :disabled="!result || result.decision==='STOP' || exec.running" @click="execute()">▶ Run {{ result && result.decision==='FIX' ? 'corrected plan' : 'plan' }}</button>
        <button :disabled="!exec.running" @click="stopExec()">■ Abort</button>
        <button :disabled="!result || !result.corrected_plan" @click="exportKrl()">Export KRL</button>
        <label class="muted"><input type="checkbox" v-model="useLLM"/> Ollama wording</label>
      </div>
      <p class="muted" v-if="exec.msg">{{ exec.msg }}{{ exec.paused ? ' — paused, waiting for the zone/path to clear' : '' }}</p>
      <p class="muted" v-if="result">check time {{ result.check_ms }} ms</p>
      <p class="err" v-if="error">{{ error }}</p>
    </div>

    <div class="card" v-if="krl">
      <h2>Corrected plan · KRL (robot base frame)</h2>
      <textarea readonly :value="krl"></textarea>
      <div class="toolbar"><button @click="downloadKrl()">Download rc_plan.src</button><button @click="krl=''">Close</button></div>
    </div>

    <div class="card">
      <h2>Check log</h2>
      <div class="scroll">
        <table class="log">
          <tr><th>time</th><th>src</th><th>decision</th><th>reason</th></tr>
          <tr v-for="e in log" :key="e.id">
            <td>{{ fmtTime(e.time) }}</td><td>{{ ({'iiqworks-sim': 'iiqw', mujoco: 'mujoco'})[e.source] || 'web' }}</td>
            <td><span class="pill" :class="e.decision">{{ e.decision }}</span></td>
            <td>{{ e.headline.replace(/^(GO|FIX|STOP) — /, '') }}</td>
          </tr>
        </table>
      </div>
      <div class="toolbar"><button @click="loadLog()">Refresh</button><button @click="clearLog()">Clear</button></div>
    </div>

    <div class="card">
      <h2>Metrics · 80 synthetic cases, 1 mm camera noise</h2>
      <div class="metrics" v-if="metrics">
        <span>accuracy</span><b>{{ (metrics.accuracy*100).toFixed(1) }}%</b>
        <span>obstacle catch rate</span><b>{{ (metrics.obstacle_catch_rate*100).toFixed(0) }}%</b>
        <span>hand catch rate</span><b>{{ (metrics.hand_catch_rate*100).toFixed(0) }}%</b>
        <span>false stops (no change)</span><b>{{ metrics.false_stops }} / 20</b>
        <span>missed stops</span><b>{{ metrics.missed_stops }}</b>
        <span>check time mean / p95</span><b>{{ metrics.check_ms_mean }} / {{ metrics.check_ms_p95 }} ms</b>
      </div>
      <div class="toolbar"><button @click="loadMetrics()">Run evaluation</button></div>
    </div>

    <div class="card">
      <h2>Plan (JSON, table frame mm)</h2>
      <textarea v-model="planText"></textarea>
      <div class="toolbar"><button @click="applyPlan()">Apply plan</button><button @click="resetPlan()">Reset to default</button></div>
    </div>
  </aside>
</main>
<main v-else><p class="err" style="padding:20px">{{ error || 'Loading…' }}</p></main>
`,
};

createApp(App).mount("#app");
