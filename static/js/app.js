/* Triage front end: plain JavaScript, no external libraries. */
(() => {
  const { labels, thresholds: tuned } = window.TRIAGE;
  const thr = { ...tuned };
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const pretty = (l) => l.replace(/_/g, " ");
  const pct = (v) => `${Math.round(v * 100)}%`;
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  /* ---------- reveal on scroll + nav state ---------- */
  const io = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (e.isIntersecting) { e.target.classList.add("is-in"); io.unobserve(e.target); }
  }), { threshold: 0.12, rootMargin: "0px 0px -40px 0px" });
  $$(".reveal").forEach((el, i) => { el.style.transitionDelay = `${(i % 4) * 70}ms`; io.observe(el); });

  const nav = $(".nav");
  const links = $$(".nav nav a");
  const onScroll = () => nav.classList.toggle("is-scrolled", scrollY > 8);
  addEventListener("scroll", onScroll, { passive: true }); onScroll();
  const spy = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (e.isIntersecting) links.forEach((a) => a.classList.toggle("is-active", a.hash === `#${e.target.id}`));
  }), { rootMargin: "-45% 0px -50% 0px" });
  $$("main section[id]").forEach((s) => spy.observe(s));

  /* ---------- analyse one comment ---------- */
  const form = $("#form"), text = $("#text"), count = $("#count"), btn = $("#submit");
  const formError = $("#formError");
  const MAX = 5000;

  const updateCount = () => {
    const n = text.value.length;
    count.textContent = `${n.toLocaleString()} / ${MAX.toLocaleString()}`;
    count.classList.toggle("is-over", n > MAX);
  };
  text.addEventListener("input", updateCount);
  $("#clear").addEventListener("click", () => { text.value = ""; updateCount(); text.focus(); });
  $$("#examples .chip").forEach((c) => c.addEventListener("click", () => {
    text.value = c.dataset.text; updateCount(); form.requestSubmit();
  }));
  text.addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") form.requestSubmit(); });

  const showError = (box, msg) => { box.textContent = msg; box.hidden = !msg; };

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    showError(formError, "");
    btn.classList.add("is-loading"); btn.disabled = true;
    try {
      const res = await fetch("/api/predict", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: text.value }),
      });
      const data = await res.json();
      if (!data.ok) { showError(formError, data.error); return; }
      render(data);
      if (innerWidth < 960) $("#result").scrollIntoView({ behavior: "smooth", block: "start" });
    } catch {
      showError(formError, "The server did not answer. Is python app.py still running?");
    } finally {
      btn.classList.remove("is-loading"); btn.disabled = false;
    }
  });

  function render(d) {
    $("#empty").hidden = true;
    const body = $("#body"); body.hidden = false;
    body.style.animation = "none"; void body.offsetWidth; body.style.animation = "";

    const flagged = d.flagged.length > 0;
    const ring = $("#ring");
    ring.style.setProperty("--c", flagged ? (d.risk === "high" ? "var(--hot)" : "var(--mid)") : "var(--ok)");
    requestAnimationFrame(() => ring.style.setProperty("--p", d.top_prob));
    $("#ringVal").textContent = pct(d.top_prob);
    $("#ringLab").textContent = pretty(d.top_label);
    $("#verdict").textContent = flagged ? "Flag for human review" : "Looks clean";
    $("#verdictSub").textContent = flagged
      ? `Above threshold for: ${d.flagged.map(pretty).join(", ")}.`
      : `No label is above its threshold. Highest: ${pretty(d.top_label)} at ${d.top_prob.toFixed(2)}.`;
    const risk = $("#risk");
    risk.textContent = `${d.risk} risk`;
    risk.className = `risk risk--${d.risk}`;

    $("#bars").innerHTML = labels.map((l) => {
      const p = d.probs[l], t = tuned[l], on = p >= t;
      return `<li class="bar ${on ? "is-flagged" : ""}">
        <span class="bar__name">${pretty(l)}</span>
        <span class="bar__track" title="threshold ${t.toFixed(2)}"><span class="bar__fill" data-w="${p}"></span><span class="bar__thr" style="left:${t * 100}%"></span></span>
        <span class="bar__val">${p.toFixed(3)}</span></li>`;
    }).join("");
    requestAnimationFrame(() => $$(".bar__fill").forEach((f) => { f.style.width = `${Math.max(1, f.dataset.w * 100)}%`; }));

    $("#whyLabel").textContent = pretty(d.top_label);
    $("#highlight").innerHTML = highlight(d.text, d.highlights || []);
    $("#latency").textContent = `Scored in ${d.ms} ms on this computer's CPU.`;
  }

  function highlight(t, spans) {
    if (!spans.length) return esc(t);
    let out = "", i = 0;
    for (const s of spans) {
      out += esc(t.slice(i, s.start));
      out += `<mark style="--a:${(0.15 + 0.55 * s.weight).toFixed(2)}" title="relative weight ${s.weight}">${esc(t.slice(s.start, s.end))}</mark>`;
      i = s.end;
    }
    return out + esc(t.slice(i));
  }

  /* ---------- review queue ---------- */
  const drop = $("#drop"), file = $("#file"), queueError = $("#queueError");
  const tbody = $("#table tbody"), summary = $("#queueSummary"), exportBtn = $("#export");
  let rows = [];

  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("is-over"); }));
  drop.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); });
  file.addEventListener("change", () => { if (file.files[0]) upload(file.files[0]); file.value = ""; });

  async function upload(f) {
    showError(queueError, "");
    $("#fileName").textContent = `${f.name} · scoring…`;
    summary.textContent = "Scoring…";
    const fd = new FormData(); fd.append("file", f);
    try {
      const res = await fetch("/api/batch", { method: "POST", body: fd });
      const data = await res.json();
      if (!data.ok) { showError(queueError, data.error); $("#fileName").textContent = f.name; summary.textContent = "No file yet."; return; }
      rows = data.rows;
      $("#fileName").textContent = `${f.name} · ${rows.length} rows`;
      drawQueue();
    } catch {
      showError(queueError, "The server did not answer. Is python app.py still running?");
    }
  }

  const score = (r) => Math.max(...labels.map((l) => r.probs[l] / thr[l]));
  function drawQueue() {
    if (!rows.length) return;
    const ok = rows.filter((r) => !r.error);
    ok.forEach((r) => {
      r._flags = labels.filter((l) => r.probs[l] >= thr[l]);
      r._score = score(r);
      // same rule as inference.risk_level
      r._risk = !r._flags.length ? "low"
        : (r._flags.length >= 2 || Math.max(...r._flags.map((l) => r.probs[l])) >= 0.95) ? "high" : "medium";
      r._top = labels.reduce((a, b) => (r.probs[a] / thr[a] >= r.probs[b] / thr[b] ? a : b));
    });
    ok.sort((a, b) => b._score - a._score);
    const bad = rows.filter((r) => r.error);
    const n = ok.filter((r) => r._flags.length).length;
    summary.innerHTML = `<b>${n}</b> of ${ok.length} comments flagged for review${bad.length ? ` · ${bad.length} ${bad.length === 1 ? "row" : "rows"} skipped` : ""}`;
    tbody.innerHTML = ok.map((r, i) => `<tr style="animation-delay:${Math.min(i, 20) * 25}ms">
        <td class="muted">${r.row}</td><td>${esc(r.text)}</td>
        <td>${r._flags.length ? r._flags.map(pretty).join(", ") : `<span class="muted">${pretty(r._top)}</span>`}</td>
        <td class="score">${r.probs[r._top].toFixed(2)}</td>
        <td><span class="risk risk--${r._risk}">${r._risk}</span></td></tr>`).join("")
      + bad.map((r) => `<tr class="is-error"><td>${r.row}</td><td colspan="4">${esc(r.error)}</td></tr>`).join("");
    exportBtn.disabled = false;
  }

  $$(".slider input").forEach((s) => s.addEventListener("input", () => {
    thr[s.dataset.label] = +s.value;
    s.nextElementSibling.value = (+s.value).toFixed(2);
    drawQueue();
  }));
  $("#resetThr").addEventListener("click", () => {
    $$(".slider input").forEach((s) => { s.value = tuned[s.dataset.label]; s.nextElementSibling.value = tuned[s.dataset.label].toFixed(2); thr[s.dataset.label] = tuned[s.dataset.label]; });
    drawQueue();
  });

  exportBtn.addEventListener("click", () => {
    const head = ["row", "text", ...labels, "flagged", "risk"];
    const q = (v) => `"${String(v).replace(/"/g, '""')}"`;
    const lines = rows.filter((r) => !r.error).sort((a, b) => b._score - a._score)
      .map((r) => [r.row, q(r.text), ...labels.map((l) => r.probs[l]), q(r._flags.join(";")), r._risk].join(","));
    const blob = new Blob([[head.join(","), ...lines].join("\n")], { type: "text/csv" });
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "triage_queue.csv" });
    a.click(); URL.revokeObjectURL(a.href);
  });
})();
