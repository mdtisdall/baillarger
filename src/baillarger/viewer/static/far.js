// The regions of cortex far from the WM (baillarger.far_cortex; the server's --far-cortex: baillarger.viewer.far_regions).
//
// A plug-in of the brick pane (window.BVP hooks, api window.BVAPI), as static/overlays.js.
//
// A bar under the pane's bar steps through the regions in the table's order, the largest first: ‹ and › (or the list) move
// the crosshair to the region's deepest voxel (the place farthest from the WM), centre the slices on it and zoom so that
// the region's box fills the tiles (ZOOM_MARGIN more round it; never closer than 100 px a voxel). The bar names the
// region, its volume and its largest distance from the WM. "show" puts the regions' map over the echo (the label menu's
// "far cortex" choice, static/overlays.js): one colour per region, in turn. With no --far-cortex there is no bar.
const F = { api: null, rows: [], at: -1, file: "" };
const ZOOM_MARGIN = 1.4;

function say() {
  const $ = F.api.$, r = F.rows[F.at];
  $("farsel").value = String(F.at);
  $("farinfo").textContent = r ? `${r.volume_mm3.toFixed(0)} mm³, up to ${Number.isFinite(r.far_mm) ? r.far_mm.toFixed(1) : "∞"} mm from the WM; deepest voxel ${r.i}, ${r.j}, ${r.k}` : "";
  $("farprev").disabled = F.at <= 0; $("farnext").disabled = F.at >= F.rows.length - 1;
}
function go(i) {
  if (i < 0 || i >= F.rows.length) return;
  F.at = i; say();
  const r = F.rows[i], BV = F.api.BV, mm = r.mm;
  let s = Infinity;
  for (const t of BV.tiles) {
    BV.C[t.r] = mm[t.r]; BV.C[t.u] = mm[t.u];
    const ew = Math.max(r.hi[t.r] - r.lo[t.r], 1e-3), eh = Math.max(r.hi[t.u] - r.lo[t.u], 1e-3);
    s = Math.min(s, t.w / (ew * ZOOM_MARGIN), t.h / (eh * ZOOM_MARGIN));
  }
  if (Number.isFinite(s)) BV.s = Math.min(100 / BV.vs0, s);
  F.api.crossHere(mm); F.api.update();
  F.api.log(`far cortex: region ${F.rows[i].index} of ${F.rows.length}`);
}
function show(on) {   // the label menu's choice: "far cortex", or what it was before
  const s = F.api.$("ovsel"); if (!s) return;
  if (on) { if (s.value !== "far") F.prev = s.value; s.value = "far"; }
  else if (s.value === "far") s.value = F.prev && F.prev !== "far" ? F.prev : "none";
  s.onchange && s.onchange();
}
function controls() {
  const api = F.api, bar = api.$("vfit").parentElement, el = document.createElement("div");
  el.id = "farbar"; el.className = "pbar";
  const opts = F.rows.map((r, i) => `<option value="${i}">${r.index}</option>`).join("");
  el.innerHTML = `<b title="regions of the cortex label far from any WM label (${F.file}): the largest first">far cortex</b>
    <button id="farprev" title="the region before">‹</button>
    <label>region <select id="farsel">${opts}</select> of ${F.rows.length}</label>
    <button id="farnext" title="the next region">›</button>
    <span id="farinfo"></span>
    <label title="the regions over the echo (the label menu's choice: far cortex)"><input type="checkbox" id="farshow"> show</label>`;
  const key = api.$("bvkey"); (key || bar).after(el);
  const $ = api.$;
  $("farprev").onclick = () => go(F.at - 1);
  $("farnext").onclick = () => go(F.at + 1);
  $("farsel").onchange = () => go(Number($("farsel").value));
  $("farshow").onchange = () => show($("farshow").checked);
  F.at = F.rows.length ? 0 : -1; say();
}

const hooks = {
  async init(api) {
    F.api = api;
    let L; try { const r = await fetch("/far/regions"); if (!r.ok) return; L = await r.json(); } catch { return; }
    F.rows = L.rows; F.file = L.file; controls();
  },
};
(window.BVP = window.BVP || []).push(hooks);
