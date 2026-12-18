const $ = (s) => document.querySelector(s);
const fmt = (n) => (n * 100).toFixed(1) + "%";
const label = (s) => s.replace(/_/g, " ");
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const norm = (c) => String(c).trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
const api = async (url, method = "GET", body) => {
  const r = await fetch(url, { method, headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined });
  const d = await r.json();
  if (d.error) throw new Error(d.error);
  return d;
};

function showTab(name) {
  document.querySelectorAll(".tab,.panel").forEach((e) => e.classList.remove("active"));
  document.querySelector(`.tab[data-tab="${name}"]`).classList.add("active");
  $("#" + name).classList.add("active");
}
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => showTab(t.dataset.tab)));

function bars(el, rows, max, valFn) {
  el.innerHTML = rows.map((r) =>
    `<div class="bar"><span class="n" title="${esc(r[0])}">${esc(label(r[0]))}</span>
     <span class="t"><span class="f" style="width:${Math.max(2, (r[1] / max) * 100)}%"></span></span>
     <span class="v">${valFn(r[1])}</span></div>`).join("");
}

/* ---------------- Prediksi ---------------- */
async function loadSchema() {
  const d = await (await fetch("/api/schema")).json();
  $("#demoBanner").hidden = !d.demo;
  $("#fields").innerHTML = d.schema.map((s) => {
    if (s.type === "cat")
      return `<div><label>${esc(label(s.name))}</label><select name="${esc(s.name)}">${
        s.options.map((o) => `<option>${esc(o)}</option>`).join("")}</select></div>`;
    const step = s.max - s.min > 20 ? 1 : "any";
    return `<div><label>${esc(label(s.name))}</label><input type="number" name="${esc(s.name)}" step="${step}"
      value="${Math.round(s.median * 100) / 100}" min="${s.min}"></div>`;
  }).join("");
  setupNetto();  
}
/* ---------- Netto otomatis: bruto - diskon + ongkir - subsidi ---------- */
const numField = (re, exclude = []) =>
  [...document.querySelectorAll("#fields input[type=number]")].find((el) => re.test(el.name) && !exclude.includes(el));

function setupNetto() {
  const netto = numField(/netto/), bruto = numField(/bruto/), subsidi = numField(/subsidi/);
  const ongkir = numField(/ongkos_kirim|ongkir/, [subsidi]), diskon = numField(/diskon|voucher/);
  if (!netto || !bruto || !ongkir || !subsidi) return;  // dataset lain tanpa kolom ini -> lewati
  netto.readOnly = true;
  netto.classList.add("auto");
  netto.title = "Dihitung otomatis: bruto - diskon + ongkir - subsidi";
  netto.previousElementSibling.textContent += " (otomatis)";
  const v = (el) => parseFloat(el?.value) || 0;
  const hitung = () => { netto.value = v(bruto) - v(diskon) + v(ongkir) - v(subsidi); };
  [bruto, diskon, ongkir, subsidi].forEach((el) => el && el.addEventListener("input", hitung));
  hitung();
  window.hitungNetto = hitung;
}
$("#form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const body = Object.fromEntries(new FormData(e.target).entries());
  const r = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const d = await r.json();
  if (d.error) { alert(d.error); return; }
  $("#placeholder").hidden = true; $("#out").hidden = false;
  const b = $("#badge");
  b.textContent = "Sensitivitas " + d.label;
  b.className = "badge " + (["Rendah", "Sedang", "Tinggi"].includes(d.label) ? "b-" + d.label : "b-x");
  $("#advice").textContent = d.saran;
  bars($("#probs"), Object.entries(d.probabilitas), 1, fmt);
  renderDetail(d);
  if (window.innerWidth < 800) $("#result").scrollIntoView({ behavior: "smooth" });
});
const cls = (l) => (["Rendah", "Sedang", "Tinggi"].includes(l) ? l : "x");
const pill = (l) => `<span class="pill p-${cls(l)}">${esc(l)}</span>`;

function renderDetail(d) {
  $("#skor").textContent = d.skor + "/100";
  const f = $("#skorFill"); f.style.width = d.skor + "%"; f.className = "fill-" + cls(d.label);
  const k = d.keyakinan;
  $("#conf").innerHTML = `<b>Keyakinan ${esc(k.level.toLowerCase())}</b> (${fmt(k.nilai)}${k.kedua ? `, selisih ${fmt(k.selisih)} dari kelas ${esc(k.kedua)}` : ""}). ${esc(k.keterangan)}`;
  $("#conf").className = "conf c-" + k.level;
  $("#ringkasan").textContent = d.ringkasan;
  $("#arti").innerHTML = `<b>Arti kelas ${esc(d.label)}:</b> ${esc(d.arti)}`;

  $("#indikator").innerHTML = d.indikator.map((i) => {
    const cmp = Object.entries(i.pembanding);
    return `<div class="ind"><div class="ind-top"><span>${esc(i.nama)}</span><b>${esc(i.nilai)}</b></div>
      <div class="muted small">${esc(i.keterangan)}</div>
      ${cmp.length ? `<div class="ind-cmp">Median data: ${cmp.map(([l, v]) => `${pill(l)} ${esc(v)}`).join(" ")}</div>` : ""}</div>`;
  }).join("");

  $("#faktor").innerHTML = d.faktor.length ? d.faktor.map((x) => {
    const up = x.efek > 0, w = Math.min(100, Math.abs(x.efek) * 100);
    return `<div class="fk"><div class="fk-top"><span class="fk-n">${esc(x.fitur)}</span>
      <span class="fk-e ${up ? "up" : "down"}">${up ? "+" : "−"}${(Math.abs(x.efek) * 100).toFixed(1)} poin</span></div>
      <div class="fk-bar"><span class="${up ? "up" : "down"}" style="width:${Math.max(3, w)}%"></span></div>
      <div class="muted small">Nilai ${esc(x.nilai)} (acuan ${esc(x.acuan)}) → ${esc(x.arah)}</div></div>`;
  }).join("") : `<p class="muted small">Tidak ada fitur yang menonjol; nilai input mirip data pada umumnya.</p>`;

  $("#saranList").innerHTML = d.saran_detail.map((s) =>
    `<li><div class="sr-top"><b>${esc(s.judul)}</b><span class="prio pr-${esc(s.prioritas)}">Prioritas ${esc(s.prioritas.toLowerCase())}</span></div>
     <div>${esc(s.detail)}</div></li>`).join("");

  const g = d.gabungan;
  $("#gabungan").innerHTML = g ? `<div class="gab"><b>Jika saran utama diterapkan bersamaan</b>
    <div>${g.perubahan.map(esc).join(" · ")}</div>
    <div class="gab-r">${pill(d.label)} skor ${g.skor_awal} <span>→</span> ${pill(g.label)} skor ${g.skor}</div></div>` : "";

  $("#simulasi").innerHTML = d.simulasi.map((s) => `<div class="sim">
    <div class="sim-top"><b>${esc(s.judul)}</b><span class="muted small">saat ini: ${esc(s.saat_ini)}</span></div>
    <table class="simt"><tr><th>Pilihan</th><th>Kelas</th><th>Skor</th></tr>${
      s.opsi.map((o) => `<tr class="${o.pilihan === s.saat_ini ? "cur" : ""}"><td>${esc(o.pilihan)}</td><td>${pill(o.label)}</td><td>${o.skor}</td></tr>`).join("")}</table>
    <p class="small ${s.dampak > 0 ? "sim-ok" : "muted"}">${esc(s.rekomendasi)}</p></div>`).join("");
}
/* ---------------- Performa Model ---------------- */
async function loadMetrics() {
  const m = await (await fetch("/api/metrics")).json();
  $("#stats").innerHTML = [
    [fmt(m.accuracy), "Akurasi (data uji)"], [fmt(m.f1_macro), "F1 macro"],
    [m.baris.toLocaleString("id-ID"), "Baris data"], [m.model_terbaik, "Model terbaik"],
  ].map(([v, l]) => `<div class="stat"><b style="font-size:${v.length > 9 ? "1.05rem" : "1.5rem"}">${esc(v)}</b><span>${l}</span></div>`).join("");
  $("#compare").innerHTML = `<table><tr><th>Model</th><th>Akurasi</th><th>F1</th></tr>${
    m.perbandingan.map((r) => `<tr class="${r.model === m.model_terbaik ? "best" : ""}"><td>${r.model}</td><td>${fmt(r.accuracy)}</td><td>${fmt(r.f1_macro)}</td></tr>`).join("")}</table>`;
  const dm = Math.max(...Object.values(m.distribusi));
  bars($("#dist"), Object.entries(m.distribusi), dm, (v) => v.toLocaleString("id-ID"));
  $("#cm").innerHTML = `<table class="cm"><tr><th>Aktual \\ Prediksi</th>${m.labels.map((l) => `<th>${l}</th>`).join("")}</tr>${
    m.confusion_matrix.map((row, i) => `<tr><td>${m.labels[i]}</td>${row.map((v, j) => `<td class="${i === j ? "diag" : ""}">${v}</td>`).join("")}</tr>`).join("")}</table>`;
  const top = m.importance.slice(0, 8), mx = Math.max(top[0].nilai, 0.0001);
  bars($("#imp"), top.map((t) => [t.fitur, Math.max(t.nilai, 0)]), mx, (v) => v.toFixed(3));
  $("#targetInfo").textContent = "Target: " + m.target.mode + " → " + m.target.kolom;
}

/* ---------------- Manajemen Data (CRUD) ---------------- */
const S = { q: "", sort: "", dir: "asc", page: 1, per: 15, pages: 1, sel: new Set(), cols: [], idc: null, rows: {} };
const note = (t, err = false) => { const m = $("#dataMsg"); m.textContent = t; m.className = err ? "err" : "muted"; };

async function loadData() {
  const p = new URLSearchParams({ q: S.q, sort: S.sort, dir: S.dir, page: S.page, per_page: S.per });
  let d;
  try { d = await api("/api/data?" + p); } catch (e) { note(e.message, true); return; }
  Object.assign(S, { cols: d.columns, idc: d.id_col, page: d.page, pages: d.pages });
  S.rows = Object.fromEntries(d.rows.map((r) => [r._i, r]));
  $("#staleBar").hidden = d.perubahan === 0;
  $("#staleTxt").textContent = `${d.perubahan} perubahan data belum dipakai untuk melatih model.`;
  const arrow = (c) => (S.sort === c ? (S.dir === "asc" ? " ▲" : " ▼") : "");
  $("#dtable").innerHTML = `<thead><tr><th><input type="checkbox" id="chkAll" title="Pilih semua di halaman ini"></th>${
    d.columns.map((c) => `<th class="sortable" data-col="${esc(c.name)}">${esc(label(c.name))}${arrow(c.name)}</th>`).join("")}<th>Aksi</th></tr></thead><tbody>${
    d.rows.map((r) => `<tr data-i="${r._i}"><td><input type="checkbox" class="chk" ${S.sel.has(r._i) ? "checked" : ""}></td>${
      d.columns.map((c) => `<td title="${esc(r[c.name])}">${esc(r[c.name])}</td>`).join("")}<td class="act">
      <button class="lnk" data-a="pred">Prediksi</button><button class="lnk" data-a="edit">Ubah</button><button class="lnk del" data-a="del">Hapus</button></td></tr>`).join("")
    || `<tr><td colspan="${d.columns.length + 2}" class="muted">Tidak ada data.</td></tr>`}</tbody>`;
  $("#pinfo").textContent = `Halaman ${d.page} dari ${d.pages} · ${d.total.toLocaleString("id-ID")} data` +
    (d.total !== d.total_all ? ` (dari ${d.total_all.toLocaleString("id-ID")})` : "") + (d.demo ? " · data demo" : "");
  $("#prev").disabled = d.page <= 1; $("#next").disabled = d.page >= d.pages;
  $("#btnDelSel").disabled = S.sel.size === 0;
  $("#btnDelSel").textContent = S.sel.size ? `Hapus Terpilih (${S.sel.size})` : "Hapus Terpilih";
}

const reload = async (msg) => { S.sel.clear(); await loadData(); if (msg) note(msg); };

let timer;
$("#q").addEventListener("input", (e) => { clearTimeout(timer); timer = setTimeout(() => { S.q = e.target.value.trim(); S.page = 1; loadData(); }, 300); });
$("#per").addEventListener("change", (e) => { S.per = +e.target.value; S.page = 1; loadData(); });
$("#prev").addEventListener("click", () => { S.page--; loadData(); });
$("#next").addEventListener("click", () => { S.page++; loadData(); });

$("#dtable").addEventListener("click", async (e) => {
  const th = e.target.closest("th.sortable");
  if (th) {
    S.dir = S.sort === th.dataset.col && S.dir === "asc" ? "desc" : "asc";
    S.sort = th.dataset.col; S.page = 1; loadData(); return;
  }
  if (e.target.id === "chkAll") {
    document.querySelectorAll(".chk").forEach((c) => {
      c.checked = e.target.checked;
      const i = +c.closest("tr").dataset.i;
      e.target.checked ? S.sel.add(i) : S.sel.delete(i);
    });
    loadData(); return;
  }
  const tr = e.target.closest("tr[data-i]");
  if (!tr) return;
  const i = +tr.dataset.i;
  if (e.target.classList.contains("chk")) {
    e.target.checked ? S.sel.add(i) : S.sel.delete(i);
    $("#btnDelSel").disabled = S.sel.size === 0;
    $("#btnDelSel").textContent = S.sel.size ? `Hapus Terpilih (${S.sel.size})` : "Hapus Terpilih";
    return;
  }
  const a = e.target.dataset.a;
  if (a === "edit") openForm(i);
  if (a === "pred") predictFrom(S.rows[i]);
  if (a === "del" && confirm("Hapus data ini?")) {
    try { await api("/api/data/" + i, "DELETE"); await reload("Data dihapus."); } catch (err) { note(err.message, true); }
  }
});

$("#btnDelSel").addEventListener("click", async () => {
  if (!confirm(`Hapus ${S.sel.size} data terpilih?`)) return;
  try { const n = S.sel.size; await api("/api/data/bulk-delete", "POST", { ids: [...S.sel] }); await reload(`${n} data dihapus.`); }
  catch (err) { note(err.message, true); }
});

function openForm(i = null) {
  const row = i === null ? {} : S.rows[i];
  $("#dform").dataset.i = i ?? "";
  $("#dtitle").textContent = i === null ? "Tambah Data Transaksi" : "Ubah Data Transaksi";
  $("#dfields").innerHTML = S.cols.map((c, k) => {
    const n = esc(c.name), v = esc(row[c.name] ?? "");
    let inp;
    if (c.type === "num") inp = `<input name="${n}" type="number" step="any" value="${v}">`;
    else if (c.type === "date") inp = `<input name="${n}" type="date" value="${v}">`;
    else if (c.type === "datetime") inp = `<input name="${n}" type="datetime-local" step="1" value="${v.replace(" ", "T")}">`;
    else if (c.type === "text" && c.long) inp = `<textarea name="${n}" rows="4">${v}</textarea>`;
    else if (c.type === "cat")
      inp = `<input name="${n}" list="dl${k}" value="${v}" autocomplete="off"><datalist id="dl${k}">${c.options.map((o) => `<option value="${esc(o)}">`).join("")}</datalist>`;
    else inp = `<input name="${n}" type="text" value="${v}">`;
    if (c.name === S.idc && i === null) inp = inp.replace("<input", '<input placeholder="otomatis"');
    return `<div${c.long ? ' style="grid-column:1/-1"' : ""}><label>${esc(label(c.name))}</label>${inp}</div>`;
  }).join("");
  $("#dlg").showModal();
}

$("#btnAdd").addEventListener("click", () => openForm());
$("#dcancel").addEventListener("click", () => $("#dlg").close());
$("#dform").addEventListener("submit", async (e) => {
  e.preventDefault();
  const i = e.target.dataset.i, body = Object.fromEntries(new FormData(e.target).entries());
  try {
    await api(i === "" ? "/api/data" : "/api/data/" + i, i === "" ? "POST" : "PUT", body);
    $("#dlg").close();
    if (i === "") { S.q = ""; S.sort = ""; S.page = 1e9; $("#q").value = ""; }  // lompat ke data baru (halaman terakhir)
    await reload(i === "" ? "Data ditambahkan." : "Data diperbarui.");
  } catch (err) { alert(err.message); }
});

// function predictFrom(row) {
//   const rec = {}; let tgl = null;
//   Object.entries(row).forEach(([k, v]) => {
//     rec[norm(k)] = v;
//     if (/tanggal|date|waktu|time/.test(norm(k)) && !isNaN(Date.parse(v))) tgl = new Date(v);
//   });
//   if (tgl) { rec.bulan = tgl.getMonth() + 1; rec.hari_minggu = (tgl.getDay() + 6) % 7; }
//   document.querySelectorAll("#fields [name]").forEach((el) => {
//     const v = rec[el.name];
//     if (v === undefined || v === "") return;
//     if (el.tagName === "SELECT" && ![...el.options].some((o) => o.value === v)) return;
//     el.value = v;
//   });
//   window.hitungNetto?.();
//   showTab("predict");
//   $("#form").requestSubmit();
// }

$("#btnRetrain").addEventListener("click", async (e) => {
  const b = e.target; b.disabled = true; b.textContent = "Melatih model...";
  try {
    const m = await api("/api/data/retrain", "POST");
    await Promise.all([loadSchema(), loadMetrics(), loadData()]);
    note(`Model dilatih ulang: ${m.model_terbaik}, akurasi ${fmt(m.accuracy)}.`);
  } catch (err) { note(err.message, true); }
  b.disabled = false; b.textContent = "Latih Ulang Model";
});

/* ---------------- Latih Ulang (unggah CSV) ---------------- */
$("#upload").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(); fd.append("file", $("#file").files[0]);
  $("#trainMsg").textContent = "Melatih model, mohon tunggu...";
  const r = await fetch("/api/train", { method: "POST", body: fd });
  const d = await r.json();
  if (d.error) { $("#trainMsg").textContent = "Gagal: " + d.error; return; }
  $("#trainMsg").textContent = `Selesai. Model terbaik ${d.model_terbaik}, akurasi ${fmt(d.accuracy)}.`;
  S.sel.clear(); S.page = 1;
  await loadSchema(); await loadMetrics(); await loadData();
});

loadSchema(); loadMetrics(); loadData();
