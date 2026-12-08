const $ = (id) => document.getElementById(id);
const fileInput = $("file"), drop = $("drop"), preview = $("preview"), go = $("go"), statusEl = $("status");
let current = null;

function setStatus(msg, isError = false) {
  statusEl.textContent = msg;
  statusEl.classList.toggle("error", isError);
}

// Phone photos can be 5–12 MB and the model only needs about 224 px, so shrink big ones before uploading.
async function shrink(file) {
  const bmp = await createImageBitmap(file); // also applies the photo's rotation flag
  const scale = Math.min(1, 1280 / Math.max(bmp.width, bmp.height));
  if (scale === 1 && file.size <= 2 * 1024 * 1024) { bmp.close(); return file; }
  const c = document.createElement("canvas");
  c.width = Math.round(bmp.width * scale);
  c.height = Math.round(bmp.height * scale);
  c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
  bmp.close();
  const blob = await new Promise((done) => c.toBlob(done, "image/jpeg", 0.9));
  return new File([blob], "leaf.jpg", { type: "image/jpeg" });
}

async function pick(file) {
  $("result").hidden = true;
  if (!file) return;
  if (!/^image\/(jpeg|png|webp)$/.test(file.type)) return setStatus("Please choose a JPG, PNG or WebP photo.", true);
  if (file.size > 50 * 1024 * 1024) return setStatus("That photo is over 50 MB. Try a smaller one.", true);
  try { current = await shrink(file); }
  catch { return setStatus("That photo could not be read. Try a different JPG or PNG.", true); }
  file = current;
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  $("drop-text").textContent = "Choose a different photo";
  go.disabled = false;
  setStatus("");
}

fileInput.addEventListener("change", () => pick(fileInput.files[0]));
["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (ev) => pick(ev.dataTransfer.files[0]));
// A drop outside the box must not make the browser open the file.
["dragover", "drop"].forEach((e) => window.addEventListener(e, (ev) => ev.preventDefault()));

$("form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (!current) return;
  go.disabled = true;
  drop.classList.add("scanning");
  setStatus("Looking at your leaf…");
  $("result").hidden = true;
  try {
    const body = new FormData();
    body.append("file", current);
    // The model answers in well under a second. Show the scan for at least 1.6 s so the work is visible;
    // a slower answer is shown as soon as it arrives.
    const t0 = performance.now();
    const res = await fetch("/predict", { method: "POST", body });
    const data = await res.json();
    if (!reduceMotion) await new Promise((done) => setTimeout(done, Math.max(0, 1600 - (performance.now() - t0))));
    if (!res.ok) throw new Error(data.detail || "Something went wrong. Try again, or try a different photo.");
    show(data);
    setStatus("");
  } catch (err) {
    setStatus(err.message || "Could not reach the server. Check your connection and try again.", true);
  } finally {
    drop.classList.remove("scanning");
    go.disabled = false;
  }
});

const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

// Counts el's text from 0 up to `to` (a whole number) over 700 ms.
function countUp(el, to) {
  if (reduceMotion) { el.textContent = to; return; }
  const start = performance.now();
  const step = (now) => {
    const t = Math.min((now - start) / 700, 1);
    el.textContent = Math.round(to * (1 - (1 - t) ** 3)); // ease-out
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
  setTimeout(() => { el.textContent = to; }, 750); // animation frames pause in background tabs; always end on the real number
}

function show({ level, results, heatmap }) {
  const top = results[0];
  const label = (r) => `${r.crop} – ${r.disease}`;
  $("top-name").textContent = level === "high" ? label(top) : level === "likely" ? `Likely: ${label(top)}` : "Not sure about this one";
  const note = $("top-note");
  if (level !== "unsure") {
    const n = document.createElement("span");
    note.replaceChildren(n, level === "high"
      ? "% confident. Check the photo matches the leaf you are worried about."
      : "% sure. A reasonable guess, but compare it with your leaf and ask an expert before treating.");
    countUp(n, Math.round(top.confidence * 100));
  } else {
    note.textContent = "Try a clearer, closer photo of a single leaf in good light. Best guesses are below.";
  }
  $("heat").src = heatmap;
  $("heat").parentElement.hidden = !heatmap;
  const list = $("alts");
  list.replaceChildren(...results.map((r) => {
    const li = document.createElement("li");
    const name = document.createElement("span");
    const pct = document.createElement("span");
    const num = document.createElement("span");
    name.textContent = label(r);
    pct.className = "pct";
    pct.append(num, "%");
    countUp(num, Math.round(r.confidence * 100));
    li.append(name, pct);
    return li;
  }));
  $("advice-text").textContent = level !== "unsure" ? top.advice : "Without a confident match, avoid treating the plant based on this result. Ask a local agriculture extension officer.";
  $("result").hidden = false;
  $("top-name").focus(); // moves screen-reader users and keyboard focus to the result; also scrolls it into view
}

// The "How it works" cards rise in once as they scroll into view. Without this script they are simply visible.
if (!reduceMotion && "IntersectionObserver" in window) {
  document.documentElement.classList.add("reveal");
  const seen = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (e.isIntersecting) { e.target.classList.add("in"); seen.unobserve(e.target); }
  }), { threshold: 0.2 });
  document.querySelectorAll(".steps li").forEach((li, i) => { li.style.setProperty("--i", i); seen.observe(li); });
}
