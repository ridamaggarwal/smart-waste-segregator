/* Smart Waste Segregator — frontend (design imported from Claude Design).
 *
 * Drives the imported UI with the REAL webcam + backend model.
 * States: IDLE -> CLASSIFIED -> READY (bin auto-opens) -> RESETTING -> IDLE
 *
 * Display is BIN-only (green/blue/red): the model recognises the specific item
 * under the hood for a 99% correct bin, but the UI never shows the material —
 * so a metal read as plastic still correctly shows BLUE.
 */

// ---- Tunables -------------------------------------------------------------
const POLL_MS = 500;          // capture+predict every 500 ms
const CONF_THRESHOLD = 0.75;  // bin confidence must exceed this (lenient = throws easily)
const STABLE_COUNT = 3;       // for 3 consecutive polls (~1.5 s)
const CLASSIFIED_MS = 1100;   // "Got it!" beat before the bin opens
const OPEN_MS = 4000;         // bin stays open, then auto-closes
const RESET_MS = 900;         // "resetting" beat before back to IDLE
const MIN_OBJECTNESS = 0.02;  // below this the box is "empty" -> never triggers
const MIN_MARGIN = 0.05;      // top bin must beat the runner-up bin by this much (lenient)

// ---- Bin metadata ---------------------------------------------------------
const BIN = {
  green: { label: "GREEN BIN", desc: "Wet / food waste", color: "#21c063" },
  blue:  { label: "BLUE BIN",  desc: "Dry / recyclable", color: "#2f6fed" },
  red:   { label: "RED BIN",   desc: "Hazardous (batteries)", color: "#e5484d" },
};
const MACHINE = {
  IDLE:       { color: "#8b9297", label: "WATCHING" },
  CLASSIFIED: { color: "#e0a021", label: "IDENTIFIED" },
  READY:      { color: "#21c063", label: "BIN OPEN" },
  RESETTING:  { color: "#3b82f6", label: "RESETTING" },
};

// ---- Elements -------------------------------------------------------------
const $ = (id) => document.getElementById(id);
const video = $("video"), frozen = $("frozen"), canvas = $("canvas");
const scan = $("scan"), pillDot = $("pill-dot"), pillLabel = $("pill-label");
const camStatus = $("cam-status"), pips = [$("pip1"), $("pip2"), $("pip3")];
const resultCard = $("result-card"), resultEmpty = $("result-empty"), resultFull = $("result-full");
const resultSwatch = $("result-swatch"), resultBinEl = $("result-bin"), resultDesc = $("result-desc");
const resultConf = $("result-conf"), confFill = $("conf-fill");
const idleIcon = $("idle-icon"), idleTitle = $("idle-title"), idleSub = $("idle-sub");
const readyFooter = $("ready-footer");
const binCards = { green: $("bin-green"), blue: $("bin-blue"), red: $("bin-red") };
const binStates = { green: $("state-green"), blue: $("state-blue"), red: $("state-red") };
const openBanner = $("open-banner"), openBinName = $("open-bin-name"), openCount = $("open-count");

// Detection-reticle overlay (centred targeting box).
const overlay = $("overlay");
const octx = overlay.getContext("2d");
let curBox = null;                          // box in overlay CSS px {x,y,w,h}
let boxRAF = null, lastDetect = 0;

// ---- State ----------------------------------------------------------------
let machine = "IDLE";
let pollTimer = null, seqTimer = null, countTimer = null;
let stableClass = null, stableHits = 0;
let liveTop = null, liveConf = 0;      // current top bin this poll (for feedback)
let unknownItem = false;               // OOD: object present but not recognised
let result = null;                     // { bin, conf }

// ---- Camera ---------------------------------------------------------------
async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: 640, height: 480 }, audio: false,
    });
    video.srcObject = stream;
    await video.play();
    sizeOverlay();
    window.addEventListener("resize", sizeOverlay);
    boxRAF = requestAnimationFrame(boxLoop);
    startPolling();
  } catch (err) {
    camStatus.textContent = "Camera error";
    idleTitle.textContent = "Camera blocked";
    idleSub.textContent = err.message + " — use http://127.0.0.1:5000";
  }
}

function captureFrame() {
  const w = video.videoWidth || 640, h = video.videoHeight || 480;
  canvas.width = w; canvas.height = h;
  canvas.getContext("2d").drawImage(video, 0, 0, w, h);
  return canvas.toDataURL("image/jpeg", 0.7);
}

// Crop to the reticle region before classifying, so the model sees mostly the
// OBJECT (like its training images) instead of the whole scene (face/shirt/
// background). Big reduction in background-driven misclassification — no retrain.
const _cropCanvas = document.createElement("canvas");
_cropCanvas.width = _cropCanvas.height = 224;
const _cropCtx = _cropCanvas.getContext("2d", { willReadFrequently: true });
let lastObjectness = 1;                      // edge density of the last crop (0..1)

function captureCrop() {
  const vw = video.videoWidth || 640, vh = video.videoHeight || 480;
  const S = Math.min(vw, vh);
  const side = 0.62 * S;                    // a bit wider than the reticle — forgiving of off-centre items
  const sx = vw / 2 - side / 2, sy = vh / 2 - side / 2;
  _cropCtx.drawImage(video, sx, sy, side, side, 0, 0, 224, 224);
  lastObjectness = objectnessOf();
  return _cropCanvas.toDataURL("image/jpeg", 0.85);
}

// Fraction of pixels in the box with a notable brightness edge. A blank wall /
// empty box is ~0; any real object (edges, text, shape) is well above. Used to
// refuse triggering on an empty view even if the model guesses a class.
function objectnessOf() {
  const { data } = _cropCtx.getImageData(0, 0, 224, 224);
  let edges = 0, count = 0;
  for (let y = 0; y < 224; y += 2) {
    for (let x = 0; x < 222; x += 2) {
      const i = (y * 224 + x) * 4, j = (y * 224 + x + 2) * 4;
      const l1 = data[i] * 0.299 + data[i + 1] * 0.587 + data[i + 2] * 0.114;
      const l2 = data[j] * 0.299 + data[j + 1] * 0.587 + data[j + 2] * 0.114;
      if (Math.abs(l1 - l2) > 22) edges++;
      count++;
    }
  }
  return edges / count;
}

// ---- Polling / detection loop --------------------------------------------
function startPolling() {
  if (pollTimer) return;
  machine = "IDLE";
  stableClass = null; stableHits = 0;
  pollTimer = setInterval(pollOnce, POLL_MS);
  applyView();
}
function stopPolling() { clearInterval(pollTimer); pollTimer = null; }

async function pollOnce() {
  if (machine !== "IDLE") return;

  const img = captureCrop();          // also computes lastObjectness
  if (lastObjectness < MIN_OBJECTNESS) {
    // Empty / blank box: don't classify, don't accumulate — can't false-trigger.
    liveTop = "background"; liveConf = 1;
    stableClass = null; stableHits = 0; unknownItem = false;
    applyView();
    return;
  }

  let data;
  try {
    const resp = await fetch("/predict", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: img }),   // classify the reticle, not the whole scene
    });
    data = await resp.json();
  } catch (e) { camStatus.textContent = "Server error"; return; }
  if (data.error) { camStatus.textContent = data.error; return; }

  const binName = data.class;        // bin (derived from item on the backend)
  const conf = data.confidence;      // bin confidence
  liveTop = binName; liveConf = conf;

  // Open-set reject: if the item's fingerprint is unlike anything trained on,
  // it's UNKNOWN — don't sort (this is what stops a pen reading "battery 90%").
  const known = data.is_known !== false;
  // Margin: top bin must clearly beat the runner-up bin.
  const bvals = Object.values(data.bin_confidences || {}).sort((a, b) => b - a);
  const margin = (bvals[0] || 0) - (bvals[1] || 0);
  unknownItem = binName !== "background" && (!known || margin < MIN_MARGIN);

  const qualifies = known && binName !== "background"
    && conf > CONF_THRESHOLD && margin >= MIN_MARGIN;
  if (qualifies && binName === stableClass) stableHits += 1;
  else if (qualifies) { stableClass = binName; stableHits = 1; }
  else { stableClass = null; stableHits = 0; }

  if (stableHits >= STABLE_COUNT) { classify(stableClass, conf); return; }
  applyView();
}

// ---- Transitions ----------------------------------------------------------
function classify(binName, conf) {
  stopPolling();
  frozen.src = captureFrame();       // freeze the identified frame
  frozen.hidden = false; video.hidden = true;
  result = { bin: binName, conf: Math.round(conf * 100) };
  machine = "CLASSIFIED";
  applyView();

  fetch("/trigger-sort", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ class: binName }),
  }).catch(() => {});

  clearTimeout(seqTimer);
  seqTimer = setTimeout(() => { machine = "READY"; applyView(); openThenClose(); }, CLASSIFIED_MS);
}

function openThenClose() {
  let remaining = Math.round(OPEN_MS / 1000);
  openCount.textContent = `closing in ${remaining}s`;
  clearInterval(countTimer);
  countTimer = setInterval(() => {
    remaining -= 1;
    openCount.textContent = remaining > 0 ? `closing in ${remaining}s` : "closing…";
    if (remaining <= 0) clearInterval(countTimer);
  }, 1000);

  clearTimeout(seqTimer);
  seqTimer = setTimeout(() => {
    clearInterval(countTimer);
    fetch("/confirm-drop", { method: "POST" }).catch(() => {});
    machine = "RESETTING"; applyView();
    clearTimeout(seqTimer);
    seqTimer = setTimeout(reset, RESET_MS);
  }, OPEN_MS);
}

function reset() {
  result = null;
  frozen.hidden = true; video.hidden = false;
  startPolling();
}

// ---- Detection reticle (centred targeting box) ----------------------------
function sizeOverlay() {
  const dpr = window.devicePixelRatio || 1;
  const w = overlay.clientWidth, h = overlay.clientHeight;
  overlay.width = Math.round(w * dpr);
  overlay.height = Math.round(h * dpr);
  octx.setTransform(dpr, 0, 0, dpr, 0, 0);   // draw in CSS pixels
}

// A classifier has no box coordinates, and background subtraction fails when
// the subject fills the frame (hand/face/shirt leave no background). So we draw
// a fixed CENTRED reticle — "align the item in the box" — clean and predictable.
function centerBox(t) {
  const W = overlay.clientWidth, H = overlay.clientHeight;
  const base = Math.min(W, H) * 0.52;
  const s = base * (1 + Math.sin(t / 800) * 0.012);   // subtle breathing
  return { x: (W - s) / 2, y: (H - s) / 2, w: s, h: s };
}

function drawBox() {
  octx.clearRect(0, 0, overlay.clientWidth, overlay.clientHeight);
  if (!curBox) return;

  // Colour + label: locked class when classified, live bin while reading,
  // else a neutral "align here" reticle with no chip.
  let color, label;
  if (machine !== "IDLE" && result) {
    color = BIN[result.bin].color;
    label = `${BIN[result.bin].label.split(" ")[0].toUpperCase()} ${result.conf}%`;
  } else if (liveTop && BIN[liveTop]) {
    color = BIN[liveTop].color;
    label = `${BIN[liveTop].label.split(" ")[0].toUpperCase()} ${Math.round(liveConf * 100)}%`;
  } else {
    color = "rgba(255,255,255,.55)";
    label = null;
  }

  const { x, y, w, h } = curBox;
  const lw = Math.max(2, overlay.clientWidth * 0.006);

  // faint full rect
  octx.lineWidth = lw;
  octx.strokeStyle = color;
  octx.globalAlpha = label ? 0.5 : 0.3;
  roundRect(x, y, w, h, 14); octx.stroke();

  // bright corner brackets (the "beautiful" bit)
  octx.globalAlpha = 1;
  octx.lineWidth = lw * 1.8;
  octx.lineCap = "round";
  const c = Math.min(w, h) * 0.16;
  const seg = [
    [x, y + c, x, y, x + c, y],                 // TL
    [x + w - c, y, x + w, y, x + w, y + c],     // TR
    [x, y + h - c, x, y + h, x + c, y + h],     // BL
    [x + w - c, y + h, x + w, y + h, x + w, y + h - c], // BR
  ];
  octx.strokeStyle = color;
  for (const [x1, y1, x2, y2, x3, y3] of seg) {
    octx.beginPath(); octx.moveTo(x1, y1); octx.lineTo(x2, y2); octx.lineTo(x3, y3); octx.stroke();
  }

  // label chip centred above the box
  if (label) {
    octx.font = '700 15px "Space Grotesk", system-ui, sans-serif';
    const tw = octx.measureText(label).width;
    const chipH = 24, chipW = tw + 20;
    const cx = x + (w - chipW) / 2;
    let cy = y - chipH - 8;
    if (cy < 2) cy = y + 8;
    octx.fillStyle = color;
    roundRect(cx, cy, chipW, chipH, 8); octx.fill();
    octx.fillStyle = "#0a0c0e";
    octx.textBaseline = "middle";
    octx.textAlign = "center";
    octx.fillText(label, cx + chipW / 2, cy + chipH / 2 + 1);
    octx.textAlign = "left";
  }
}

function roundRect(x, y, w, h, r) {
  r = Math.min(r, w / 2, h / 2);
  octx.beginPath();
  octx.moveTo(x + r, y);
  octx.arcTo(x + w, y, x + w, y + h, r);
  octx.arcTo(x + w, y + h, x, y + h, r);
  octx.arcTo(x, y + h, x, y, r);
  octx.arcTo(x, y, x + w, y, r);
  octx.closePath();
}

function boxLoop(t) {
  boxRAF = requestAnimationFrame(boxLoop);
  if (t - lastDetect < 33) return;            // ~30 fps for smooth breathing
  lastDetect = t;
  curBox = centerBox(t);
  drawBox();
}

// ---- Render ---------------------------------------------------------------
function applyView() {
  const m = MACHINE[machine];
  const lockColor = result ? BIN[result.bin].color : m.color;

  // Camera chrome
  scan.style.background = `linear-gradient(90deg, transparent, ${lockColor}, transparent)`;
  scan.style.boxShadow = `0 0 16px ${lockColor}`;
  pillDot.style.background = m.color;
  pillLabel.style.color = m.color;
  pillLabel.textContent = m.label;
  $("status-pill").style.borderColor = m.color;

  // Camera status text + pips
  if (machine === "IDLE") {
    if (stableHits > 0 && liveTop && BIN[liveTop]) {
      camStatus.textContent = `Reading ${BIN[liveTop].label.split(" ")[0]}… hold steady`;
    } else if (unknownItem) {
      camStatus.textContent = "🤔 Unrecognised — show a clear waste item";
    } else {
      camStatus.textContent = "Center the item so it fills the box";
    }
  } else if (machine === "CLASSIFIED") camStatus.textContent = "Got it!";
  else if (machine === "READY") camStatus.textContent = "Sorted — drop it in";
  else camStatus.textContent = "Resetting…";

  pips.forEach((pip, i) => {
    if (machine !== "IDLE") pip.style.background = lockColor;
    else pip.style.background = stableHits >= i + 1 ? m.color : "rgba(255,255,255,.1)";
  });

  // Result card
  const hasResult = result && (machine === "CLASSIFIED" || machine === "READY");
  resultFull.hidden = !hasResult;
  resultEmpty.hidden = hasResult;
  resultCard.style.borderColor = hasResult ? BIN[result.bin].color : "var(--line)";

  if (hasResult) {
    const b = BIN[result.bin];
    resultSwatch.style.background = b.color;
    resultSwatch.style.boxShadow = `0 0 22px ${b.color}`;
    resultBinEl.textContent = b.label;
    resultBinEl.style.color = b.color;
    resultDesc.textContent = b.desc;
    resultConf.textContent = result.conf + "%";
    resultConf.style.color = b.color;
    confFill.style.width = result.conf + "%";
    confFill.style.background = b.color;
  } else {
    idleIcon.textContent = machine === "RESETTING" ? "↻" : "⌕";
    idleTitle.textContent = machine === "RESETTING" ? "Resetting…" : "Waiting for an item";
    idleSub.textContent = machine === "RESETTING"
      ? "ready again in a moment"
      : "center the item so it fills the box, and hold steady";
  }

  // Big OPEN banner — shown only while the flap is open (READY)
  const isOpen = machine === "READY" && result;
  openBanner.hidden = !isOpen;
  if (isOpen) {
    const b = BIN[result.bin];
    openBanner.style.setProperty("--oc", b.color);
    openBinName.textContent = b.label;
  }

  // Bins strip — visualise each servo-driven flap (closed / opening / open / closing)
  for (const k of ["green", "blue", "red"]) {
    const card = binCards[k];
    const c = BIN[k].color;
    const active = result && result.bin === k;
    let cls = "", state = "CLOSED";
    if (active && machine === "CLASSIFIED") { cls = "opening"; state = "OPENING…"; }
    else if (active && machine === "READY") { cls = "open"; state = "● OPEN"; }
    else if (active && machine === "RESETTING") { cls = "closing"; state = "CLOSING…"; }
    card.classList.remove("opening", "open", "closing");
    if (cls) card.classList.add(cls);
    binStates[k].textContent = state;
    // JS sets the colour tint (avoids relying on color-mix for the card bg)
    card.style.background = cls ? c + "1e" : "var(--panel)";
  }
}

applyView();
startCamera();
