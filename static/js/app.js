/* Studio: upload, settings, generation jobs, exports and the hair mask editor. */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const settingInputs = [...document.querySelectorAll("[data-setting]")];
  const exportButtons = [...document.querySelectorAll("[data-export]")];
  const controls = window.createControls();
  let imageId = null;
  let animationId = null;
  let busy = false;

  /* ---------- helpers ---------- */
  async function api(url, options) {
    let response;
    try {
      response = await fetch(url, options);
    } catch {
      throw new Error("Cannot reach the server. Is app.py still running?");
    }
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.error || "Request failed (" + response.status + ")");
    return body;
  }

  const post = (url, data) =>
    api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

  function notice(message, isError) {
    $("notice").hidden = !message;
    $("notice").textContent = message || "";
    $("notice").classList.toggle("error", !!isError);
  }

  function setBusy(on, text, value) {
    busy = on;
    $("busy").hidden = !on;
    if (text) $("busy-text").textContent = text;
    if (value !== undefined) $("progress").value = value;
    $("generate").disabled = on || !imageId;
    $("upload").disabled = on;
    if ($("sample")) $("sample").disabled = on;
    $("edit-mask").disabled = on || !imageId;
    exportButtons.forEach((b) => { b.disabled = on || !animationId; });
  }

  async function waitFor(job) {
    while (job.status === "queued" || job.status === "running") {
      setBusy(true, job.message + "… " + Math.round(job.progress * 100) + "%", job.progress);
      await new Promise((r) => setTimeout(r, 350));
      job = await api("/api/job/" + job.id);
    }
    if (job.status === "error") throw new Error(job.error);
    return job.result;
  }

  async function guarded(task) {
    if (busy) return;
    notice("");
    setBusy(true, "Working…", 0);
    try {
      await task();
    } catch (error) {
      notice(error.message, true);
    } finally {
      setBusy(false);
    }
  }

  /* ---------- settings ---------- */
  function showValue(input) {
    const output = input.parentElement.querySelector("output");
    if (output) output.textContent = input.value;
  }

  function applySettings(values) {
    for (const input of settingInputs) {
      const value = values[input.dataset.setting];
      if (value === undefined) continue;
      if (input.type === "checkbox") input.checked = value;
      else input.value = value;
      showValue(input);
    }
    $("custom-row").hidden = document.querySelector('[data-setting="palette"]').value !== "custom";
  }

  function readSettings() {
    const settings = {};
    for (const input of settingInputs) {
      settings[input.dataset.setting] = input.type === "checkbox" ? input.checked : input.value;
    }
    return settings;
  }

  settingInputs.forEach((input) => input.addEventListener("input", () => {
    showValue(input);
    if (input.dataset.setting === "quality") applySettings(PRESETS[input.value]);
    if (input.dataset.setting === "palette") $("custom-row").hidden = input.value !== "custom";
  }));

  /* ---------- upload and generate ---------- */
  function useImage(info) {
    imageId = info.id;
    animationId = null;
    controls.clear();
    $("original").src = "/api/image/" + info.id;
    $("original").hidden = false;
    $("drop-hint").hidden = true;
    $("download").textContent = "";
    $("status").textContent = `Photograph loaded (${info.width} × ${info.height}).`;
  }

  async function upload(file) {
    if (!file) return;
    await guarded(async () => {
      const form = new FormData();
      form.append("photo", file);
      useImage(await api("/api/upload", { method: "POST", body: form }));
    });
  }

  $("upload").onclick = () => $("file").click();
  $("file").onchange = (e) => { upload(e.target.files[0]); e.target.value = ""; };
  if ($("sample")) $("sample").onclick = () => guarded(async () => useImage(await post("/api/sample", {})));
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => upload(e.dataTransfer.files[0]));

  const generate = () => guarded(async () => {
    $("empty").hidden = true;
    const result = await waitFor(await post("/api/generate", { image_id: imageId, settings: readSettings() }));
    setBusy(true, "Loading preview…", 0.97);
    const response = await fetch("/api/animation/" + result.animation_id);
    if (!response.ok) throw new Error("Could not load the animation.");
    animationId = result.animation_id;
    await controls.load(await response.arrayBuffer(),
      `${result.characters.toLocaleString()} characters · ${result.cols}×${result.rows} grid`);
    if (result.warnings.length) notice(result.warnings.join(" "));
    controls.player.start();
  });
  $("generate").onclick = generate;

  $("reset").onclick = () => {
    applySettings(DEFAULTS);
    $("speed").value = 1;
    $("speed").dispatchEvent(new Event("input"));
    $("loop").checked = true;
    controls.player.loop = true;
    controls.player.showBlank();
    notice("");
  };

  /* ---------- export ---------- */
  exportButtons.forEach((button) => button.addEventListener("click", () => guarded(async () => {
    const result = await waitFor(await post("/api/export/" + animationId, {
      type: button.dataset.export,
      width: $("export-width").value,
      fps: button.dataset.export === "gif" ? 15 : $("export-fps").value,
      loops: $("export-loops").value,
      include_reveal: $("export-reveal").checked,
    }));
    const link = document.createElement("a");
    link.href = result.url;
    link.download = result.name;
    link.textContent = `${result.name} (${(result.bytes / 1e6).toFixed(1)} MB)`;
    $("download").replaceChildren("Saved: ", link);
    link.click();
  })));

  /* ---------- hair mask editor ---------- */
  const dialog = $("mask-dialog");
  const view = $("mask-canvas");
  const layers = {}; // photo, mask (red tint), grey mask, edits
  let mode = "add";
  let last = null;

  const loadBitmap = async (url) => {
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || "Could not load the mask.");
    return createImageBitmap(await response.blob());
  };

  function blankCanvas(width, height) {
    const c = document.createElement("canvas");
    c.width = width;
    c.height = height;
    return c;
  }

  function redraw() {
    const ctx = view.getContext("2d");
    const show = $("mask-view").value;
    ctx.globalAlpha = 1;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, view.width, view.height);
    if (show === "mask") {
      // white = hair: automatic mask with the edits applied on top
      ctx.drawImage(layers.grey, 0, 0);
      ctx.drawImage(layers.editsAsMask(), 0, 0);
      return;
    }
    ctx.drawImage(layers.photo, 0, 0);
    if (show === "overlay") {
      ctx.globalAlpha = 0.55;
      ctx.drawImage(layers.combined(), 0, 0);
      ctx.globalAlpha = 1;
    }
  }

  async function openEditor() {
    const [photo, mask, edits] = await Promise.all([
      loadBitmap("/api/image/" + imageId),
      loadBitmap(`/api/mask/${imageId}`),
      loadBitmap(`/api/mask/${imageId}/edits`),
    ]);
    const { width, height } = photo;
    view.width = width;
    view.height = height;

    // turn the grey mask into a red layer whose opacity is the mask value
    const tint = blankCanvas(width, height);
    const tctx = tint.getContext("2d", { willReadFrequently: true });
    tctx.drawImage(mask, 0, 0);
    const pixels = tctx.getImageData(0, 0, width, height);
    for (let i = 0; i < pixels.data.length; i += 4) {
      pixels.data[i + 3] = pixels.data[i];
      pixels.data[i] = 255;
      pixels.data[i + 1] = 40;
      pixels.data[i + 2] = 70;
    }
    tctx.putImageData(pixels, 0, 0);

    const editLayer = blankCanvas(width, height);
    editLayer.getContext("2d").drawImage(edits, 0, 0);

    const scratch = blankCanvas(width, height);
    const addedOnly = (color) => {
      // red channel marks additions, green marks removals
      const src = editLayer.getContext("2d").getImageData(0, 0, width, height);
      const out = new ImageData(width, height);
      for (let i = 0; i < src.data.length; i += 4) {
        if (src.data[i + 3] < 128) continue;
        const isAdd = src.data[i] > 127;
        out.data.set(color(isAdd), i);
      }
      const layer = blankCanvas(width, height);
      layer.getContext("2d").putImageData(out, 0, 0);
      return layer;
    };
    let cacheAdd = null, cacheRemove = null, cacheMask = null;
    layers.invalidate = () => { cacheAdd = cacheRemove = cacheMask = null; };
    layers.invalidate();
    layers.photo = photo;
    layers.grey = mask;
    layers.edits = editLayer;
    layers.editsAsMask = () =>
      cacheMask || (cacheMask = addedOnly((add) => (add ? [255, 255, 255, 255] : [0, 0, 0, 255])));
    layers.combined = () => {
      cacheAdd = cacheAdd || addedOnly((add) => (add ? [255, 40, 70, 255] : [0, 0, 0, 0]));
      cacheRemove = cacheRemove || addedOnly((add) => (add ? [0, 0, 0, 0] : [0, 0, 0, 255]));
      const ctx = scratch.getContext("2d");
      ctx.globalCompositeOperation = "source-over";
      ctx.clearRect(0, 0, width, height);
      ctx.drawImage(tint, 0, 0);
      ctx.globalCompositeOperation = "destination-out";
      ctx.drawImage(cacheRemove, 0, 0);
      ctx.globalCompositeOperation = "source-over";
      ctx.drawImage(cacheAdd, 0, 0);
      return scratch;
    };
    dialog.showModal();
    redraw();
  }

  function pointerPosition(event) {
    const box = view.getBoundingClientRect();
    return [(event.clientX - box.left) * view.width / box.width, (event.clientY - box.top) * view.height / box.height];
  }

  function paint(to) {
    const ctx = layers.edits.getContext("2d");
    const box = view.getBoundingClientRect();
    ctx.globalCompositeOperation = mode === "erase" ? "destination-out" : "source-over";
    ctx.strokeStyle = mode === "add" ? "#ff0000" : mode === "remove" ? "#00ff00" : "#000";
    ctx.lineWidth = Number($("brush").value) * view.width / box.width;
    ctx.lineCap = ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(...(last || to));
    ctx.lineTo(to[0], to[1] + 0.01);
    ctx.stroke();
    last = to;
    layers.invalidate();
  }

  let pending = false;
  const scheduleRedraw = () => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; redraw(); });
  };

  view.addEventListener("pointerdown", (e) => {
    view.setPointerCapture(e.pointerId);
    last = null;
    paint(pointerPosition(e));
    scheduleRedraw();
  });
  view.addEventListener("pointermove", (e) => {
    if (!view.hasPointerCapture(e.pointerId)) return;
    paint(pointerPosition(e));
    scheduleRedraw();
  });
  view.addEventListener("pointerup", () => { last = null; });

  document.querySelectorAll("[data-mode]").forEach((button) => button.addEventListener("click", () => {
    mode = button.dataset.mode;
    document.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("active", b === button));
  }));
  $("mask-view").onchange = redraw;

  $("edit-mask").onclick = () => guarded(async () => {
    $("busy-text").textContent = "Detecting hair…";
    await openEditor();
  });
  $("mask-cancel").onclick = () => dialog.close();
  $("mask-reset").onclick = () => {
    dialog.close();
    guarded(async () => {
      await api("/api/mask/" + imageId, { method: "DELETE" });
      notice("Hair mask restored to automatic. Press Generate to apply it.");
    });
  };
  $("mask-save").onclick = () => layers.edits.toBlob((blob) => {
    dialog.close();
    guarded(async () => {
      const form = new FormData();
      form.append("edits", blob, "edits.png");
      await api("/api/mask/" + imageId, { method: "POST", body: form });
      notice("Hair mask saved. Press Generate to apply it.");
    });
  }, "image/png");

  applySettings(DEFAULTS);
  setBusy(false);
  controls.clear();
})();
