(() => {
  "use strict";

  /* Active nav link */
  const navLinks = [...document.querySelectorAll(".nav a")];
  const sections = navLinks
    .map((link) => document.querySelector(link.getAttribute("href")))
    .filter(Boolean);
  if ("IntersectionObserver" in window && sections.length) {
    const navObserver = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        navLinks.forEach((link) => {
          link.classList.toggle("active", link.getAttribute("href") === `#${entry.target.id}`);
        });
      });
    }, { rootMargin: "-28% 0px -62% 0px" });
    sections.forEach((section) => navObserver.observe(section));
  }

  /* Native anchors remain usable when scripts are disabled. */
  const tabBar = document.querySelector(".try-tabs");
  const tryTabs = [...tabBar.querySelectorAll("a[href^='#']")];
  const tryPanels = tryTabs.map((link) => document.querySelector(link.hash));
  let activeTab = -1;
  function activateTab(index) {
    if (index === activeTab) return;
    activeTab = index;
    tryTabs.forEach((link, i) => {
      const active = i === index;
      link.setAttribute("aria-selected", String(active));
      link.tabIndex = active ? 0 : -1;
      tryPanels[i].hidden = !active;
      if (!active) tryPanels[i].dispatchEvent(new Event("demo:hide"));
    });
  }
  const tabIndexForHash = () => {
    const hash = location.hash === "#live-video" ? "#video" : location.hash;
    return tryTabs.findIndex((link) => link.hash === hash);
  };
  function activateFromLocation(scroll) {
    const index = tabIndexForHash();
    if (index < 0 && !["", "#demo"].includes(location.hash)) return;
    const changed = activeTab !== Math.max(index, 0);
    activateTab(Math.max(index, 0));
    if (scroll && changed && index >= 0) {
      const target = document.getElementById(location.hash.slice(1)) || tryPanels[index];
      target.scrollIntoView({ block: "start" });
    }
  }
  tabBar.setAttribute("role", "tablist");
  tryTabs.forEach((link, i) => {
    link.setAttribute("role", "tab");
    tryPanels[i].setAttribute("role", "tabpanel");
    tryPanels[i].setAttribute("aria-labelledby", link.id);
    function choose(index) {
      activateTab(index);
      const hash = tryTabs[index].hash;
      if (location.hash !== hash) history.pushState(null, "", hash);
    }
    link.addEventListener("click", (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      choose(i);
    });
    link.addEventListener("keydown", (event) => {
      if (event.key === " ") {
        event.preventDefault();
        choose(i);
        return;
      }
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      const index = event.key === "Home" ? 0 : event.key === "End" ? tryTabs.length - 1
        : (i + (event.key === "ArrowLeft" ? -1 : 1) + tryTabs.length) % tryTabs.length;
      choose(index);
      tryTabs[index].focus();
    });
  });
  activateTab(Math.max(tabIndexForHash(), 0));
  window.addEventListener("hashchange", () => activateFromLocation(true));

  /* Image editor */
  const image = document.getElementById("editor-image");
  const stage = document.getElementById("canvas-stage");
  image.addEventListener("load", () => { delete stage.dataset.image; });
  image.addEventListener("error", () => { stage.dataset.image = "error"; });
  const display = document.getElementById("mask-display");
  const shell = document.getElementById("canvas-shell");
  const brush = document.getElementById("brush");
  const brushValue = document.getElementById("brush-value");
  const clearButton = document.getElementById("clear-mask");
  const uploadInput = document.getElementById("upload");
  const samples = document.getElementById("samples");
  const samplePicker = document.getElementById("sample-picker");
  const imageLabel = document.getElementById("image-label");
  const runButton = document.getElementById("run");
  const statusElement = document.getElementById("demo-status");
  const liveBadge = document.getElementById("live-badge");
  const methodButtons = [...document.querySelectorAll("[data-method]")];
  const resultFigures = {
    osor: document.getElementById("result-osor"),
    sdxl: document.getElementById("result-sdxl"),
  };
  const timeElements = {
    osor: document.getElementById("time-osor"),
    sdxl: document.getElementById("time-sdxl"),
  };

  const dataCanvas = document.createElement("canvas");
  const dataContext = dataCanvas.getContext("2d");
  const displayContext = display.getContext("2d");

  const state = {
    blob: null,
    name: "sample.png",
    preset: false,
    revision: 0,
    loading: false,
    method: "compare",
    busy: false,
    drawing: false,
    last: null,
    ready: { osor: false, sdxl: false },
    preview: false,
  };

  const setStatus = (text, tone = "") => {
    statusElement.textContent = text;
    statusElement.dataset.tone = tone;
  };

  const setBusy = (busy) => {
    state.busy = busy;
    clearButton.disabled = uploadInput.disabled = busy;
    samples.querySelectorAll("button").forEach((button) => { button.disabled = busy; });
    updateRun();
  };

  const brushRadius = () => {
    const rect = display.getBoundingClientRect();
    const scale = rect.width ? display.width / rect.width : 1;
    return Math.max(1, (Number(brush.value) * scale) / 2);
  };

  const point = (event) => {
    const rect = display.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) * display.width) / rect.width,
      y: ((event.clientY - rect.top) * display.height) / rect.height,
    };
  };

  const drawDot = (p) => {
    const radius = brushRadius();
    displayContext.save();
    displayContext.fillStyle = "rgba(243, 239, 229, .9)";
    displayContext.beginPath();
    displayContext.arc(p.x, p.y, radius + 2, 0, Math.PI * 2);
    displayContext.fill();
    displayContext.fillStyle = "rgba(195, 59, 43, .68)";
    displayContext.beginPath();
    displayContext.arc(p.x, p.y, radius, 0, Math.PI * 2);
    displayContext.fill();
    displayContext.restore();
    dataContext.save();
    dataContext.fillStyle = "#ffffff";
    dataContext.beginPath();
    dataContext.arc(p.x, p.y, radius, 0, Math.PI * 2);
    dataContext.fill();
    dataContext.restore();
  };

  const drawLine = (a, b) => {
    const width = brushRadius() * 2;
    displayContext.save();
    displayContext.strokeStyle = "rgba(243, 239, 229, .9)";
    displayContext.lineWidth = width + 4;
    displayContext.lineCap = "round";
    displayContext.lineJoin = "round";
    displayContext.beginPath();
    displayContext.moveTo(a.x, a.y);
    displayContext.lineTo(b.x, b.y);
    displayContext.stroke();
    displayContext.strokeStyle = "rgba(195, 59, 43, .68)";
    displayContext.lineWidth = width;
    displayContext.beginPath();
    displayContext.moveTo(a.x, a.y);
    displayContext.lineTo(b.x, b.y);
    displayContext.stroke();
    displayContext.restore();
    dataContext.save();
    dataContext.strokeStyle = "#ffffff";
    dataContext.lineWidth = width;
    dataContext.lineCap = "round";
    dataContext.lineJoin = "round";
    dataContext.beginPath();
    dataContext.moveTo(a.x, a.y);
    dataContext.lineTo(b.x, b.y);
    dataContext.stroke();
    dataContext.restore();
  };

  const paintMaskOverlay = () => {
    const width = dataCanvas.width;
    const height = dataCanvas.height;
    if (!width || !height) return;
    const source = dataContext.getImageData(0, 0, width, height);
    const output = displayContext.createImageData(width, height);
    const inside = (x, y) => x >= 0 && y >= 0 && x < width && y < height && source.data[(y * width + x) * 4] > 8;
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const index = (y * width + x) * 4;
        const value = source.data[index];
        if (value <= 8) continue;
        const edge = !inside(x - 2, y) || !inside(x + 2, y) || !inside(x, y - 2) || !inside(x, y + 2);
        if (edge) {
          output.data[index] = 243;
          output.data[index + 1] = 239;
          output.data[index + 2] = 229;
          output.data[index + 3] = 235;
        } else {
          output.data[index] = 195;
          output.data[index + 1] = 59;
          output.data[index + 2] = 43;
          output.data[index + 3] = Math.round(value * 0.55);
        }
      }
    }
    displayContext.putImageData(output, 0, 0);
  };

  const clearMask = () => {
    dataContext.fillStyle = "#000000";
    dataContext.fillRect(0, 0, dataCanvas.width, dataCanvas.height);
    displayContext.clearRect(0, 0, display.width, display.height);
  };

  const hasMask = () => {
    if (!dataCanvas.width || !dataCanvas.height) return false;
    const pixels = dataContext.getImageData(0, 0, dataCanvas.width, dataCanvas.height).data;
    for (let index = 0; index < pixels.length; index += 4) {
      if (pixels[index] > 8) return true;
    }
    return false;
  };

  const resetResults = () => {
    for (const key of ["osor", "sdxl"]) {
      const figure = resultFigures[key];
      const resultImage = figure.querySelector("img");
      const oldUrl = resultImage.dataset.url;
      if (oldUrl) URL.revokeObjectURL(oldUrl);
      resultImage.removeAttribute("src");
      resultImage.removeAttribute("data-url");
      figure.classList.remove("has-image", "running");
      timeElements[key].textContent = "—";
    }
  };

  const setResult = (method, blob, seconds) => {
    const figure = resultFigures[method];
    const resultImage = figure.querySelector("img");
    const oldUrl = resultImage.dataset.url;
    if (oldUrl) URL.revokeObjectURL(oldUrl);
    const url = URL.createObjectURL(blob);
    resultImage.dataset.url = url;
    resultImage.src = url;
    figure.classList.add("has-image");
    figure.classList.remove("running");
    timeElements[method].textContent = `${seconds} s`;
  };

  const updateRun = () => {
    const required = state.method === "compare" ? ["osor", "sdxl"] : [state.method];
    const ready = required.every((key) => state.ready[key]);
    runButton.disabled = state.preview || state.busy || state.loading || !ready;
    runButton.textContent = state.method === "compare"
      ? "运行对比"
      : `运行 ${state.method.toUpperCase()}`;
  };

  function invalidateResults() {
    state.revision += 1;
    resetResults();
    return state.revision;
  }

  function beginLoad() {
    state.drawing = false;
    state.last = null;
    state.loading = true;
    const revision = invalidateResults();
    updateRun();
    return revision;
  }

  function finishLoad(revision) {
    if (revision !== state.revision) return;
    state.loading = false;
    updateRun();
  }

  function setActiveSample(sample) {
    samples.querySelectorAll("button").forEach((button) => {
      button.classList.toggle("active", button.dataset.sample === sample);
    });
  }

  async function loadBlob(blob, name, revision) {
    const candidate = new Image();
    const url = URL.createObjectURL(blob);
    try {
      candidate.src = url;
      await candidate.decode();
    } catch {
      URL.revokeObjectURL(url);
      throw new Error("图片读取失败");
    }
    if (revision !== state.revision) {
      URL.revokeObjectURL(url);
      return false;
    }
    const oldUrl = image.dataset.url;
    image.src = url;
    image.alt = name || "待编辑图片";
    image.dataset.url = url;
    if (oldUrl) URL.revokeObjectURL(oldUrl);
    display.width = dataCanvas.width = candidate.naturalWidth;
    display.height = dataCanvas.height = candidate.naturalHeight;
    clearMask();
    display.style.pointerEvents = "";
    state.blob = blob;
    state.name = name || "image.png";
    state.preset = false;
    imageLabel.textContent = name || "已上传图片";
    return true;
  }

  async function loadSample(sample) {
    if (state.busy) return;
    const revision = beginLoad();
    let bitmap;
    try {
      setStatus("加载 CORNE-Val " + sample + "…");
      const [shot, mask] = await Promise.all([
        fetch("/samples/" + sample + "/shot", { cache: "no-store" }),
        fetch("/samples/" + sample + "/mask", { cache: "no-store" }),
      ]);
      if (revision !== state.revision) return;
      if (!shot.ok) throw new Error("示例图片不存在");
      if (mask.ok) bitmap = await createImageBitmap(await mask.blob());
      if (!await loadBlob(await shot.blob(), "CORNE " + sample, revision)) return;
      if (bitmap) {
        dataContext.drawImage(bitmap, 0, 0, dataCanvas.width, dataCanvas.height);
        state.preset = true;
        paintMaskOverlay();
      }
      setActiveSample(sample);
      setStatus(state.preview ? "离线预览：可试画掩码，不运行模型。" : "示例已加载。可直接运行，也可重新涂画。");
      if (sample === "000078" && state.preset) showExampleResults(revision);
    } catch (error) {
      if (revision === state.revision) {
        if (!image.naturalWidth) stage.dataset.image = "error";
        setStatus("示例加载失败：" + error.message, "error");
      }
    } finally {
      if (bitmap) bitmap.close();
      finishLoad(revision);
    }
  }

  async function callRemove(method, maskBlob) {
    const form = new FormData();
    form.append("image", state.blob, state.name || "image.png");
    form.append("mask", maskBlob, "mask.png");
    form.append("method", method);
    form.append("seed", "42");
    const response = await fetch("/api/remove", { method: "POST", body: form });
    if (!response.ok) {
      const text = await response.text();
      throw new Error(text.slice(0, 160) || response.statusText);
    }
    return {
      blob: await response.blob(),
      seconds: response.headers.get("X-Seconds") || "—",
    };
  }

  async function run() {
    if (state.busy || state.loading || state.drawing) return;
    if (!state.blob) {
      setStatus("请先选择示例或上传一张图片。", "error");
      return;
    }
    if (!hasMask()) {
      setStatus("请先用画笔圈出要擦除的物体。", "error");
      return;
    }

    setBusy(true);
    invalidateResults();
    const methods = state.method === "compare" ? ["osor", "sdxl"] : [state.method];
    const maskBlob = await new Promise((resolve) => dataCanvas.toBlob(resolve, "image/png"));
    let failures = 0;

    for (const method of methods) {
      const label = method.toUpperCase();
      resultFigures[method].classList.add("running");
      setStatus(`${label} 运行中…`);
      try {
        const { blob, seconds } = await callRemove(method, maskBlob);
        setResult(method, blob, seconds);
      } catch (error) {
        failures += 1;
        resultFigures[method].classList.remove("running");
        setStatus(`${label} 失败：${error.message}`, "error");
      }
    }

    setBusy(false);
    if (failures === 0) {
      setStatus(
        methods.length === 2
          ? "完成。比较 OSOR 擦掉的圈外内容，以及 SDXL 留下的残留。"
          : `${methods[0].toUpperCase()} 完成。`,
        "ok",
      );
    }
  }

  async function pollStatus() {
    try {
      const response = await fetch("/api/status", { cache: "no-store" });
      if (!response.ok) throw new Error("status");
      const status = await response.json();
      state.preview = Boolean(status.preview);
      state.ready = { osor: Boolean(status.osor), sdxl: Boolean(status.sdxl) };
      const readyCount = Number(state.ready.osor) + Number(state.ready.sdxl);
      liveBadge.textContent = status.preview ? "Preview" : readyCount === 2 ? "Ready" : status.loading.length ? `Loading ${readyCount}/2` : "Not ready";
      liveBadge.classList.toggle("ready", readyCount === 2);
      if (!state.busy && !state.loading) {
        if (status.preview) setStatus("离线预览：上传照片可试画掩码，不运行模型。");
        else if (readyCount === 2) setStatus("模型就绪。画好 mask 后运行。");
        else if (status.loading.length) setStatus("正在后台加载模型，首次约 2–3 分钟…");
        else setStatus("模型未就绪。请检查启动日志。");
      }
    } catch {
      liveBadge.textContent = "Offline";
      liveBadge.classList.remove("ready");
      if (!state.busy) setStatus("Demo 后端未连接。", "error");
    }
    updateRun();
    if (!state.preview) setTimeout(pollStatus, 3000);
  }

  /* Build sample thumbnails */
  function buildSamples(ids) {
    samplePicker.hidden = ids.length === 0;
    ids.forEach((sample) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "sample";
      button.dataset.sample = sample;
      button.innerHTML = `<img src="/samples/${sample}/shot" alt="CORNE ${sample}"><span>${sample}</span>`;
      button.addEventListener("click", () => {
        if (state.busy) return;
        samplePicker.open = false;
        loadSample(sample);
      });
      samples.append(button);
    });
  }

  /* Canvas interaction */
  display.addEventListener("pointerdown", (event) => {
    if (state.busy || !state.blob || !event.isPrimary || event.button !== 0) return;
    invalidateResults();
    state.loading = false;
    if (state.preset) {
      clearMask();
      state.preset = false;
    }
    updateRun();
    setStatus("已更新掩码。");
    state.drawing = true;
    display.setPointerCapture(event.pointerId);
    const p = point(event);
    drawDot(p);
    state.last = p;
  });
  display.addEventListener("pointermove", (event) => {
    if (!state.drawing || !event.isPrimary) return;
    const p = point(event);
    if (state.last) drawLine(state.last, p);
    state.last = p;
  });
  const endStroke = () => {
    state.drawing = false;
    state.last = null;
  };
  display.addEventListener("pointerup", endStroke);
  display.addEventListener("pointercancel", endStroke);
  display.addEventListener("pointerleave", (event) => {
    if (state.drawing) endStroke();
  });

  /* Controls */
  brush.addEventListener("input", () => {
    brushValue.textContent = brush.value;
  });
  clearButton.addEventListener("click", () => {
    if (state.busy || !state.blob) return;
    invalidateResults();
    state.loading = state.preset = state.drawing = false;
    state.last = null;
    clearMask();
    updateRun();
    setStatus("掩码已清除。");
  });
  uploadInput.addEventListener("change", async () => {
    const file = uploadInput.files && uploadInput.files[0];
    uploadInput.value = "";
    if (!file || state.busy) return;
    const revision = beginLoad();
    try {
      if (!await loadBlob(file, file.name, revision)) return;
      setActiveSample(null);
      setStatus(state.preview ? "可试画掩码，当前为离线预览。" : "图片已加载。画好掩码后运行。");
    } catch (error) {
      if (revision === state.revision) setStatus("图片加载失败：" + error.message, "error");
    } finally {
      finishLoad(revision);
    }
  });
  methodButtons.forEach((button) => {
    button.addEventListener("click", () => {
      state.method = button.dataset.method;
      methodButtons.forEach((item) => item.classList.toggle("active", item === button));
      updateRun();
    });
  });
  runButton.addEventListener("click", run);

  async function showExampleResults(revision) {
    try {
      const fetchImage = async (url) => {
        const response = await fetch(url);
        if (!response.ok) throw new Error("预览不可用");
        return response.blob();
      };
      const [osorBlob, sdxlBlob] = await Promise.all([
        fetchImage("/static/img/hero-osor.jpg"),
        fetchImage("/static/img/hero-sdxl.jpg"),
      ]);
      if (revision !== state.revision) return;
      setResult("osor", osorBlob, "示例");
      setResult("sdxl", sdxlBlob, "示例");
      timeElements.osor.textContent = "示例结果";
      timeElements.sdxl.textContent = "示例结果";
    } catch {
      /* the live run still works without the example preview */
    }
  }

  /* Initial state */
  updateRun();
  async function initializeSamples() {
    const revision = state.revision;
    let ids = [];
    try {
      const response = await fetch("/api/samples", { cache: "no-store" });
      if (response.ok) ids = await response.json();
    } catch {
      /* Allow the bundled results preview without local CORNE-Val assets. */
    }
    buildSamples(ids);
    if (revision !== state.revision) return;
    if (ids.length) {
      await loadSample(ids[0]);
    } else {
      image.src = "/static/img/hero-before.jpg";
      display.style.pointerEvents = "none";
      image.alt = "预计算示例输入，上传图片后可以编辑掩码";
      imageLabel.textContent = "预计算示例";
      await showExampleResults(revision);
    }
  }
  initializeSamples();
  pollStatus();
})();
