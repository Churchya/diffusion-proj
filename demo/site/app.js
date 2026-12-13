(() => {
  "use strict";

  /* Reveal on scroll */
  const reveals = [...document.querySelectorAll(".reveal")];
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("in");
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12 });
    reveals.forEach((element) => observer.observe(element));
  } else {
    reveals.forEach((element) => element.classList.add("in"));
  }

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

  /* Demo */
  const image = document.getElementById("editor-image");
  const display = document.getElementById("mask-display");
  const shell = document.getElementById("canvas-shell");
  const brush = document.getElementById("brush");
  const brushValue = document.getElementById("brush-value");
  const clearButton = document.getElementById("clear-mask");
  const uploadInput = document.getElementById("upload");
  const samples = document.getElementById("samples");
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
    method: "compare",
    busy: false,
    drawing: false,
    last: null,
    ready: { osor: false, sdxl: false },
  };

  const setStatus = (text, tone = "") => {
    statusElement.textContent = text;
    statusElement.dataset.tone = tone;
  };

  const setBusy = (busy) => {
    state.busy = busy;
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
    runButton.disabled = state.busy || !ready;
    runButton.textContent = state.method === "compare"
      ? "运行对比"
      : `运行 ${state.method.toUpperCase()}`;
  };

  async function loadBlob(blob, name) {
    const url = URL.createObjectURL(blob);
    await new Promise((resolve, reject) => {
      image.onload = () => resolve();
      image.onerror = () => reject(new Error("图片读取失败"));
      image.src = url;
    });
    const oldUrl = image.dataset.url;
    if (oldUrl) URL.revokeObjectURL(oldUrl);
    image.dataset.url = url;
    display.width = image.naturalWidth;
    display.height = image.naturalHeight;
    dataCanvas.width = image.naturalWidth;
    dataCanvas.height = image.naturalHeight;
    clearMask();
    state.blob = blob;
    state.name = name || "image.png";
    imageLabel.textContent = name || "uploaded image";
  }

  async function loadSample(sample) {
    try {
      setStatus(`加载 CORNE-Val ${sample}…`);
      const shotResponse = await fetch(`/samples/${sample}/shot`, { cache: "no-store" });
      if (!shotResponse.ok) throw new Error("shot not found");
      await loadBlob(await shotResponse.blob(), `CORNE ${sample}`);
      const maskResponse = await fetch(`/samples/${sample}/mask`, { cache: "no-store" });
      if (maskResponse.ok) {
        const bitmap = await createImageBitmap(await maskResponse.blob());
        dataContext.clearRect(0, 0, dataCanvas.width, dataCanvas.height);
        dataContext.drawImage(bitmap, 0, 0, dataCanvas.width, dataCanvas.height);
        paintMaskOverlay();
      }
      resetResults();
      setStatus("示例已加载。红色区域是输入 mask；可以直接运行，也可以重新画。");
    } catch (error) {
      setStatus(`示例加载失败：${error.message}`, "error");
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
    if (state.busy) return;
    if (!state.blob) {
      setStatus("请先选择示例或上传一张图片。", "error");
      return;
    }
    if (!hasMask()) {
      setStatus("请先用画笔圈出要擦除的物体。", "error");
      return;
    }

    setBusy(true);
    resetResults();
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
      state.ready = { osor: Boolean(status.osor), sdxl: Boolean(status.sdxl) };
      const readyCount = Number(state.ready.osor) + Number(state.ready.sdxl);
      liveBadge.textContent = status.preview ? "Preview" : readyCount === 2 ? "Ready" : status.loading.length ? `Loading ${readyCount}/2` : "Not ready";
      liveBadge.classList.toggle("ready", readyCount === 2);
      if (!state.busy) {
        if (status.preview) setStatus("当前为离线预览；结果图来自预先生成的示例。");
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
    setTimeout(pollStatus, 3000);
  }

  /* Build sample thumbnails */
  function buildSamples(ids) {
    ids.forEach((sample, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = `sample${index === 0 ? " active" : ""}`;
      button.innerHTML = `<img src="/samples/${sample}/shot" alt="CORNE ${sample}"><span>${sample}</span>`;
      button.addEventListener("click", () => {
        document.querySelectorAll(".sample").forEach((item) => item.classList.remove("active"));
        button.classList.add("active");
        loadSample(sample);
      });
      samples.append(button);
    });
  }

  /* Canvas interaction */
  display.addEventListener("pointerdown", (event) => {
    if (state.busy) return;
    state.drawing = true;
    display.setPointerCapture(event.pointerId);
    const p = point(event);
    drawDot(p);
    state.last = p;
  });
  display.addEventListener("pointermove", (event) => {
    if (!state.drawing) return;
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
    clearMask();
    setStatus("mask 已清除。");
  });
  uploadInput.addEventListener("change", async () => {
    const file = uploadInput.files && uploadInput.files[0];
    uploadInput.value = "";
    if (!file) return;
    try {
      await loadBlob(file, file.name);
      resetResults();
      setStatus("图片已加载。画好 mask 后运行。");
    } catch (error) {
      setStatus(`图片加载失败：${error.message}`, "error");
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

  async function showExampleResults() {
    try {
      const [osorBlob, sdxlBlob] = await Promise.all([
        fetch("/static/img/hero-osor.jpg").then((response) => response.blob()),
        fetch("/static/img/hero-sdxl.jpg").then((response) => response.blob()),
      ]);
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
    let ids = [];
    try {
      const response = await fetch("/api/samples", { cache: "no-store" });
      if (response.ok) ids = await response.json();
    } catch {
      /* Allow the bundled results preview without local CORNE-Val assets. */
    }
    buildSamples(ids);
    if (ids.length) {
      await loadSample(ids[0]);
      if (ids[0] === "000078") await showExampleResults();
    } else {
      image.src = "/static/img/hero-before.jpg";
      image.alt = "预计算示例输入，上传图片后可以编辑蒙版";
      imageLabel.textContent = "预计算示例";
      await showExampleResults();
    }
  }
  initializeSamples();
  pollStatus();
})();
