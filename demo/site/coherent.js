// Four views from one frame. The lossless proof is available without a video codec.
(() => {
  "use strict";
  const q = id => document.getElementById("proof-" + id);
  const root = document.getElementById("video");
  const tabs = [...root.querySelectorAll("[data-clip]")];
  const grid = root.querySelector(".proof-grid");
  const views = [...grid.querySelectorAll("canvas")];
  const play = q("play"), rail = q("scrub"), key = q("key");
  const source = q("source"), method = q("method"), zoom = q("zoom");
  const status = q("status");
  const base = new URL("plates/", document.currentScript.src);
  // Identical fixed crop, in original pixels. Switching to full frame never changes time.
  const scenes = {
    M_0043: { xy: [190, 0], question: "擦掉行人，帆船还在吗？",
      note: "第 60 帧，原版把帆船和底座一起擦掉了。终版找回了船身和底座，但右侧的帆仍有缺口。" },
    M_0053: { xy: [390, 0], question: "三轮车擦掉后，柜门的接缝还在吗？",
      note: "第 60 帧：对准三轮车经过的位置。终版把被挡住的柜门接缝和部分地面纹理补回了画面。" },
    M_0017: { xy: [0, 0], question: "行人擦掉后，门框和地线还连得上吗？",
      note: "第 75 帧：看左侧门框下端和黄色地胶线。终版补回了被行人挡住的部分，仍有局部误差。" },
    M_0058: { xy: [0, 356], question: "为什么地砖上还留着一道白影？",
      note: "第 40 帧，地砖上还看得见一条浅色残影。这段没有足够的背景证据，终版保留了时序版的全部 81 帧。" }
  };
  let catalog, active, poster, movie, generation = 0, animation = 0;
  let focused = true, proof = true, origin = true;
  const frameText = f => {
    rail.value = f;
    rail.setAttribute("aria-valuetext", "帧 " + f);
    q("frame").value = f + " / 80";
  };
  function notice(message) {
    status.hidden = !message;
    status.textContent = message || "";
  }
  function describe() {
    const ref = method.value === "1" ? "upstream" : "internal";
    const mae = active.masked_mae;
    q("metric").textContent = "整段擦除区 MAE ↓　" +
      (ref === "upstream" ? "原版" : "时序版") + " " + mae[ref].toFixed(2) +
      " → 终版 " + mae.coherent.toFixed(2);
    views[0].setAttribute("aria-label", source.selectedOptions[0].textContent);
    views[1].setAttribute("aria-label", method.selectedOptions[0].textContent);
    views.slice(0, 2).forEach(c =>
      c.parentElement.setAttribute("aria-label", "放大：" + c.getAttribute("aria-label")));
  }
  function draw() {
    if (!poster || (!proof && (!movie || movie.readyState < 2 || movie.seeking))) return;
    const [w, h] = active.tile;
    const [tw, th] = proof ? active.tile : active.video_tile;
    const [x, y] = focused ? active.xy : [0, 0];
    const dw = focused ? 512 : w, dh = focused ? 512 : h;
    const cells = [+source.value, +method.value, 2, 5];
    views.forEach((canvas, i) => {
      if (canvas.width !== dw || canvas.height !== dh) {
        canvas.width = dw;
        canvas.height = dh;
      }
      const col = cells[i] % 3, row = Math.floor(cells[i] / 3);
      canvas.getContext("2d").drawImage(proof ? poster : movie,
        col * tw + x * tw / w, row * th + y * th / h, dw * tw / w, dh * th / h,
        0, 0, dw, dh);
    });
    const frame = proof ? active.keyframe : Math.min(80, Math.floor(movie.currentTime * 16));
    frameText(frame);
    const legend = (focused ? "同位置局部" : "完整画面") +
      (proof ? " · 点按放大" : " · 16 fps · 压缩回放");
    if (q("info").textContent !== legend) q("info").textContent = legend;
  }
  function tick() {
    draw();
    if (movie && !movie.paused) animation = requestAnimationFrame(tick);
  }
  function pause() {
    cancelAnimationFrame(animation);
    if (movie) movie.pause();
    play.textContent = "播放";
  }
  function showKey() {
    pause();
    proof = true;
    origin = true;
    draw();
  }
  function unavailable() {
    showKey();
    play.disabled = rail.disabled = true;
    notice("当前浏览器无法播放此视频，仍可切换原色关键帧的各路画面。");
  }
  function attachVideo(id, version) {
    movie = document.createElement("video");
    if (!movie.canPlayType('video/webm; codecs="vp9"')) return unavailable();
    movie.muted = movie.playsInline = true;
    movie.preload = "none";
    const on = (name, fn) => movie.addEventListener(name, () => {
      if (version === generation) fn();
    });
    on("loadedmetadata", () => {
      const [tw, th] = active.video_tile;
      if (movie.videoWidth !== 3 * tw || movie.videoHeight !== 2 * th ||
          Math.abs(movie.duration - 81 / 16) > 0.05) unavailable();
    });
    on("error", unavailable);
    on("playing", () => {
      cancelAnimationFrame(animation);
      play.textContent = "暂停";
      tick();
    });
    on("pause", () => { cancelAnimationFrame(animation); draw(); });
    on("ended", () => { play.textContent = "重播"; });
    on("seeked", draw);
    movie.src = new URL(id + ".webm", base).href;
    play.disabled = rail.disabled = false;
  }
  async function select(tab) {
    const id = tab.dataset.clip, scene = scenes[id];
    const version = ++generation;
    pause();
    if (movie) {
      movie.removeAttribute("src");
      movie.load();
    }
    poster = movie = null;
    proof = origin = true;
    tabs.forEach(el => el.setAttribute("aria-pressed", String(el === tab)));
    q("id").textContent = id;
    q("title").textContent = scene.question;
    q("note").textContent = q("metric").textContent = q("info").textContent = "";
    q("poster").href = new URL(id + ".webp", base).href;
    q("poster").textContent = "无损原图 ↗";
    q("film").href = new URL(id + ".webm", base).href;
    key.disabled = rail.disabled = play.disabled = source.disabled = method.disabled = zoom.disabled = true;
    key.textContent = "关键帧";
    q("frame").value = "…";
    grid.setAttribute("aria-busy", "true");
    notice("正在读取同帧对照…");
    try {
      if (!catalog) {
        const res = await fetch(new URL("catalog.json", base));
        if (!res.ok) throw new Error("catalog");
        catalog = await res.json();
        if (catalog.order?.join() !== "input,upstream,coherent,mask,internal,gt" ||
            catalog.fps !== 16 || catalog.frames !== 81 || catalog.grid?.join() !== "3,2") {
          catalog = null;
          throw new Error("order");
        }
      }
      if (version !== generation) return;
      const data = catalog.clips[id];
      const next = new Image();
      next.src = q("poster").href;
      await next.decode();
      if (version !== generation) return;
      if (next.naturalWidth !== 3 * data.tile[0] || next.naturalHeight !== 2 * data.tile[1]) {
        throw new Error("shape");
      }
      active = { ...scene, ...data };
      poster = next;
      q("note").textContent = scene.note;
      key.textContent = "回到帧 " + data.keyframe;
      q("poster").textContent = "无损帧 " + data.keyframe + " ↗";
      describe();
      draw();
      notice("");
      grid.setAttribute("aria-busy", "false");
      key.disabled = source.disabled = method.disabled = zoom.disabled = false;
      attachVideo(id, version);
    } catch {
      if (version !== generation) return;
      poster = null;
      grid.setAttribute("aria-busy", "true");
      notice("未能读取配套的原图或清单，请重新选择片段。");
    }
  }
  play.addEventListener("click", () => {
    if (!movie.paused) return pause();
    if (origin || movie.ended) movie.currentTime = 0;
    proof = origin = false;
    play.textContent = "暂停";
    const version = generation;
    movie.play().catch(err => {
      if (version === generation && err.name !== "AbortError") unavailable();
    });
  });
  rail.addEventListener("input", () => {
    const target = Number(rail.value);
    pause();
    proof = origin = false;
    movie.preload = "auto";
    movie.currentTime = (target + 0.25) / 16;
  });
  key.addEventListener("click", showKey);
  zoom.addEventListener("click", () => {
    focused = !focused;
    zoom.setAttribute("aria-pressed", String(focused));
    zoom.textContent = focused ? "查看全景" : "局部放大";
    draw();
  });
  method.addEventListener("change", () => { describe(); draw(); });
  source.addEventListener("change", () => { describe(); draw(); });
  tabs.forEach(tab => tab.addEventListener("click", () => select(tab)));
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  window.addEventListener("pagehide", pause);
  if ("IntersectionObserver" in window) {
    new IntersectionObserver(entries => {
      if (!entries[0].isIntersecting) pause();
    }).observe(root);
  }
  // Copy the decoded frame before opening. It stays frozen while the reader
  // switches methods, including on browsers that evict a paused video frame.
  const light = q("lightbox");
  const lightCanvas = light.querySelector("canvas");
  const lightMethods = [...light.querySelectorAll(".light-methods button")];
  const frozen = document.createElement("canvas");
  function inspect(cell) {
    const w = frozen.width / 3, h = frozen.height / 2;
    lightCanvas.width = w;
    lightCanvas.height = h;
    lightCanvas.getContext("2d").drawImage(frozen, (cell % 3) * w, Math.floor(cell / 3) * h, w, h, 0, 0, w, h);
    lightMethods.forEach(button => button.setAttribute("aria-pressed", String(+button.value === cell)));
    q("light-title").textContent = q("id").textContent + " · 帧 " + rail.value + (proof ? " · 无损" : " · 回放");
  }
  views.forEach((view, i) => {
    view.parentElement.addEventListener("click", () => {
      if (!poster || (!proof && (movie.seeking || movie.readyState < 2))) return;
      pause();
      const [w, h] = proof ? active.tile : active.video_tile;
      frozen.width = w * 3;
      frozen.height = h * 2;
      frozen.getContext("2d").drawImage(proof ? poster : movie, 0, 0);
      inspect([+source.value, +method.value, 2, 5][i]);
      light.showModal();
    });
  });
  lightMethods.forEach(button => button.addEventListener("click", () => inspect(+button.value)));
  q("close").addEventListener("click", () => light.close());
  light.addEventListener("click", event => { if (event.target === light) light.close(); });
  light.addEventListener("close", () => { frozen.width = frozen.height = 0; });

  root.addEventListener("demo:hide", pause);
  select(tabs[0]);
})();
