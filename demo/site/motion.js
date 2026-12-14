// Same pixels, frame and scale in all four panels. These are local crops of
// archived comparisons; see demo/build_replay.py for the extraction protocol.
(() => {
  "use strict";
  const root = document.getElementById("motion");
  const base = new URL("img/", document.currentScript.src);
  const tabs = [...root.querySelectorAll("[data-region]")];
  const grid = root.querySelector(".motion-grid");
  const cells = [...grid.querySelectorAll("canvas")];
  const target = document.getElementById("motion-method");
  const controls = root.querySelector(".motion-controls");
  const play = document.getElementById("motion-play");
  const scrub = document.getElementById("motion-scrub");
  const count = document.getElementById("motion-frame");
  const status = document.getElementById("motion-status");
  const range = document.getElementById("motion-range");
  const note = document.getElementById("motion-note");
  const caption = document.getElementById("motion-caption");
  const regions = {
    seat: { w: 128, h: 128, start: 61, n: 16,
      note: "看两把椅子之间。人消失了，参考帧里的弧形扶手也没能保住。对照 76 帧，扶手附近方框的遮挡比例中位数约为 79%。" },
    sign: { w: 128, h: 128, start: 64, n: 16,
      note: "告示牌被人挡住了。擦除后，牌面看似连贯，但对照同一帧，字行仍然模糊、有缺失。" },
    wall: { w: 80, h: 80, start: 61, n: 16,
      note: "这一角始终露在外面。观察文字的细线和行距：这里考查的是保住已有的笔画，而不是补回被挡住的字。" },
    scene: { w: 456, h: 223, start: 60, n: 1,
      note: "对照右下方的座椅和上方的告示牌。人已经被移除，但遮挡过的细节并没有全部回来。" }
  };
  let active;
  let sheet;
  let timer;
  let request = 0;

  function stop() {
    clearInterval(timer);
    timer = undefined;
    play.textContent = "播放";
  }

  function paint() {
    if (!sheet) return;
    const { w, h, start } = active;
    const frame = Number(scrub.value);
    const columns = [0, Number(target.value), 3, 4];
    cells.forEach((cell, i) => {
      cell.getContext("2d").drawImage(sheet, columns[i] * w, (frame - start) * h, w, h, 0, 0, w, h);
    });
    count.value = "帧 " + frame;
    scrub.setAttribute("aria-valuetext", count.value);
  }

  function select(button) {
    stop();
    const serial = ++request;
    const name = button.dataset.region;
    active = regions[name];
    const { w, h, start, n } = active;
    const still = n === 1;
    sheet = undefined;
    tabs.forEach(item => item.setAttribute("aria-pressed", String(item === button)));
    grid.hidden = controls.hidden = true;
    status.hidden = false;
    status.textContent = "正在读取同帧对照图…";
    range.textContent = still ? "帧 60 · 原始样图" : "帧 " + start + "–" + (start + n - 1) + " · 半速循环";
    note.textContent = caption.textContent = "";
    const next = new Image();
    next.onerror = () => {
      if (serial !== request) return;
      status.textContent = "局部对照图无法读取，请重选该位置或切换到其他视图。";
    };
    next.onload = () => {
      if (serial !== request) return;
      if (next.naturalWidth !== 5 * w || next.naturalHeight !== n * h) {
        status.textContent = "对照图尺寸与存档不符，已停止播放。";
        return;
      }
      sheet = next;
      cells.forEach(cell => {
        cell.width = w;
        cell.height = h;
      });
      scrub.min = String(start);
      scrub.max = String(start + n - 1);
      scrub.value = String(start);
      paint();
      grid.classList.toggle("motion-still", still);
      status.hidden = true;
      grid.hidden = false;
      controls.hidden = still;
      note.textContent = active.note;
      caption.textContent = still
        ? "第 60 帧取自原始拼图，仅用于说明场景，不参与下方回填实验的推理和计分。"
        : name === "seat"
        ? "拖动或用左右键逐帧查看。遮挡比例来自事后核对：用参考帧跟踪 26 × 26 像素方框，按红色掩码估算，不用于推理。"
        : "每格同步显示同一位置的 " + w + " × " + h + " 像素。拖动时间轴，或用左右键逐帧查看。";
    };
    next.src = new URL("m6-" + name + ".png", base).href;
  }
  tabs.forEach(button => button.addEventListener("click", () => select(button)));
  target.addEventListener("change", paint);
  scrub.addEventListener("input", () => { stop(); paint(); });
  scrub.addEventListener("pointerdown", stop);
  scrub.addEventListener("keydown", stop);
  play.addEventListener("click", () => {
    if (!sheet || active.n === 1) return;
    if (timer !== undefined) { stop(); return; }
    play.textContent = "暂停";
    timer = setInterval(() => {
      scrub.value = String(+scrub.value >= +scrub.max ? +scrub.min : +scrub.value + 1);
      paint();
    }, 125); // Original playback 16 fps, review at 8 fps. No interpolated frames.
  });
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
  window.addEventListener("pagehide", stop);
  select(tabs[0]);
})();
