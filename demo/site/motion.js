// A single transport per comparison. Every cell is copied from an unaltered
// 5-column PNG; the method selector changes only which prior column is shown.
(() => {
  "use strict";
  const base = new URL("img/", document.currentScript.src);
  let pauseOther = () => {};

  function mount(id, dataKey, resolveRegion) {
    const root = document.getElementById(id);
    const byId = key => document.getElementById(id + "-" + key);
    const tabs = [...root.querySelectorAll("[data-" + dataKey + "]")];
    const grid = root.querySelector("." + id + "-grid");
    const cells = [...grid.querySelectorAll("canvas")];
    const controls = root.querySelector("." + id + "-controls");
    const method = byId("method");
    const play = byId("play");
    const scrub = byId("scrub");
    const count = byId("frame");
    const status = byId("status");
    const range = byId("range");
    const note = byId("note");
    const caption = byId("caption");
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
      const { w, h, start, metrics } = active;
      const frame = Number(scrub.value);
      const columns = [0, Number(method.value), 3, 4];
      cells.forEach((cell, i) => {
        cell.getContext("2d").drawImage(sheet, columns[i] * w, (frame - start) * h, w, h, 0, 0, w, h);
      });
      if (metrics) {
        const prior = method.value === "1" ? metrics.B : metrics.prior;
        byId("prior").textContent = prior.whole_crop_mae.toFixed(2);
        byId("result").textContent = metrics.candidate.whole_crop_mae.toFixed(2);
      }
      count.value = "帧 " + frame;
      scrub.setAttribute("aria-valuetext", count.value);
    }

    async function select(button) {
      stop();
      const serial = ++request;
      const name = button.dataset[dataKey];
      sheet = undefined;
      tabs.forEach(item => item.setAttribute("aria-pressed", String(item === button)));
      grid.hidden = controls.hidden = true;
      status.hidden = false;
      status.textContent = "正在读取同帧对照图…";
      range.textContent = note.textContent = caption.textContent = "";
      try {
        const region = await resolveRegion(name);
        if (serial !== request) return;
        const { w, h, start, n, shown, label, file } = region;
        const next = new Image();
        next.src = new URL(file, base).href;
        await next.decode();
        if (serial !== request) return;
        if (next.naturalWidth !== 5 * w || next.naturalHeight !== n * h) {
          status.textContent = "对照图尺寸与存档不符，已停止播放。";
          return;
        }
        active = region;
        sheet = next;
        cells.forEach(cell => {
          cell.width = w;
          cell.height = h;
        });
        scrub.min = String(start);
        scrub.max = String(start + n - 1);
        scrub.value = String(shown ?? start);
        paint();
        grid.classList.toggle("motion-still", n === 1);
        range.textContent = n === 1 ? "帧 60 · 原始样图"
          : (label || "") + "帧 " + start + "–" + (start + n - 1) + " · 半速循环";
        status.hidden = true;
        grid.hidden = false;
        controls.hidden = n === 1;
        note.textContent = active.note;
        caption.textContent = active.caption;
      } catch {
        if (serial !== request) return;
        sheet = undefined;
        status.textContent = "局部对照图无法读取，请重选该位置或切换到其他视图。";
      }
    }

    tabs.forEach(button => button.addEventListener("click", () => select(button)));
    method.addEventListener("change", paint);
    scrub.addEventListener("input", () => { stop(); paint(); });
    scrub.addEventListener("pointerdown", stop);
    scrub.addEventListener("keydown", stop);
    play.addEventListener("click", () => {
      if (!sheet || active.n === 1) return;
      if (timer !== undefined) { stop(); return; }
      pauseOther();
      pauseOther = stop;
      play.textContent = "暂停";
      timer = setInterval(() => {
        scrub.value = String(+scrub.value >= +scrub.max ? +scrub.min : +scrub.value + 1);
        paint();
      }, 125); // Original playback 16 fps; review at 8 fps. No interpolation.
    });
    document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
    window.addEventListener("pagehide", stop);
    select(tabs[0]);
  }

  const details = {
    seat: { w: 128, h: 128, start: 61, n: 16,
      note: "看两把椅子之间。人消失了，参考帧里的弧形扶手也没能保住。对照 76 帧，扶手附近方框的遮挡比例中位数约为 79%。",
      caption: "拖动或用左右键逐帧查看。遮挡比例来自事后核对：用参考帧跟踪 26 × 26 像素方框，按红色掩码估算，不用于推理。" },
    sign: { w: 128, h: 128, start: 64, n: 16,
      note: "告示牌被人挡住了。擦除后，牌面看似连贯，但对照同一帧，字行仍然模糊、有缺失。" },
    wall: { w: 80, h: 80, start: 61, n: 16,
      note: "这一角始终露在外面。观察文字的细线和行距：这里考查的是保住已有的笔画，而不是补回被挡住的字。" },
    scene: { w: 456, h: 223, start: 60, n: 1,
      note: "对照右下方的座椅和上方的告示牌。人已经被移除，但遮挡过的细节并没有全部回来。",
      caption: "第 60 帧取自原始拼图，仅用于说明场景，不参与下方九段对照实验的推理和计分。" }
  };
  mount("motion", "region", name => ({
    file: "m6-" + name + ".png",
    caption: "每格同步显示同一位置的 " + details[name].w + " × " + details[name].h + " 像素。拖动时间轴，或用左右键逐帧查看。",
    ...details[name]
  }));

  // A checkout with only the historical player does not request a gallery.
  const recovery = document.getElementById("recovery");
  if (!recovery) return;
  const samples = new Map([...recovery.querySelectorAll("[data-sample]")]
    .map(button => [button.dataset.sample, button.dataset.note]));
  let manifest;
  mount("recovery", "sample", async name => {
    if (!manifest) {
      const res = await fetch(new URL("recovery.json", base));
      if (!res.ok) throw new Error("Missing gallery");
      const data = await res.json();
      if (data.columns.join() !== "input,B,prior,candidate,reference"
          || data.code_sha256.candidate !== recovery.dataset.version) throw new Error("Different method");
      manifest = data.gallery;
    }
    const row = manifest[name];
    const { first, last, shown, methods } = row;
    if (row.xywh.slice(2).join() !== "128,128" || last - first !== 15 || shown !== first + 7)
      throw new Error("Unexpected crop");
    const caption = name === "lamp"
      ? "开发样例，不计入九段对照实验。切换对照方法或拖动时间轴，核对同一位置。"
      : name === "seat"
      ? "局限示例。选窗只看输入掩码，未按照误差挑帧。"
      : "事后对照：九段视频各按输入掩码确定两个窗口，展示这 18 个窗口中相对 Video-OSOR 误差下降和上升最多的两处。";
    return {
      file: "recovery-" + name + ".png", label: row.clip + " · ",
      w: 128, h: 128, start: first, n: 16, shown, metrics: methods,
      note: samples.get(name), caption
    };
  });
})();
