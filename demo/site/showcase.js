(() => {
  "use strict";

  const scenes = document.querySelectorAll("#scene-picker button");
  const sheet = document.querySelector(".sheet");
  scenes.forEach((choice, row) => {
    choice.addEventListener("click", () => {
      scenes.forEach((item) => item.setAttribute("aria-pressed", String(item === choice)));
      sheet.setAttribute("aria-label", choice.textContent + "，四种方法与干净参考图");
      sheet.querySelectorAll("svg").forEach((cell) => {
        cell.viewBox.baseVal.y = 240 * row + 28;
      });
    });
  });

  // One decoder drives both views of the same 16 fps, five-column archive.
  // Without a playable MP4 the underlying frame-60 SVGs remain available.
  const film = document.getElementById("task-film");
  const play = document.getElementById("film-play");
  const slider = document.getElementById("film-scrub");
  const counter = document.getElementById("film-frame");
  const cells = [...document.querySelectorAll(".film-cell canvas")];
  const target = document.getElementById("film-target");
  const lastFrame = Number(slider.max);
  const fps = 16;
  let poster = true;
  let unavailable = false;
  let tick;

  function setFrame(frame) {
    slider.value = String(frame);
    counter.value = slider.value + " / " + lastFrame;
  }

  function paint() {
    if (unavailable || film.readyState < 2 || film.seeking || film.error) return;
    cells.forEach((cell, index) => {
      const x = index === 0 ? 0 : Number(target.value) * cell.width;
      cell.getContext("2d").drawImage(film, x, 32, cell.width, cell.height, 0, 0, cell.width, cell.height);
      cell.hidden = false;
    });
    poster = false;
    setFrame(Math.floor(film.currentTime * fps));
  }

  function render() {
    paint();
    if (!film.paused) tick = requestAnimationFrame(render);
  }

  function fallback() {
    unavailable = true;
    film.pause();
    cells.forEach((cell) => { cell.hidden = true; });
    setFrame(60);
    document.querySelector(".film-controls").hidden = true;
    document.querySelector(".film-error").hidden = false;
  }

  target.addEventListener("change", () => {
    cells[1].previousElementSibling.viewBox.baseVal.x = Number(target.value) * cells[1].width;
    if (!poster) paint();
  });
  film.addEventListener("error", fallback);
  film.addEventListener("seeked", paint);
  film.addEventListener("play", () => {
    play.textContent = "暂停";
    render();
  });
  film.addEventListener("pause", () => {
    cancelAnimationFrame(tick);
    paint();
    play.textContent = film.ended ? "重播" : "播放";
  });
  slider.addEventListener("input", () => {
    const frame = Number(slider.value);
    film.pause();
    poster = false;
    film.preload = "auto";
    setFrame(frame);
    // Seek into the requested frame, not onto a timestamp boundary.
    film.currentTime = (frame + 0.1) / fps;
  });
  play.addEventListener("click", () => {
    if (!film.paused) {
      film.pause();
      return;
    }
    if (poster || film.ended) film.currentTime = 0;
    film.play().catch((error) => {
      if (error.name !== "AbortError") fallback();
    });
  });
  if (film.error || !film.canPlayType("video/mp4")) fallback();

  // Only load the optional evidence sheet when the reader asks for it.
  const study = document.getElementById("study");
  const status = document.getElementById("study-status");
  function loadStudy() {
    if (!study.open) return;
    study.removeEventListener("toggle", loadStudy);
    const sheet = new Image();
    sheet.onload = () => {
      if (sheet.naturalWidth !== 1600 || sheet.naturalHeight !== 2020) {
        status.textContent = "对照图尺寸与归档不符，已隐藏局部放大。";
        return;
      }
      study.querySelectorAll("svg image").forEach((image) => image.setAttribute("href", sheet.src));
      document.getElementById("study-source").href = sheet.src;
      document.getElementById("study-pairs").hidden = false;
      status.hidden = true;
    };
    sheet.onerror = () => { status.textContent = "当前归档未能加载局部图。上方的视频仍可独立回放。"; };
    sheet.src = "/archive/paired-comparison.png";
  }
  study.addEventListener("toggle", loadStudy);
  const archive = document.getElementById("archive");
  function openFromHash() {
    const id = location.hash.slice(1);
    if (!["archive", "study", "motion", "recovery", "problem"].includes(id)) return;
    const target = document.getElementById(id);
    if (!target) return;
    if (id !== "problem") archive.open = true;
    if (target.tagName === "DETAILS") target.open = true;
    requestAnimationFrame(() => target.scrollIntoView({ block: "start" }));
  }
  archive.addEventListener("toggle", () => { if (!archive.open) film.pause(); });
  window.addEventListener("hashchange", openFromHash);
  openFromHash();
  loadStudy();
})();
