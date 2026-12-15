/* A live job always sends a source/mask pair. No pre-rendered output is used. */
(() => {
  "use strict";
  const root = document.getElementById("live-video");
  if (!root) return;
  const link = document.getElementById("live-video-link");
  const panel = document.getElementById("video");

  async function connect() {
    try {
      const res = await fetch("/api/status", { cache: "no-store" });
      if (!res.ok) throw new Error();
      const state = await res.json();
      if (state.preview || !("video" in state)) return;
      if (!state.video) {
        root.textContent = state.loading.length
          ? "视频模型加载中，仍可观看上方对照。"
          : "视频模型未就绪，请检查服务端的模型和视频依赖。";
        if (state.loading.length) setTimeout(connect, 4000);
        return;
      }
    } catch {
      root.textContent = "暂时无法连接视频处理服务，正在重试。";
      setTimeout(connect, 6000);
      return;
    }
    setup();
  }

  function setup() {
    root.innerHTML = `
      <div class="video-action">
        <h3>视频擦除</h3>
        <button id="video-sample" type="button">使用示例</button>
      </div>
      <p id="video-help">选择原片和对应的黑白掩码，白色标出待擦除物体。两个 MP4 的尺寸、帧率和帧数需一致，最多 81 帧，每个不超过 16 MB。</p>
      <form id="video-form">
        <label class="video-file">
          <input id="video-upload" type="file" accept=".mp4,video/mp4" aria-label="上传原视频" aria-describedby="video-help">
          <span>上传原片</span><small></small>
        </label>
        <label class="video-file">
          <input id="video-mask" type="file" accept=".mp4,video/mp4" aria-label="上传掩码视频" aria-describedby="video-help">
          <span>上传掩码</span><small></small>
        </label>
        <button id="video-run" type="submit" disabled>开始擦除</button>
      </form>
      <div class="video-action">
        <p id="video-status" role="status"></p>
        <a id="video-download" hidden download="coherent.mp4">下载结果</a>
      </div>
      <div class="video-pair" hidden>
        <figure><video id="video-original" controls muted playsinline></video><figcaption>原片</figcaption></figure>
        <figure><video id="video-output" controls muted playsinline></video><figcaption>Coherent Video-OSOR</figcaption></figure>
      </div>`;
    if (link) link.hidden = false;
    if (location.hash === "#live-video") root.scrollIntoView({ block: "start" });
    const q = name => root.querySelector("#video-" + name);
    const fields = [q("upload"), q("mask")];
    const sample = q("sample"), run = q("run"), status = q("status"), download = q("download");
    const pair = root.querySelector(".video-pair");
    const original = q("original"), output = q("output");
    let files = [null, null], preset = false, busy = false;

    function refresh() {
      fields.forEach((field, i) => {
        field.disabled = busy;
        const label = field.parentElement.querySelector("small");
        label.textContent = files[i]?.name || "";
        label.title = label.textContent;
      });
      sample.disabled = busy;
      run.disabled = busy || !files.every(Boolean);
      run.textContent = busy ? "处理中…" : "开始擦除";
    }
    function message(text, error = false) {
      status.textContent = text;
      status.classList.toggle("error", error);
    }
    function reset() {
      pair.hidden = download.hidden = true;
      download.removeAttribute("href");
      for (const video of [original, output]) {
        video.pause();
        if (!video.hasAttribute("src")) continue;
        URL.revokeObjectURL(video.src);
        video.removeAttribute("src");
        video.load();
      }
      original.parentElement.hidden = false;
      message("");
    }

    fields.forEach((input, i) => input.addEventListener("change", () => {
      const file = input.files[0];
      if (!file || busy) return;
      input.value = "";
      reset();
      if (preset) files = [null, null];
      preset = false;
      const valid = file.size > 0 && file.size <= 16 * 1024 * 1024 && /\.mp4$/i.test(file.name);
      files[i] = valid ? file : null;
      if (!valid) message("请选择不超过 16 MB 的 MP4 文件。", true);
      refresh();
    }));

    sample.addEventListener("click", async () => {
      if (busy) return;
      reset();
      busy = true;
      files = [null, null];
      refresh();
      message("正在读取示例原片和掩码…");
      try {
        files = await Promise.all(["videos", "masks"].map(async (kind, i) => {
          const res = await fetch("/static/plates/M_0043-" + kind + ".mp4");
          if (!res.ok) throw new Error();
          return new File([await res.blob()], i ? "帆船摆件-掩码.mp4" : "帆船摆件.mp4", { type: "video/mp4" });
        }));
        preset = true;
        message("已选帆船摆件片段，共 41 帧。点击“开始擦除”运行模型。");
      } catch {
        message("示例未加载，请重试或上传两个视频。", true);
      } finally {
        busy = false;
        refresh();
      }
    });

    q("form").addEventListener("submit", async event => {
      event.preventDefault();
      if (busy || !files.every(Boolean)) return;
      reset();
      busy = true;
      refresh();
      const data = new FormData();
      data.append("video", files[0]);
      data.append("mask", files[1]);
      message("正在处理视频，请保留本页。");
      try {
        const response = await fetch("/api/remove-video", {
          method: "POST", body: data, headers: { "X-Video-OSOR": "1" },
        });
        if (!response.ok) {
          const body = await response.json().catch(() => ({}));
          message(typeof body.detail === "string" ? body.detail : "视频处理失败，请检查输入后重试。", true);
          return;
        }
        const blob = await response.blob();
        if (blob.type !== "video/mp4" || !blob.size) throw new Error();
        original.src = URL.createObjectURL(files[0]);
        output.src = download.href = URL.createObjectURL(blob);
        pair.hidden = download.hidden = false;
        message("已完成 " + response.headers.get("X-Frames") + " 帧，耗时 " + response.headers.get("X-Seconds") + " 秒。");
        if (!panel.hidden) output.scrollIntoView({ block: "nearest" });
      } catch {
        message("没有收到结果视频，请确认连接后重试。", true);
      } finally {
        busy = false;
        refresh();
      }
    });
    original.addEventListener("error", () => { if (original.hasAttribute("src")) original.parentElement.hidden = true; });
    output.addEventListener("error", () => {
      if (output.hasAttribute("src")) message("浏览器无法播放，请下载结果查看。", true);
    });
    panel.addEventListener("demo:hide", () => { original.pause(); output.pause(); });
  }
  connect();
})();
