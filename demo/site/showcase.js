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
})();
