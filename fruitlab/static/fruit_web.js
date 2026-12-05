"use strict";

const byId = (id) => document.getElementById(id);
const labels = {apple: "Яблоко", banana: "Банан", pear: "Груша", orange: "Апельсин"};
const dateFormat = new Intl.DateTimeFormat("ru", {dateStyle: "medium", timeStyle: "short"});
const percent = new Intl.NumberFormat("ru", {style: "percent", maximumFractionDigits: 1});
const imageInput = byId("image-input");
const dropZone = byId("drop-zone");
const newPhoto = byId("new-photo");
const savePhoto = byId("save-photo");
const overlays = byId("overlays");
let current = null;
let analyzing = false;
let saving = false;

function message(id, text = "", kind = "") {
  const box = byId(id);
  box.hidden = !text;
  box.textContent = text;
  box.dataset.kind = kind;
}

async function api(url, options) {
  const response = await fetch(url, options);
  const isJson = response.headers.get("content-type")?.includes("application/json");
  const data = isJson ? await response.json() : null;
  if (!response.ok || !isJson) {
    throw new Error(data?.error ?? "Приложение не ответило. Проверьте, запущен ли сервер.");
  }
  return data;
}

function swatch(slug) {
  const color = document.createElement("i");
  color.className = "swatch " + slug;
  color.setAttribute("aria-hidden", "true");
  return color;
}

function renderResult(result) {
  current = result;
  dropZone.hidden = true;
  byId("preview").hidden = false;
  byId("object-section").hidden = false;
  byId("no-objects").hidden = result.total > 0;
  newPhoto.hidden = false;
  savePhoto.hidden = false;
  savePhoto.disabled = Boolean(result.saved_at);
  savePhoto.textContent = result.saved_at ? "Сохранено" : "Сохранить";

  byId("photo-name").textContent = result.file_name;
  byId("photo").src = result.image_url;
  byId("image-frame").style.width = `min(100%, ${565 * result.width / result.height}px)`;
  byId("image-frame").style.aspectRatio = `${result.width} / ${result.height}`;
  byId("total-count").textContent = result.total;
  for (const slug of Object.keys(labels)) {
    byId("count-" + slug).textContent = result.counts[slug];
  }

  overlays.replaceChildren();
  const objects = byId("objects");
  objects.replaceChildren();
  for (const item of result.detections) {
    const score = percent.format(item.confidence);
    const [x1, y1, x2, y2] = item.xyxy;
    const box = document.createElement("div");
    box.className = "overlay-box " + item.class;
    box.style.left = `${100 * x1 / result.width}%`;
    box.style.top = `${100 * y1 / result.height}%`;
    box.style.width = `${100 * (x2 - x1) / result.width}%`;
    box.style.height = `${100 * (y2 - y1) / result.height}%`;
    const tag = document.createElement("span");
    tag.className = "overlay-label" + (x1 > result.width * 0.65 ? " from-right" : "");
    tag.textContent = labels[item.class] + " " + score;
    box.append(tag);
    overlays.append(box);

    const row = document.createElement("li");
    const name = document.createElement("span");
    const confidence = document.createElement("span");
    name.append(swatch(item.class), labels[item.class]);
    confidence.textContent = score;
    row.append(name, confidence);
    objects.append(row);
  }
  overlays.hidden = !byId("show-boxes").checked;
}

async function analyze(file) {
  if (!file || analyzing || saving) return;
  if (file.size > 25 * 1024 * 1024) {
    message("photo-message", "Фото превышает 25 МБ.", "error");
    return;
  }

  analyzing = true;
  imageInput.disabled = true;
  newPhoto.disabled = true;
  savePhoto.disabled = true;
  message("photo-message", "Анализируем фото. Первый запуск модели может занять несколько секунд.");
  const data = new FormData();
  data.append("image", file);
  try {
    const result = await api("/api/analyses", {method: "POST", body: data});
    renderResult(result);
    message("photo-message");
  } catch (error) {
    message("photo-message", error.message, "error");
  } finally {
    analyzing = false;
    imageInput.disabled = false;
    newPhoto.disabled = false;
    savePhoto.disabled = Boolean(current?.saved_at);
    imageInput.value = "";
  }
}

async function save() {
  if (!current || current.saved_at || analyzing || saving) return;
  saving = true;
  savePhoto.disabled = true;
  newPhoto.disabled = true;
  try {
    renderResult(await api(`/api/analyses/${current.id}/save`, {method: "POST"}));
    message("photo-message", "Результат сохранён в истории.");
    if (location.hash === "#history") await showHistory();
  } catch (error) {
    message("photo-message", error.message, "error");
  } finally {
    saving = false;
    newPhoto.disabled = false;
    savePhoto.disabled = Boolean(current?.saved_at);
  }
}

async function showHistory() {
  const grid = byId("history-grid");
  const empty = byId("history-empty");
  const exports = byId("export-history");
  grid.replaceChildren();
  empty.hidden = true;
  exports.hidden = true;
  message("history-message", "Загружаем историю.");
  try {
    const items = await api("/api/history");
    empty.hidden = items.length > 0;
    exports.hidden = items.length === 0;
    for (const item of items) {
      const card = byId("history-card").content.cloneNode(true);
      const open = card.querySelector("button");
      open.querySelector("img").src = item.image_url;
      open.querySelector("strong").textContent = item.file_name;
      const date = open.querySelector("time");
      date.dateTime = item.saved_at;
      date.textContent = dateFormat.format(new Date(item.saved_at));
      card.querySelector(".history-footer > span").textContent = "Всего фруктов: " + item.total;
      for (const link of card.querySelectorAll("a")) {
        link.href = `/api/export/${link.dataset.format}/${item.id}`;
        link.setAttribute("aria-label", `Скачать ${link.dataset.format.toUpperCase()} для ${item.file_name}`);
      }
      open.addEventListener("click", async () => {
        if (analyzing || saving) {
          message("history-message", "Дождитесь окончания обработки текущего фото.");
          return;
        }
        try {
          const saved = await api(`/api/history/${item.id}`);
          if (analyzing || saving) return;
          renderResult(saved);
          message("photo-message");
          location.hash = "#analysis";
        } catch (error) {
          message("history-message", error.message, "error");
        }
      });
      grid.append(card);
    }
    message("history-message");
  } catch (error) {
    message("history-message", error.message, "error");
  }
}

function navigate() {
  const history = location.hash === "#history";
  byId("analysis-view").hidden = history;
  byId("history-view").hidden = !history;
  byId(history ? "nav-analysis" : "nav-history").removeAttribute("aria-current");
  byId(history ? "nav-history" : "nav-analysis").setAttribute("aria-current", "page");
  if (history) showHistory();
}

imageInput.addEventListener("change", () => analyze(imageInput.files[0]));
newPhoto.addEventListener("click", () => imageInput.click());
savePhoto.addEventListener("click", save);
byId("show-boxes").addEventListener("change", (event) => {
  overlays.hidden = !event.currentTarget.checked;
});
dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("dragging");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragging"));
dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
  analyze(event.dataTransfer.files[0]);
});
window.addEventListener("hashchange", navigate);
navigate();
