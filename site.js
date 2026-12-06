"use strict";

const { benchmark, replays } = window.cleanRoomData;
const metricSelect = document.querySelector("#metric");
const sizeSelect = document.querySelector("#size");
const chart = document.querySelector("#chart");
const metrics = {
  completion: "Share of rooms fully completed. Whiskers show 95% Wilson confidence intervals across test scenes.",
  stored: "Share of all garments correctly stored at the end of the episode.",
  rejected: "Share of attempted actions rejected by the simulator. Lower is better."
};
const percent = (rate) => `${(100 * rate).toFixed(1)}%`;

function renderChart() {
  const metric = metricSelect.value;
  const size = sizeSelect.value;
  const rows = benchmark.map(({ name, style, groups }) => {
    const result = groups[size];
    const value = percent(result[metric]);
    const interval = metric === "completion" ? result.interval : null;
    const range = interval ? `, 95% interval ${percent(interval[0])} to ${percent(interval[1])}` : "";
    const whisker = interval
      ? `<span class="ci" style="--left:${interval[0] * 100}%;--interval:${(interval[1] - interval[0]) * 100}%"></span>`
      : "";
    return `<div class="chart-row" role="listitem" aria-label="${name}, ${value}${range}" title="${name}: ${value}${range}">
      <span class="chart-name" aria-hidden="true">${name}</span>
      <span class="chart-track" aria-hidden="true"><span class="chart-bar ${style}" style="--width:${value}"></span>${whisker}</span>
      <span class="chart-value" aria-hidden="true">${value}</span>
    </div>`;
  });
  document.querySelector("#sample").textContent = size === "all"
    ? "200 shared test rooms · 600 garments"
    : `40 shared test rooms · ${40 * Number(size)} garments`;
  chart.innerHTML = `<div role="list" aria-label="${metricSelect.selectedOptions[0].textContent}, ${sizeSelect.selectedOptions[0].textContent}">${rows.join("")}</div>
    <div class="axis" aria-hidden="true"><span></span><div class="ticks"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div></div>`;
  document.querySelector("#chart-note").textContent = metrics[metric];
}

metricSelect.addEventListener("change", renderChart);
sizeSelect.addEventListener("change", renderChart);
renderChart();

const runSelect = document.querySelector("#run");
const video = document.querySelector("#video");
const step = document.querySelector("#step");
const previous = document.querySelector("#prev");
const next = document.querySelector("#next");
const last = document.querySelector("#last");
const progress = document.querySelector("#progress-strip");
const stored = document.querySelector("#stored");
const stepCount = document.querySelector("#step-count");
const description = document.querySelector("#action-description");

function renderStep() {
  const run = replays[runSelect.value];
  const count = Number(step.value);
  const action = run.actions[count - 1];
  const correct = action?.correct ?? 0;
  stored.textContent = `${correct}/${run.total}`;
  stepCount.textContent = `${count}/${run.actions.length}`;
  step.setAttribute("aria-valuetext", `Action ${count} of ${run.actions.length}, ${correct} of ${run.total} garments stored`);
  previous.disabled = count === 0;
  next.disabled = last.disabled = count === run.actions.length;

  const segments = Array.from({ length: run.total }, (_, index) => {
    const segment = document.createElement("span");
    segment.classList.toggle("filled", index < correct);
    return segment;
  });
  progress.replaceChildren(...segments);

  if (!action) {
    description.textContent = "Starting state · No action taken";
    return;
  }
  const outcome = action.complete ? "Room complete" : action.status;
  const final = count === run.actions.length && !action.complete ? " · Action limit reached" : "";
  description.textContent = `${action.label} · ${outcome}${final}`;
}

runSelect.addEventListener("change", () => {
  const seed = runSelect.value;
  video.pause();
  video.poster = `assets/seed-${seed}.webp`;
  video.src = `assets/seed-${seed}.mp4`;
  step.max = replays[seed].actions.length;
  step.value = 0;
  renderStep();
});
step.addEventListener("input", renderStep);
previous.addEventListener("click", () => { step.stepDown(); renderStep(); });
next.addEventListener("click", () => { step.stepUp(); renderStep(); });
last.addEventListener("click", () => { step.value = step.max; renderStep(); });
renderStep();
