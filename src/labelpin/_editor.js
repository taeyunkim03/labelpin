// Front end of the labelpin drag editor.
//
// Coordinates are figure pixels with y pointing down. The SVG viewBox uses the
// same units, so the editor can be shown at any size.

const NS = "http://www.w3.org/2000/svg";

const CSS = `
.labelpin-editor { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; font-size: 13px; color: #222; }
.labelpin-bar { display: flex; align-items: center; gap: 6px; padding: 4px 0 6px 0; flex-wrap: wrap; }
.labelpin-bar button { font: inherit; padding: 3px 10px; border: 1px solid #bbb; border-radius: 4px; background: #f6f6f6; color: #222; cursor: pointer; }
.labelpin-bar button:hover:not(:disabled) { background: #e9e9e9; }
.labelpin-bar button:disabled { opacity: 0.45; cursor: default; }
.labelpin-status { margin-left: 6px; color: #666; }
.labelpin-status.labelpin-error { color: #b00020; }
.labelpin-stage { background: #fff; border: 1px solid #ddd; line-height: 0; }
.labelpin-stage svg { display: block; width: 100%; height: auto; touch-action: none; user-select: none; -webkit-user-select: none; }
.labelpin-sprite { cursor: grab; }
.labelpin-handle { cursor: grab; fill: transparent; }
.labelpin-handle:hover { fill: rgba(30, 120, 255, 0.25); }
.labelpin-dragging .labelpin-sprite, .labelpin-dragging .labelpin-handle { cursor: grabbing; }
.labelpin-outline { fill: none; stroke: #1e78ff; stroke-width: 1; stroke-dasharray: 3 2; pointer-events: none; vector-effect: non-scaling-stroke; }
`;

function svgEl(name, attrs, parent) {
  const node = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
  if (parent) parent.appendChild(node);
  return node;
}

// True when a leader line should be drawn for this label.
function leaderVisible(item) {
  if (item.leader === false) return false;
  if (item.leader === "auto") {
    const inside =
      Math.abs(item.ax - item.x) <= item.w / 2 + item.pad &&
      Math.abs(item.ay - item.y) <= item.h / 2 + item.pad;
    return !inside;
  }
  return true;
}

// Where the line from the label center toward the anchor leaves the label.
// Returns null when the anchor lies inside the label.
function lineStart(item) {
  const dx = item.ax - item.x;
  const dy = item.ay - item.y;
  const length = Math.hypot(dx, dy);
  if (length < 1e-6) return null;
  let t;
  if (item.shape === "circle") {
    t = item.w / 2 / length;
  } else {
    const hw = item.w / 2 + item.clip;
    const hh = item.h / 2 + item.clip;
    const tx = Math.abs(dx) > 1e-9 ? hw / Math.abs(dx) : Infinity;
    const ty = Math.abs(dy) > 1e-9 ? hh / Math.abs(dy) : Infinity;
    t = Math.min(tx, ty);
  }
  if (t >= 1) return null;
  return [item.x + dx * t, item.y + dy * t];
}

function render({ model, el }) {
  const root = document.createElement("div");
  root.className = "labelpin-editor";
  const style = document.createElement("style");
  style.textContent = CSS;
  root.appendChild(style);

  const bar = document.createElement("div");
  bar.className = "labelpin-bar";
  const button = (text, title) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = text;
    b.title = title;
    bar.appendChild(b);
    return b;
  };
  const undoButton = button("Undo", "Take back the last change");
  const resetButton = button("Reset label", "Place the selected label automatically again");
  const resetAllButton = button("Reset all", "Place every label automatically again");
  const fitButton = button("Fit view", "Remove spare room around the labels");
  const status = document.createElement("span");
  status.className = "labelpin-status";
  bar.appendChild(status);
  root.appendChild(bar);

  const stage = document.createElement("div");
  stage.className = "labelpin-stage";
  root.appendChild(stage);
  const svg = svgEl("svg", { xmlns: NS }, null);
  stage.appendChild(svg);
  const backdrop = svgEl("image", { x: 0, y: 0, preserveAspectRatio: "none" }, svg);
  const layers = {
    lines: svgEl("g", { class: "labelpin-lines" }, svg),
    dots: svgEl("g", { class: "labelpin-dots" }, svg),
    sprites: svgEl("g", { class: "labelpin-sprites" }, svg),
    handles: svgEl("g", { class: "labelpin-handles" }, svg),
  };
  el.appendChild(root);

  let nodes = new Map();
  let selected = null;
  let backdropUrl = null;
  let busy = false;

  function toView(event) {
    const point = svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    return point.matrixTransform(svg.getScreenCTM().inverse());
  }

  function setStatus(text, isError) {
    status.textContent = text;
    status.classList.toggle("labelpin-error", Boolean(isError));
  }

  function updateButtons() {
    undoButton.disabled = busy || !model.get("can_undo");
    resetButton.disabled = busy || selected === null || !nodes.has(selected);
    resetAllButton.disabled = busy;
    fitButton.disabled = busy;
  }

  function send(message) {
    busy = true;
    setStatus("Saving...");
    updateButtons();
    model.send(message);
  }

  function place(node) {
    const item = node.item;
    const look = model.get("look");
    node.sprite.setAttribute("x", item.x - item.sw / 2);
    node.sprite.setAttribute("y", item.y - item.sh / 2);
    if (item.shape === "circle") {
      node.outline.setAttribute("cx", item.x);
      node.outline.setAttribute("cy", item.y);
      node.outline.setAttribute("r", item.w / 2 + 3);
    } else {
      node.outline.setAttribute("x", item.x - item.w / 2 - 3);
      node.outline.setAttribute("y", item.y - item.h / 2 - 3);
      node.outline.setAttribute("width", item.w + 6);
      node.outline.setAttribute("height", item.h + 6);
    }
    node.outline.style.display = item.name === selected ? "" : "none";
    const start = leaderVisible(item) ? lineStart(item) : null;
    if (start) {
      node.line.setAttribute("x1", start[0]);
      node.line.setAttribute("y1", start[1]);
      node.line.setAttribute("x2", item.ax);
      node.line.setAttribute("y2", item.ay);
      node.line.setAttribute("stroke", item.line_color);
      node.line.setAttribute("stroke-width", look.line_width);
    }
    node.line.style.display = start ? "" : "none";
    node.dot.setAttribute("cx", item.ax);
    node.dot.setAttribute("cy", item.ay);
    node.dot.style.display = start && item.dot ? "" : "none";
    node.handle.setAttribute("cx", item.ax);
    node.handle.setAttribute("cy", item.ay);
    node.handle.style.display = start ? "" : "none";
  }

  function select(name) {
    selected = name;
    for (const node of nodes.values()) {
      node.outline.style.display = node.item.name === selected ? "" : "none";
    }
    updateButtons();
  }

  function makeDraggable(target, node, kind) {
    target.addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || busy) return;
      event.preventDefault();
      event.stopPropagation();
      const item = node.item;
      select(item.name);
      const canvas = model.get("canvas");
      const from = toView(event);
      const origin = kind === "label" ? [item.x, item.y] : [item.ax, item.ay];
      let moved = false;
      target.setPointerCapture(event.pointerId);
      root.classList.add("labelpin-dragging");

      const onMove = (ev) => {
        const now = toView(ev);
        const x = Math.min(Math.max(origin[0] + now.x - from.x, 0), canvas.width);
        const y = Math.min(Math.max(origin[1] + now.y - from.y, 0), canvas.height);
        if (Math.hypot(x - origin[0], y - origin[1]) > 0.5) moved = true;
        if (kind === "label") {
          item.x = x;
          item.y = y;
        } else {
          item.ax = x;
          item.ay = y;
        }
        place(node);
      };
      const onUp = (ev) => {
        target.removeEventListener("pointermove", onMove);
        target.removeEventListener("pointerup", onUp);
        target.removeEventListener("pointercancel", onUp);
        if (target.hasPointerCapture(ev.pointerId)) target.releasePointerCapture(ev.pointerId);
        root.classList.remove("labelpin-dragging");
        if (!moved) return;
        const x = kind === "label" ? item.x : item.ax;
        const y = kind === "label" ? item.y : item.ay;
        send({ type: "move", name: item.name, kind, x, y });
      };
      target.addEventListener("pointermove", onMove);
      target.addEventListener("pointerup", onUp);
      target.addEventListener("pointercancel", onUp);
    });
  }

  function drawItems() {
    const look = model.get("look");
    for (const layer of Object.values(layers)) layer.replaceChildren();
    nodes = new Map();
    for (const raw of model.get("items")) {
      const item = { ...raw };
      const line = svgEl("line", { class: "labelpin-leader", "stroke-linecap": "butt" }, layers.lines);
      line.dataset.name = item.name;
      const dot = svgEl(
        "circle",
        {
          class: "labelpin-dot",
          r: look.dot_radius,
          fill: item.line_color,
          stroke: item.halo,
          "stroke-width": look.dot_edge,
        },
        layers.dots,
      );
      const sprite = svgEl(
        "image",
        { class: "labelpin-sprite", width: item.sw, height: item.sh },
        layers.sprites,
      );
      sprite.setAttribute("href", item.sprite);
      sprite.dataset.name = item.name;
      svgEl("title", {}, sprite).textContent = item.title;
      const outline =
        item.shape === "circle"
          ? svgEl("circle", { class: "labelpin-outline" }, layers.sprites)
          : svgEl("rect", { class: "labelpin-outline", rx: 2 }, layers.sprites);
      const handle = svgEl("circle", { class: "labelpin-handle", r: 7 }, layers.handles);
      handle.dataset.name = item.name;
      svgEl("title", {}, handle).textContent = "Drag to move where the line points";
      const node = { item, line, dot, sprite, outline, handle };
      nodes.set(item.name, node);
      place(node);
      makeDraggable(sprite, node, "label");
      makeDraggable(handle, node, "anchor");
    }
    if (selected !== null && !nodes.has(selected)) selected = null;
    updateButtons();
  }

  function drawCanvas() {
    const canvas = model.get("canvas");
    svg.setAttribute("viewBox", `0 0 ${canvas.width} ${canvas.height}`);
    backdrop.setAttribute("width", canvas.width);
    backdrop.setAttribute("height", canvas.height);
    stage.style.maxWidth = `${canvas.display_width}px`;
  }

  function drawBackground() {
    const bytes = model.get("background");
    if (backdropUrl) URL.revokeObjectURL(backdropUrl);
    backdropUrl = URL.createObjectURL(new Blob([bytes], { type: "image/png" }));
    backdrop.setAttribute("href", backdropUrl);
  }

  const showStatus = () => {
    const text = model.get("status");
    setStatus(text, text.startsWith("Error"));
  };
  const onItems = () => drawItems();
  const onStatus = () => {
    if (!busy) showStatus();
  };
  // Python sends "done" after it has handled a request and updated the state.
  const onMessage = (message) => {
    if (!message || message.type !== "done") return;
    busy = false;
    drawItems();
    showStatus();
  };
  const onUndo = () => updateButtons();
  const onCanvas = () => drawCanvas();
  const onBackground = () => drawBackground();

  undoButton.addEventListener("click", () => send({ type: "undo" }));
  resetButton.addEventListener("click", () => {
    if (selected !== null) send({ type: "reset", names: [selected] });
  });
  resetAllButton.addEventListener("click", () => send({ type: "reset" }));
  fitButton.addEventListener("click", () => send({ type: "fit" }));
  svg.addEventListener("pointerdown", () => select(null));

  model.on("change:items", onItems);
  model.on("change:status", onStatus);
  model.on("change:can_undo", onUndo);
  model.on("change:canvas", onCanvas);
  model.on("change:background", onBackground);
  model.on("change:look", onItems);
  model.on("msg:custom", onMessage);

  drawCanvas();
  drawBackground();
  drawItems();
  showStatus();

  return () => {
    model.off("change:items", onItems);
    model.off("change:status", onStatus);
    model.off("change:can_undo", onUndo);
    model.off("change:canvas", onCanvas);
    model.off("change:background", onBackground);
    model.off("change:look", onItems);
    model.off("msg:custom", onMessage);
    if (backdropUrl) URL.revokeObjectURL(backdropUrl);
  };
}

export default { render };
