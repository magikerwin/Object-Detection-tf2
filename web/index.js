const DATA_URL = "./data/voc2007_studio.json?v=2";

const MODEL_META = {
    retinanet: { label: "RetinaNet", short: "RetinaNet", color: "#F59E0B", ink: "#9a5b00", stroke: "#d97706" },
    fcos: { label: "FCOS", short: "FCOS", color: "#38BDF8", ink: "#0369a1", stroke: "#0284c7" },
    cornernet: { label: "CornerNet-Lite", short: "CornerNet", color: "#2DD4BF", ink: "#0b7a75", stroke: "#0d9488" },
};

const CLASS_COLORS = ["#38BDF8", "#F59E0B", "#2DD4BF"];
const CLASS_SHORT = ["pers", "car", "dog"];
const TP_COLOR = "#2DD4BF";
const FP_COLOR = "#FF5A2C";
const GT_DASH_COLOR = "#F8F5EE";

const state = {
    data: null,
    images: {},
    view: window.location.hash === "#report" ? "report" : "lab",
    lens: "compare",
    sceneIdx: 0,
    iouThresh: 0.5,
    scoreThresh: 0.25,
    hmapLayer: "fcos_ctr",
    hmapAlpha: 0.68,
    showGt: true,
    anchorLevel: 0,
    anchorCell: [0.46, 0.50],
    lastImageRect: null,
};

const $ = (id) => document.getElementById(id);

function boxIoU(a, b) {
    const x1 = Math.max(a[0], b[0]);
    const y1 = Math.max(a[1], b[1]);
    const x2 = Math.min(a[2], b[2]);
    const y2 = Math.min(a[3], b[3]);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    if (inter <= 0) return 0;
    const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
    const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
    return inter / Math.max(areaA + areaB - inter, 1e-8);
}

function matchDetections(gtBoxes, gtClasses, preds, scoreThresh, iouThresh) {
    const filtered = (preds || [])
        .filter((p) => p.score >= scoreThresh)
        .slice()
        .sort((a, b) => b.score - a.score);

    const used = new Array(gtBoxes.length).fill(false);
    const items = [];
    let tp = 0;
    let fp = 0;

    for (const p of filtered) {
        let bestIdx = -1;
        let bestIoU = 0;
        for (let i = 0; i < gtBoxes.length; i++) {
            if (used[i] || gtClasses[i] !== p.class_id) continue;
            const iou = boxIoU(p.box, gtBoxes[i]);
            if (iou > bestIoU) {
                bestIoU = iou;
                bestIdx = i;
            }
        }
        const isTp = bestIdx !== -1 && bestIoU >= iouThresh;
        if (isTp) {
            used[bestIdx] = true;
            tp += 1;
        } else {
            fp += 1;
        }
        items.push({ ...p, isTp, bestIoU });
    }

    const fn = gtBoxes.length - tp;
    return { items, tp, fp, fn };
}

function setStatus(text, kind = "ok") {
    const el = $("data-status");
    if (!el) return;
    el.textContent = text;
    el.className = "status-badge" + (kind === "loading" ? " loading" : kind === "error" ? " error" : "");
}

function setView(nextView, { updateHash = true, scrollTop = false } = {}) {
    state.view = nextView === "report" ? "report" : "lab";
    const isLab = state.view === "lab";
    $("view-lab").hidden = !isLab;
    $("view-report").hidden = isLab;

    document.querySelectorAll(".view-tab").forEach((btn) => {
        const active = btn.dataset.view === state.view;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", String(active));
    });

    if (updateHash) {
        const targetHash = isLab ? "" : "#report";
        if (window.location.hash !== targetHash) {
            history.replaceState(null, "", targetHash || window.location.pathname + window.location.search);
        }
    }

    if (scrollTop) {
        window.scrollTo({ top: 0, behavior: "auto" });
    }

    if (isLab && state.data) {
        requestAnimationFrame(() => renderLab());
    }
}

function setLens(nextLens) {
    state.lens = nextLens;
    document.querySelectorAll("#lens-tabs .tab-btn").forEach((btn) => {
        const active = btn.dataset.lens === nextLens;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", String(active));
    });

    $("panel-compare").hidden = nextLens !== "compare";
    $("panel-heatmaps").hidden = nextLens !== "heatmaps";
    $("panel-anchors").hidden = nextLens !== "anchors";

    const titles = {
        compare: "Ground Truth vs. Three Detectors",
        heatmaps: "Internal Spatial Activation Maps",
        anchors: "RetinaNet Anchors vs. FCOS Cell",
    };
    const hints = {
        compare: "Toggle IoU or drag the score slider to recompute live TP / FP / FN",
        heatmaps: "Compare FCOS P3/8 center-ness with CornerNet stride-4 TL/BR peaks",
        anchors: "Tap anywhere on the photo to move the pyramid cell and check anchor IoU",
    };
    $("stage-title").textContent = titles[nextLens];
    $("stage-hint").textContent = hints[nextLens];

    renderLegend();
    renderLab();
}

function renderLegend() {
    const el = $("stage-legend");
    if (!el) return;
    if (state.lens === "compare") {
        el.innerHTML = [
            legendItem(TP_COLOR, "TP Match"),
            legendItem(FP_COLOR, "FP Miss"),
            legendItem(GT_DASH_COLOR, "GT Box"),
        ].join("");
    } else if (state.lens === "heatmaps") {
        if (state.hmapLayer === "fcos_ctr") {
            el.innerHTML = legendItem("#38BDF8", "FCOS Center-ness (20×20)");
        } else if (state.hmapLayer === "cn_tl") {
            el.innerHTML = legendItem("#2DD4BF", "Top-Left Corner (40×40)");
        } else if (state.hmapLayer === "cn_br") {
            el.innerHTML = legendItem("#FF5A2C", "Bottom-Right Corner (40×40)");
        } else {
            el.innerHTML = legendItem("#2DD4BF", "TL Peak") + legendItem("#FF5A2C", "BR Peak");
        }
    } else {
        el.innerHTML = [
            legendItem("#F59E0B", "6 Anchors"),
            legendItem("#2DD4BF", "Best Anchor"),
            legendItem("#38BDF8", "FCOS Cell"),
        ].join("");
    }
}

function legendItem(color, label) {
    return `<span class="legend-item"><span class="legend-swatch" style="background:${color}"></span>${label}</span>`;
}

function syncSceneControls() {
    const scene = state.data.scenes[state.sceneIdx];
    $("scene-select").value = String(state.sceneIdx);
    document.querySelectorAll("#scene-chips .contrast-btn").forEach((btn, idx) => {
        btn.classList.toggle("active", idx === state.sceneIdx);
    });
    const note = $("scene-note");
    const clsNames = state.data.config.classes;
    const counts = {};
    scene.gt_classes.forEach((cid) => {
        const name = clsNames[cid] || `cls${cid}`;
        counts[name] = (counts[name] || 0) + 1;
    });
    const summary = Object.entries(counts)
        .map(([k, v]) => `${v} ${k}`)
        .join(", ");
    note.innerHTML = `<strong>${scene.label}</strong> (${scene.tag}) — ${scene.note} <br><span style="color:var(--muted)">GT: ${summary} · VOC2007 val #${scene.id}</span>`;
}

function populateSceneUI() {
    const select = $("scene-select");
    const chips = $("scene-chips");
    select.innerHTML = "";
    chips.innerHTML = "";

    state.data.scenes.forEach((s, idx) => {
        const opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = `${s.label} · ${s.tag}`;
        select.appendChild(opt);

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "contrast-btn" + (idx === state.sceneIdx ? " active" : "");
        btn.textContent = s.tag;
        btn.title = `${s.label} (${s.tag})`;
        btn.addEventListener("click", () => {
            state.sceneIdx = idx;
            syncSceneControls();
            renderLab();
        });
        chips.appendChild(btn);
    });

    syncSceneControls();
}

function drawPill(ctx, text, x, y, bg, fg, occupied, compact = false) {
    ctx.font = compact
        ? "700 8px ui-monospace, SFMono-Regular, Menlo, monospace"
        : "700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
    const padX = compact ? 3 : 4;
    const h = compact ? 11 : 13;
    const w = Math.ceil(ctx.measureText(text).width) + padX * 2;
    let px = Math.max(2, Math.min(x, occupied.boundsW - w - 2));
    let py = y - h - 2;
    if (py < 2) py = Math.min(occupied.boundsH - h - 2, y + 3);

    // Simple collision avoidance by nudging vertically.
    for (let attempt = 0; attempt < 5; attempt++) {
        const rect = { x: px, y: py, w, h };
        const hit = occupied.rects.some(
            (r) => !(rect.x + rect.w < r.x || rect.x > r.x + r.w || rect.y + rect.h < r.y || rect.y > r.y + r.h)
        );
        if (!hit) {
            occupied.rects.push(rect);
            break;
        }
        py = py + h + 2 <= occupied.boundsH - h ? py + h + 2 : Math.max(2, py - h - 2);
    }

    const rx = occupied.ox + px;
    const ry = occupied.oy + py;
    ctx.fillStyle = bg;
    roundRect(ctx, rx, ry, w, h, 3);
    ctx.fill();

    ctx.fillStyle = fg;
    ctx.textBaseline = "middle";
    ctx.fillText(text, rx + padX, ry + h / 2 + 0.5);
}

function roundRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
}

function drawEmptyCornerRings(ctx, scene, rx, ry, rw, rh) {
    scene.gt_boxes.forEach((b, i) => {
        const cid = scene.gt_classes[i];
        if (cid !== 0 && cid !== 2) return; // person or dog
        const pts = [
            [rx + b[0] * rw, ry + b[1] * rh],
            [rx + b[2] * rw, ry + b[1] * rh],
        ];
        pts.forEach(([px, py]) => {
            ctx.save();
            ctx.strokeStyle = "rgba(255, 90, 44, 0.85)";
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.arc(px, py, 5.5, 0, Math.PI * 2);
            ctx.stroke();
            ctx.restore();
        });
    });
}

function drawHeatmapGrid(ctx, grid, rx, ry, rw, rh, rgb, alpha) {
    const gh = grid.length;
    const gw = grid[0].length;
    const off = document.createElement("canvas");
    off.width = gw;
    off.height = gh;
    const octx = off.getContext("2d");
    const img = octx.createImageData(gw, gh);
    let maxV = 0;

    for (let y = 0; y < gh; y++) {
        for (let x = 0; x < gw; x++) {
            const v = Math.max(0, Math.min(1, grid[y][x]));
            if (v > maxV) maxV = v;
            const idx = (y * gw + x) * 4;
            const a = Math.pow(v, 0.72) * alpha;
            img.data[idx] = rgb[0];
            img.data[idx + 1] = rgb[1];
            img.data[idx + 2] = rgb[2];
            img.data[idx + 3] = Math.round(a * 255);
        }
    }
    octx.putImageData(img, 0, 0);
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, rx, ry, rw, rh);
    ctx.restore();
    return maxV;
}

function drawCompareStage(ctx, W, H, scene, img) {
    state.lastImageRect = null;
    const pad = W < 500 ? 10 : 14;
    const gap = W < 500 ? 10 : 12;
    const headerH = 22;
    const cellW = (W - pad * 2 - gap) / 2;
    const cellH = (H - pad * 2 - gap) / 2;

    const panels = [
        { key: "gt", title: "Ground Truth", sub: `${scene.gt_boxes.length} boxes` },
        { key: "retinanet", title: "RetinaNet", sub: "" },
        { key: "fcos", title: "FCOS", sub: "" },
        { key: "cornernet", title: "CornerNet-Lite", sub: "" },
    ];

    const sbRows = [
        `<div class="sb-row head"><span>Detector</span><span style="text-align:right">TP</span><span style="text-align:right">FP</span><span style="text-align:right">FN</span></div>`,
    ];

    panels.forEach((panel, idx) => {
        const col = idx % 2;
        const row = Math.floor(idx / 2);
        const cx = pad + col * (cellW + gap);
        const cy = pad + row * (cellH + gap);

        // Card background
        ctx.fillStyle = "#171A24";
        roundRect(ctx, cx, cy, cellW, cellH, 10);
        ctx.fill();
        ctx.strokeStyle = "rgba(255,255,255,0.08)";
        ctx.lineWidth = 1;
        ctx.stroke();

        // Image square fit
        const innerPad = 6;
        const availW = cellW - innerPad * 2;
        const availH = cellH - headerH - innerPad * 2;
        const side = Math.max(40, Math.min(availW, availH));
        const ix = cx + (cellW - side) / 2;
        const iy = cy + headerH + innerPad + (availH - side) / 2;

        // Draw photo
        ctx.save();
        roundRect(ctx, ix, iy, side, side, 6);
        ctx.clip();
        if (img) ctx.drawImage(img, ix, iy, side, side);

        // Draw boxes
        const occupied = { ox: ix, oy: iy, boundsW: side, boundsH: side, rects: [] };
        const compact = side < 175;

        if (panel.key === "gt") {
            scene.gt_boxes.forEach((b, i) => {
                const cid = scene.gt_classes[i];
                const colHex = CLASS_COLORS[cid] || GT_DASH_COLOR;
                const bx = ix + b[0] * side;
                const by = iy + b[1] * side;
                const bw = (b[2] - b[0]) * side;
                const bh = (b[3] - b[1]) * side;
                ctx.save();
                ctx.strokeStyle = colHex;
                ctx.lineWidth = compact ? 1.6 : 2;
                ctx.setLineDash([5, 3]);
                ctx.strokeRect(bx, by, bw, bh);
                ctx.restore();
                if (!compact || i < 4) {
                    drawPill(ctx, CLASS_SHORT[cid] || "obj", bx - ix, by - iy, colHex, "#101218", occupied, compact);
                }
            });
            drawEmptyCornerRings(ctx, scene, ix, iy, side, side);
        } else {
            const matched = matchDetections(
                scene.gt_boxes,
                scene.gt_classes,
                scene.predictions[panel.key],
                state.scoreThresh,
                state.iouThresh
            );
            panel.sub = compact ? `${matched.tp}/${matched.fp}` : `TP ${matched.tp} · FP ${matched.fp}`;
            sbRows.push(
                `<div class="sb-row">
                    <span class="sb-name">${MODEL_META[panel.key].short}</span>
                    <span class="sb-val tp">${matched.tp}</span>
                    <span class="sb-val fp">${matched.fp}</span>
                    <span class="sb-val fn">${matched.fn}</span>
                </div>`
            );

            // Light GT reference outline
            scene.gt_boxes.forEach((b) => {
                ctx.save();
                ctx.strokeStyle = "rgba(248,245,238,0.38)";
                ctx.lineWidth = 1.2;
                ctx.setLineDash([3, 3]);
                ctx.strokeRect(ix + b[0] * side, iy + b[1] * side, (b[2] - b[0]) * side, (b[3] - b[1]) * side);
                ctx.restore();
            });

            // Draw box outlines (lowest score first so TP/high-score stay crisp)
            matched.items
                .slice()
                .reverse()
                .forEach((p) => {
                    const bx = ix + p.box[0] * side;
                    const by = iy + p.box[1] * side;
                    const bw = (p.box[2] - p.box[0]) * side;
                    const bh = (p.box[3] - p.box[1]) * side;
                    const stroke = p.isTp ? TP_COLOR : FP_COLOR;
                    ctx.save();
                    ctx.strokeStyle = stroke;
                    ctx.globalAlpha = p.isTp ? 0.95 : 0.78;
                    ctx.lineWidth = p.isTp ? (compact ? 1.8 : 2.2) : (compact ? 1.3 : 1.6);
                    ctx.strokeRect(bx, by, bw, bh);
                    ctx.restore();
                });

            // Draw pill labels only for the highest-confidence detections to keep photos legible.
            const maxLabels = compact ? 3 : 4;
            matched.items.slice(0, maxLabels).forEach((p) => {
                const stroke = p.isTp ? TP_COLOR : FP_COLOR;
                const lbl = compact
                    ? `${p.score.toFixed(2)}`
                    : `${CLASS_SHORT[p.class_id]} ${p.score.toFixed(2)}`;
                drawPill(ctx, lbl, p.box[0] * side, p.box[1] * side, stroke, "#101218", occupied, compact);
            });
        }
        ctx.restore();

        // Panel header text
        ctx.font = "700 11px -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
        ctx.fillStyle = "#F4F0E6";
        ctx.textBaseline = "middle";
        ctx.fillText(panel.title, cx + 10, cy + headerH / 2 + 2);

        if (panel.sub) {
            ctx.font = "700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
            const sw = ctx.measureText(panel.sub).width;
            ctx.fillStyle = panel.key === "gt" ? "#B8BAC6" : "#2DD4BF";
            ctx.fillText(panel.sub, cx + cellW - sw - 10, cy + headerH / 2 + 2);
        }
    });

    $("scene-scoreboard").innerHTML = sbRows.join("");
    $("pill-iou").textContent = `IoU ≥ ${state.iouThresh.toFixed(2)}`;
    $("pill-score").textContent = `Score ≥ ${state.scoreThresh.toFixed(2)}`;
}

function drawHeatmapsStage(ctx, W, H, scene, img) {
    const pad = 18;
    const availW = W - pad * 2;
    const availH = H - pad * 2;
    const side = Math.max(120, Math.min(availW, availH));
    const ix = (W - side) / 2;
    const iy = (H - side) / 2;
    state.lastImageRect = { x: ix, y: iy, w: side, h: side };

    ctx.save();
    roundRect(ctx, ix, iy, side, side, 10);
    ctx.clip();
    if (img) ctx.drawImage(img, ix, iy, side, side);

    let readout = "";
    if (state.hmapLayer === "fcos_ctr") {
        const peak = drawHeatmapGrid(ctx, scene.fcos_centerness, ix, iy, side, side, [56, 189, 248], state.hmapAlpha);
        readout = `<strong>FCOS Center-ness (P3/8, 20×20):</strong> Peak activation <code>${peak.toFixed(3)}</code>. Center-ness suppresses low-quality border boxes before NMS.`;
    } else if (state.hmapLayer === "cn_tl") {
        const peak = drawHeatmapGrid(ctx, scene.cornernet_tl, ix, iy, side, side, [45, 212, 191], state.hmapAlpha);
        readout = `<strong>CornerNet-Lite Top-Left Map (40×40):</strong> Peak <code>${peak.toFixed(3)}</code>. Stride-4 Corner Pooling pulls horizontal and vertical edge cues into the top-left corner.`;
    } else if (state.hmapLayer === "cn_br") {
        const peak = drawHeatmapGrid(ctx, scene.cornernet_br, ix, iy, side, side, [255, 90, 44], state.hmapAlpha);
        readout = `<strong>CornerNet-Lite Bottom-Right Map (40×40):</strong> Peak <code>${peak.toFixed(3)}</code>. Paired with TL peaks via 1-D associative embeddings.`;
    } else {
        const pTl = drawHeatmapGrid(ctx, scene.cornernet_tl, ix, iy, side, side, [45, 212, 191], state.hmapAlpha * 0.92);
        const pBr = drawHeatmapGrid(ctx, scene.cornernet_br, ix, iy, side, side, [255, 90, 44], state.hmapAlpha * 0.92);
        readout = `<strong>CornerNet-Lite TL + BR Overlay:</strong> TL peak <code>${pTl.toFixed(3)}</code> (teal), BR peak <code>${pBr.toFixed(3)}</code> (orange). Notice empty bbox corners for people and dogs.`;
    }

    if (state.showGt) {
        const occupied = { ox: ix, oy: iy, boundsW: side, boundsH: side, rects: [] };
        scene.gt_boxes.forEach((b, i) => {
            const cid = scene.gt_classes[i];
            ctx.save();
            ctx.strokeStyle = "rgba(248,245,238,0.88)";
            ctx.lineWidth = 1.8;
            ctx.setLineDash([5, 3]);
            ctx.strokeRect(ix + b[0] * side, iy + b[1] * side, (b[2] - b[0]) * side, (b[3] - b[1]) * side);
            ctx.restore();
            drawPill(ctx, CLASS_SHORT[cid] || "obj", b[0] * side, b[1] * side, "rgba(20,21,26,0.85)", "#F8F5EE", occupied);
        });
        drawEmptyCornerRings(ctx, scene, ix, iy, side, side);
    }

    ctx.restore();

    ctx.strokeStyle = "rgba(255,255,255,0.14)";
    ctx.lineWidth = 1;
    roundRect(ctx, ix, iy, side, side, 10);
    ctx.stroke();

    $("hmap-readout").innerHTML = readout;
    $("pill-iou").textContent = state.hmapLayer === "fcos_ctr" ? "Stride 8 · 20×20" : "Stride 4 · 40×40";
    $("pill-score").textContent = `Alpha ${Math.round(state.hmapAlpha * 100)}%`;
}

function drawAnchorsStage(ctx, W, H, scene, img) {
    const pad = 18;
    const availW = W - pad * 2;
    const availH = H - pad * 2;
    const side = Math.max(120, Math.min(availW, availH));
    const ix = (W - side) / 2;
    const iy = (H - side) / 2;
    state.lastImageRect = { x: ix, y: iy, w: side, h: side };

    const lvl = state.anchorLevel;
    const step = state.data.steps[lvl];
    const gridN = 160 / step;
    const gx = Math.max(0, Math.min(gridN - 1, Math.floor(state.anchorCell[0] * gridN)));
    const gy = Math.max(0, Math.min(gridN - 1, Math.floor(state.anchorCell[1] * gridN)));
    const cxNorm = (gx + 0.5) / gridN;
    const cyNorm = (gy + 0.5) / gridN;

    const anchors = state.data.anchor_sizes.slice(lvl * 6, lvl * 6 + 6);
    const scored = anchors.map(([aw, ah], i) => {
        const halfW = aw / 320;
        const halfH = ah / 320;
        const box = [cxNorm - halfW, cyNorm - halfH, cxNorm + halfW, cyNorm + halfH];
        let bestIoU = 0;
        let bestGt = null;
        scene.gt_boxes.forEach((gt) => {
            const iou = boxIoU(box, gt);
            if (iou > bestIoU) {
                bestIoU = iou;
                bestGt = gt;
            }
        });
        return { i, aw, ah, box, bestIoU, bestGt };
    });

    const bestAnchor = scored.reduce((a, b) => (b.bestIoU > a.bestIoU ? b : a), scored[0]);

    ctx.save();
    roundRect(ctx, ix, iy, side, side, 10);
    ctx.clip();
    if (img) ctx.drawImage(img, ix, iy, side, side);

    // Subtle feature-map grid
    ctx.strokeStyle = "rgba(255,255,255,0.14)";
    ctx.lineWidth = 0.7;
    for (let k = 1; k < gridN; k++) {
        const pos = (k / gridN) * side;
        ctx.beginPath();
        ctx.moveTo(ix + pos, iy);
        ctx.lineTo(ix + pos, iy + side);
        ctx.moveTo(ix, iy + pos);
        ctx.lineTo(ix + side, iy + pos);
        ctx.stroke();
    }

    // GT boxes
    scene.gt_boxes.forEach((b) => {
        ctx.save();
        ctx.strokeStyle = "rgba(248,245,238,0.88)";
        ctx.lineWidth = 1.9;
        ctx.setLineDash([5, 3]);
        ctx.strokeRect(ix + b[0] * side, iy + b[1] * side, (b[2] - b[0]) * side, (b[3] - b[1]) * side);
        ctx.restore();
    });

    // All 6 RetinaNet anchors
    scored.forEach((a) => {
        const isBest = a.i === bestAnchor.i && bestAnchor.bestIoU > 0;
        const bx = ix + a.box[0] * side;
        const by = iy + a.box[1] * side;
        const bw = (a.box[2] - a.box[0]) * side;
        const bh = (a.box[3] - a.box[1]) * side;
        ctx.save();
        ctx.strokeStyle = isBest ? "#2DD4BF" : "rgba(245,158,11,0.58)";
        ctx.lineWidth = isBest ? 2.6 : 1.1;
        ctx.strokeRect(bx, by, bw, bh);
        ctx.restore();
    });

    // FCOS center dot + (l,t,r,b) rays to nearest containing GT box
    const px = ix + cxNorm * side;
    const py = iy + cyNorm * side;
    const containingGt = scene.gt_boxes.find((b) => cxNorm >= b[0] && cxNorm <= b[2] && cyNorm >= b[1] && cyNorm <= b[3]);
    if (containingGt) {
        ctx.save();
        ctx.strokeStyle = "#38BDF8";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(ix + containingGt[0] * side, py);
        ctx.lineTo(ix + containingGt[2] * side, py);
        ctx.moveTo(px, iy + containingGt[1] * side);
        ctx.lineTo(px, iy + containingGt[3] * side);
        ctx.stroke();
        ctx.restore();
    }

    ctx.fillStyle = "#38BDF8";
    ctx.beginPath();
    ctx.arc(px, py, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#101218";
    ctx.lineWidth = 1.8;
    ctx.stroke();

    ctx.restore();

    ctx.strokeStyle = "rgba(255,255,255,0.14)";
    ctx.lineWidth = 1;
    roundRect(ctx, ix, iy, side, side, 10);
    ctx.stroke();

    // Update anchor IoU bars
    $("anchor-iou-bars").innerHTML = scored
        .map((a) => {
            const pct = Math.min(100, a.bestIoU * 100);
            const cls = a.bestIoU >= 0.45 ? "good" : a.i === bestAnchor.i && a.bestIoU > 0 ? "accent" : "";
            return `<div class="score-row">
                <span class="score-name">${a.aw}×${a.ah}px</span>
                <div class="score-track"><div class="score-fill ${cls}" style="width:${pct.toFixed(1)}%"></div></div>
                <span class="score-val">${a.bestIoU.toFixed(2)}</span>
            </div>`;
        })
        .join("");

    const levelName = `P${lvl + 3}/${step}`;
    const posNote = bestAnchor.bestIoU >= 0.45
        ? `<span class="cue-teal">Positive RetinaNet match (IoU ≥ 0.45)</span>`
        : `<span class="cue-orange">No positive anchor here (IoU &lt; 0.45)</span>`;
    const fcosNote = containingGt
        ? `FCOS cell sits inside a GT box and directly regresses <code>(l, t, r, b)</code> rays.`
        : `FCOS cell sits outside every GT box (background).`;

    $("anchor-readout").innerHTML = `<strong>${levelName} cell (${gx}, ${gy}):</strong> ${posNote}. ${fcosNote}`;
    $("pill-iou").textContent = `${levelName} · Cell (${gx},${gy})`;
    $("pill-score").textContent = `Best IoU ${bestAnchor.bestIoU.toFixed(2)}`;
}

function renderLab() {
    if (!state.data || state.view !== "lab") return;
    const canvas = $("stage-canvas");
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.round(rect.width);
    const H = Math.round(rect.height || W * (14 / 19));
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
        canvas.width = Math.round(W * dpr);
        canvas.height = Math.round(H * dpr);
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#101218";
    ctx.fillRect(0, 0, W, H);

    const scene = state.data.scenes[state.sceneIdx];
    const img = state.images[scene.id];

    if (state.lens === "compare") {
        drawCompareStage(ctx, W, H, scene, img);
    } else if (state.lens === "heatmaps") {
        drawHeatmapsStage(ctx, W, H, scene, img);
    } else {
        drawAnchorsStage(ctx, W, H, scene, img);
    }
}

/* Report SVGs */
function svgEl(w, h, body, label) {
    return `<svg class="fig-panel-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="${label}">${body}</svg>`;
}

function renderReport() {
    if (!state.data) return;
    const results = state.data.results;
    const cfg = state.data.config;
    $("bench-subtitle").textContent =
        `Measured on ${cfg.test_samples} disjoint official Pascal VOC 2007 validation photos (person, car, dog) at ${cfg.input_shape[0]}×${cfg.input_shape[1]}.`;

    renderFigReversal(results);
    renderFigArchFlow(results);
    renderFigClassLoss(results, state.data.loss_curves);
    renderFigAudit();
    renderBenchTable(results);
}

function renderFigReversal(results) {
    // Left: grouped bars for mAP@50, mAP@75, mAP@50:95
    const W = 340;
    const H = 212;
    const metrics = [
        { key: "map_50", label: "mAP@50" },
        { key: "map_75", label: "mAP@75" },
        { key: "map_50_95", label: "mAP@50:95" },
    ];
    const padL = 36;
    const padR = 14;
    const padT = 36;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxY = 0.56;

    let left = `<text x="12" y="18" font-size="11" font-weight="700" fill="#14151a">AP across IoU thresholds</text>`;
    // Legend
    results.forEach((r, i) => {
        const lx = 12 + i * 102;
        left += `<rect x="${lx}" y="25" width="8" height="8" rx="2" fill="${MODEL_META[r.key].color}"/>`;
        left += `<text x="${lx + 11}" y="32" font-size="8.8" fill="#4c4d57">${MODEL_META[r.key].short}</text>`;
    });

    // Gridlines
    [0, 0.2, 0.4, 0.55].forEach((v) => {
        const gy = padT + plotH * (1 - v / maxY);
        left += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="#e5e7eb" stroke-width="1"/>`;
        left += `<text x="${padL - 5}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="8.5" fill="#6b7280">${Math.round(v * 100)}%</text>`;
    });

    const gW = plotW / metrics.length;
    const barW = 20;
    metrics.forEach((m, mi) => {
        const gx = padL + mi * gW + gW / 2;
        results.forEach((r, ri) => {
            const val = r[m.key];
            const bh = (val / maxY) * plotH;
            const bx = gx - 1.5 * barW - 3 + ri * (barW + 3);
            const by = padT + plotH - bh;
            left += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW}" height="${bh.toFixed(1)}" rx="2" fill="${MODEL_META[r.key].color}"/>`;
            left += `<text x="${(bx + barW / 2).toFixed(1)}" y="${(by - 4).toFixed(1)}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#14151a">${(val * 100).toFixed(1)}</text>`;
        });
        left += `<text x="${gx.toFixed(1)}" y="${H - 12}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#14151a">${m.label}</text>`;
    });

    // Right: mAP@75 / mAP@50 retention bars
    const rH = 212;
    let right = `<text x="12" y="18" font-size="11" font-weight="700" fill="#14151a">Tight-box retention (mAP@75 ÷ mAP@50)</text>`;
    results.forEach((r, i) => {
        const pct = (r.map_75 / r.map_50) * 100;
        const y = 52 + i * 50;
        const trackW = 210;
        const fillW = Math.min(trackW, (pct / 60) * trackW);
        right += `<text x="14" y="${y}" font-size="10" font-weight="700" fill="#14151a">${MODEL_META[r.key].label}</text>`;
        right += `<text x="326" y="${y}" text-anchor="end" font-size="10.5" font-weight="700" fill="${MODEL_META[r.key].ink}">${pct.toFixed(1)}%</text>`;
        right += `<rect x="14" y="${y + 8}" width="312" height="14" rx="7" fill="#efeae0"/>`;
        right += `<rect x="14" y="${y + 8}" width="${((pct / 60) * 312).toFixed(1)}" height="14" rx="7" fill="${MODEL_META[r.key].color}"/>`;
        right += `<text x="14" y="${y + 34}" font-size="8.6" fill="#5a5963">${(r.map_50 * 100).toFixed(1)}% @50 → ${(r.map_75 * 100).toFixed(1)}% @75</text>`;
    });

    $("fig-reversal").innerHTML =
        svgEl(W, H, left, "Grouped bar chart of mAP@50, mAP@75, and mAP@50:95") +
        svgEl(W, rH, right, "Retention ratio from mAP@50 to mAP@75");
}

function renderFigArchFlow(results) {
    const W = 340;
    const H = 204;

    let left = `<text x="12" y="18" font-size="11" font-weight="700" fill="#14151a">Shared frozen backbone → 3 heads</text>`;
    // Input + Backbone
    left += `<rect x="12" y="72" width="66" height="60" rx="8" fill="#161b2e"/>`;
    left += `<text x="45" y="96" text-anchor="middle" font-size="9" font-weight="700" fill="#f4f0e6">VOC Photo</text>`;
    left += `<text x="45" y="110" text-anchor="middle" font-size="8.2" fill="#b8bac6">160×160×3</text>`;

    left += `<line x1="78" y1="102" x2="95" y2="102" stroke="#5a5963" stroke-width="1.5"/>`;
    left += `<rect x="95" y="64" width="84" height="76" rx="8" fill="#e8e1d3" stroke="#14151a" stroke-opacity="0.22"/>`;
    left += `<text x="137" y="88" text-anchor="middle" font-size="9" font-weight="700" fill="#14151a">MobileNetV2</text>`;
    left += `<text x="137" y="102" text-anchor="middle" font-size="8" fill="#4c4d57">frozen (2.26M)</text>`;
    left += `<text x="137" y="118" text-anchor="middle" font-size="8.5" font-weight="700" fill="#0369a1">+ FPN(64)</text>`;
    left += `<text x="137" y="130" text-anchor="middle" font-size="7.6" fill="#5a5963">P3/8 · P4/16 · P5/32</text>`;

    const heads = [
        { y: 36, name: "RetinaNet", sub: "18 anchors · Focal", color: "#F59E0B" },
        { y: 86, name: "FCOS", sub: "(l,t,r,b) · center-ness", color: "#38BDF8" },
        { y: 136, name: "CornerNet-Lite", sub: "stride-4 TL / BR", color: "#2DD4BF" },
    ];
    heads.forEach((h) => {
        left += `<path d="M179 102 C194 102, 192 ${h.y + 20}, 206 ${h.y + 20}" fill="none" stroke="${h.color}" stroke-width="2"/>`;
        left += `<rect x="206" y="${h.y}" width="122" height="40" rx="8" fill="#fdfbf6" stroke="${h.color}" stroke-width="1.6"/>`;
        left += `<text x="216" y="${h.y + 17}" font-size="9.5" font-weight="700" fill="#14151a">${h.name}</text>`;
        left += `<text x="216" y="${h.y + 30}" font-size="8" fill="#4c4d57">${h.sub}</text>`;
    });

    // Right: frozen vs trainable parameter breakdown
    let right = `<text x="12" y="18" font-size="11" font-weight="700" fill="#14151a">Frozen vs. trainable parameters</text>`;
    right += `<rect x="14" y="27" width="8" height="8" rx="2" fill="#cbd5e1"/>`;
    right += `<text x="25" y="34" font-size="8.6" fill="#4c4d57">Frozen ImageNet</text>`;
    right += `<rect x="112" y="27" width="8" height="8" rx="2" fill="#b82d10"/>`;
    right += `<text x="123" y="34" font-size="8.6" fill="#4c4d57">Trainable FPN + Head</text>`;

    results.forEach((r, i) => {
        const y = 60 + i * 48;
        const total = r.params;
        const frozen = total - r.trainable_params;
        const barMax = 300;
        const maxTotal = 2800000;
        const frozenW = (frozen / maxTotal) * barMax;
        const trainW = (r.trainable_params / maxTotal) * barMax;

        right += `<text x="14" y="${y}" font-size="10" font-weight="700" fill="#14151a">${MODEL_META[r.key].label}</text>`;
        right += `<text x="326" y="${y}" text-anchor="end" font-size="9.2" font-weight="700" fill="#b82d10">${Math.round(r.trainable_params / 1000)}K trainable</text>`;
        right += `<rect x="14" y="${y + 7}" width="${frozenW.toFixed(1)}" height="16" rx="4" fill="#cbd5e1"/>`;
        right += `<rect x="${(14 + frozenW).toFixed(1)}" y="${y + 7}" width="${trainW.toFixed(1)}" height="16" rx="4" fill="${MODEL_META[r.key].color}"/>`;
        right += `<text x="14" y="${y + 34}" font-size="8.4" fill="#5a5963">${(frozen / 1e6).toFixed(2)}M frozen + ${(r.trainable_params / 1e3).toFixed(0)}K trained · ${r.infer_ms_per_img.toFixed(1)} ms/img CPU</text>`;
    });

    $("fig-arch-flow").innerHTML =
        svgEl(W, H, left, "Shared backbone feature flow diagram") +
        svgEl(W, H, right, "Frozen versus trainable parameter counts");
}

function renderFigClassLoss(results, lossCurves) {
    const W = 340;
    const H = 208;
    const classes = [
        { id: "0", label: "Person" },
        { id: "1", label: "Car" },
        { id: "2", label: "Dog" },
    ];
    const padL = 34;
    const padR = 14;
    const padT = 36;
    const padB = 32;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxAP = 0.7;

    let left = `<text x="12" y="18" font-size="11" font-weight="700" fill="#14151a">Per-class AP@50</text>`;
    results.forEach((r, i) => {
        const lx = 12 + i * 102;
        left += `<rect x="${lx}" y="25" width="8" height="8" rx="2" fill="${MODEL_META[r.key].color}"/>`;
        left += `<text x="${lx + 11}" y="32" font-size="8.8" fill="#4c4d57">${MODEL_META[r.key].short}</text>`;
    });

    [0, 0.2, 0.4, 0.6].forEach((v) => {
        const gy = padT + plotH * (1 - v / maxAP);
        left += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="#e5e7eb" stroke-width="1"/>`;
        left += `<text x="${padL - 5}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="8.5" fill="#6b7280">${Math.round(v * 100)}%</text>`;
    });

    const gW = plotW / classes.length;
    const barW = 20;
    classes.forEach((c, ci) => {
        const gx = padL + ci * gW + gW / 2;
        results.forEach((r, ri) => {
            const val = r.per_class_ap50[c.id];
            const bh = (val / maxAP) * plotH;
            const bx = gx - 1.5 * barW - 3 + ri * (barW + 3);
            const by = padT + plotH - bh;
            left += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW}" height="${bh.toFixed(1)}" rx="2" fill="${MODEL_META[r.key].color}"/>`;
            left += `<text x="${(bx + barW / 2).toFixed(1)}" y="${(by - 4).toFixed(1)}" text-anchor="middle" font-size="8.2" font-weight="700" fill="#14151a">${(val * 100).toFixed(0)}</text>`;
        });
        left += `<text x="${gx.toFixed(1)}" y="${H - 11}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#14151a">${c.label}</text>`;
    });

    // Right: normalized 18-epoch loss curves
    let right = `<text x="12" y="18" font-size="11" font-weight="700" fill="#14151a">Normalized training loss (loss ÷ epoch 1)</text>`;
    results.forEach((r, i) => {
        const lx = 12 + i * 102;
        right += `<line x1="${lx}" y1="29" x2="${lx + 11}" y2="29" stroke="${MODEL_META[r.key].stroke}" stroke-width="2.4"/>`;
        right += `<text x="${lx + 14}" y="32" font-size="8.8" fill="#4c4d57">${MODEL_META[r.key].short}</text>`;
    });

    [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
        const gy = padT + plotH * (1 - v);
        right += `<line x1="${padL}" y1="${gy.toFixed(1)}" x2="${W - padR}" y2="${gy.toFixed(1)}" stroke="#e5e7eb" stroke-width="1"/>`;
        right += `<text x="${padL - 5}" y="${(gy + 3).toFixed(1)}" text-anchor="end" font-size="8.5" fill="#6b7280">${v.toFixed(2)}</text>`;
    });

    ["retinanet", "fcos", "cornernet"].forEach((key) => {
        const arr = lossCurves[key] || [];
        if (!arr.length) return;
        const l0 = Math.max(arr[0], 1e-8);
        const pts = arr
            .map((val, i) => {
                const x = padL + (i / Math.max(arr.length - 1, 1)) * plotW;
                const y = padT + plotH * (1 - Math.min(1, val / l0));
                return `${x.toFixed(1)},${y.toFixed(1)}`;
            })
            .join(" ");
        right += `<polyline points="${pts}" fill="none" stroke="${MODEL_META[key].stroke}" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>`;
    });

    [1, 6, 12, 18].forEach((ep) => {
        const x = padL + ((ep - 1) / 17) * plotW;
        right += `<text x="${x.toFixed(1)}" y="${H - 11}" text-anchor="middle" font-size="8.5" fill="#6b7280">Ep ${ep}</text>`;
    });

    $("fig-class-loss").innerHTML =
        svgEl(W, H, left, "Per-class AP@50 grouped bar chart") +
        svgEl(W, H, right, "Normalized 18-epoch training loss curves");
}

function renderFigAudit() {
    const W = 340;
    const H = 172;
    const leftCards = [
        { title: "H/W coordinate swap", desc: "x divided by height, y by width in RetinaNet" },
        { title: "-1 dummy box leakage", desc: "Padded GT targets corrupted IoU & empty losses" },
        { title: "Broken TF2 entry point", desc: "Missing imports, BN stats drift, dynamic while_loop" },
    ];
    const rightCards = [
        { title: "96×128 round-trip tests", desc: "Non-square H/W assertions lock box math" },
        { title: "Stable Focal + GIoU", desc: "Valid masking + max(N_pos, 1) prevents NaNs" },
        { title: "Unrolled CornerPool", desc: "O(log W) static shifts + frozen ImageNet BN" },
    ];

    let left = `<text x="12" y="18" font-size="11" font-weight="700" fill="#b82d10">Legacy 2021 Failure Modes</text>`;
    leftCards.forEach((c, i) => {
        const y = 30 + i * 44;
        left += `<rect x="12" y="${y}" width="316" height="36" rx="8" fill="#fef2f2" stroke="#fecaca"/>`;
        left += `<text x="22" y="${y + 14}" font-size="9.6" font-weight="700" fill="#991b1b">${c.title}</text>`;
        left += `<text x="22" y="${y + 27}" font-size="8.6" fill="#7f1d1d">${c.desc}</text>`;
    });

    let right = `<text x="12" y="18" font-size="11" font-weight="700" fill="#0b7a75">Verified Keras 3 Pipeline</text>`;
    rightCards.forEach((c, i) => {
        const y = 30 + i * 44;
        right += `<rect x="12" y="${y}" width="316" height="36" rx="8" fill="#f0fdfa" stroke="#99f6e4"/>`;
        right += `<text x="22" y="${y + 14}" font-size="9.6" font-weight="700" fill="#115e59">${c.title}</text>`;
        right += `<text x="22" y="${y + 27}" font-size="8.6" fill="#134e4a">${c.desc}</text>`;
    });

    $("fig-audit").innerHTML =
        svgEl(W, H, left, "Legacy 2021 bugs diagnosed") +
        svgEl(W, H, right, "Verified Keras 3 fixes");
}

function renderBenchTable(results) {
    const tbody = document.querySelector("#bench-table tbody");
    const maxMap50 = Math.max(...results.map((r) => r.map_50));
    const maxMap75 = Math.max(...results.map((r) => r.map_75));
    const maxCoco = Math.max(...results.map((r) => r.map_50_95));
    const maxRec = Math.max(...results.map((r) => r.mean_recall_50));
    const maxP = Math.max(...results.map((r) => r.per_class_ap50["0"]));
    const maxC = Math.max(...results.map((r) => r.per_class_ap50["1"]));
    const maxD = Math.max(...results.map((r) => r.per_class_ap50["2"]));
    const minTrain = Math.min(...results.map((r) => r.trainable_params));
    const minMs = Math.min(...results.map((r) => r.infer_ms_per_img));

    tbody.innerHTML = results
        .map((r) => {
            const cls = (cond) => (cond ? ' class="num best"' : ' class="num"');
            return `<tr>
                <td><strong>${r.name}</strong></td>
                <td${cls(r.map_50 === maxMap50)}>${(r.map_50 * 100).toFixed(2)}%</td>
                <td${cls(r.map_75 === maxMap75)}>${(r.map_75 * 100).toFixed(2)}%</td>
                <td${cls(r.map_50_95 === maxCoco)}>${(r.map_50_95 * 100).toFixed(2)}%</td>
                <td${cls(r.mean_recall_50 === maxRec)}>${(r.mean_recall_50 * 100).toFixed(2)}%</td>
                <td${cls(r.per_class_ap50["0"] === maxP)}>${(r.per_class_ap50["0"] * 100).toFixed(1)}%</td>
                <td${cls(r.per_class_ap50["1"] === maxC)}>${(r.per_class_ap50["1"] * 100).toFixed(1)}%</td>
                <td${cls(r.per_class_ap50["2"] === maxD)}>${(r.per_class_ap50["2"] * 100).toFixed(1)}%</td>
                <td${cls(r.trainable_params === minTrain)}>${Math.round(r.trainable_params / 1000)}K</td>
                <td${cls(r.infer_ms_per_img === minMs)}>${r.infer_ms_per_img.toFixed(1)}</td>
            </tr>`;
        })
        .join("");
}

function loadImages(scenes) {
    return Promise.all(
        scenes.map(
            (s) =>
                new Promise((resolve) => {
                    const img = new Image();
                    img.onload = () => {
                        state.images[s.id] = img;
                        resolve();
                    };
                    img.onerror = () => resolve();
                    img.src = s.image_uri;
                })
        )
    );
}

function wireEvents() {
    document.querySelectorAll(".view-tab").forEach((btn) => {
        btn.addEventListener("click", () => setView(btn.dataset.view));
    });

    document.querySelectorAll("[data-goto-view]").forEach((btn) => {
        btn.addEventListener("click", () => setView(btn.dataset.gotoView, { scrollTop: true }));
    });

    document.querySelectorAll("#lens-tabs .tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => setLens(btn.dataset.lens));
    });

    $("scene-select").addEventListener("change", (e) => {
        state.sceneIdx = Number(e.target.value) || 0;
        syncSceneControls();
        renderLab();
    });

    document.querySelectorAll("#iou-toggle .contrast-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            state.iouThresh = Number(btn.dataset.iou);
            document.querySelectorAll("#iou-toggle .contrast-btn").forEach((b) =>
                b.classList.toggle("active", b === btn)
            );
            renderLab();
        });
    });

    $("score-slider").addEventListener("input", (e) => {
        state.scoreThresh = Number(e.target.value);
        $("score-val").textContent = state.scoreThresh.toFixed(2);
        renderLab();
    });

    document.querySelectorAll("#heatmap-toggle .contrast-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            state.hmapLayer = btn.dataset.hmap;
            document.querySelectorAll("#heatmap-toggle .contrast-btn").forEach((b) =>
                b.classList.toggle("active", b === btn)
            );
            renderLegend();
            renderLab();
        });
    });

    $("hmap-alpha").addEventListener("input", (e) => {
        state.hmapAlpha = Number(e.target.value);
        $("hmap-alpha-val").textContent = `${Math.round(state.hmapAlpha * 100)}%`;
        renderLab();
    });

    $("hmap-show-gt").addEventListener("change", (e) => {
        state.showGt = e.target.checked;
        renderLab();
    });

    document.querySelectorAll("#level-toggle .contrast-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            state.anchorLevel = Number(btn.dataset.level);
            document.querySelectorAll("#level-toggle .contrast-btn").forEach((b) =>
                b.classList.toggle("active", b === btn)
            );
            renderLab();
        });
    });

    $("stage-canvas").addEventListener("pointerdown", (e) => {
        if (state.lens !== "anchors" || !state.lastImageRect) return;
        const rect = $("stage-canvas").getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        const ir = state.lastImageRect;
        if (x < ir.x || x > ir.x + ir.w || y < ir.y || y > ir.y + ir.h) return;
        state.anchorCell = [
            Math.max(0.01, Math.min(0.99, (x - ir.x) / ir.w)),
            Math.max(0.01, Math.min(0.99, (y - ir.y) / ir.h)),
        ];
        renderLab();
    });

    $("open-reversal-lab-btn").addEventListener("click", () => {
        const flipIdx = state.data ? state.data.scenes.findIndex((s) => s.tag === "Tight-Box Flip") : -1;
        if (flipIdx >= 0) {
            state.sceneIdx = flipIdx;
            syncSceneControls();
        }
        state.iouThresh = 0.75;
        document.querySelectorAll("#iou-toggle .contrast-btn").forEach((b) =>
            b.classList.toggle("active", Number(b.dataset.iou) === 0.75)
        );
        setView("lab", { scrollTop: true });
        setLens("compare");
    });

    window.addEventListener("hashchange", () => {
        setView(window.location.hash === "#report" ? "report" : "lab", { updateHash: false });
    });

    window.addEventListener("resize", () => {
        if (state.view === "lab") renderLab();
    });
}

async function init() {
    wireEvents();
    setView(state.view, { updateHash: false });
    renderLegend();

    try {
        const res = await fetch(DATA_URL);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        state.data = await res.json();
        await loadImages(state.data.scenes);
        populateSceneUI();
        renderReport();
        setStatus(`Ready · ${state.data.scenes.length} real VOC scenes`, "ok");
        renderLab();
    } catch (err) {
        setStatus("Load failed", "error");
        $("scene-note").textContent = `Could not load ${DATA_URL}: ${err.message}`;
    }
}

init();
