import { app } from "../../scripts/app.js";

const MAX_REGIONS = 5;

function findPromptWidget(node, index) {
    return node.widgets?.find((w) => w.name === `prompt_${index}`);
}

function findMaskInputIndex(node, index) {
    return node.inputs?.findIndex((inp) => inp.name === `mask_${index}`) ?? -1;
}

function setWidgetVisible(widget, visible) {
    if (!widget) return;
    if (widget._coinveOrigType === undefined) {
        widget._coinveOrigType = widget.type;
        widget._coinveOrigComputeSize = widget.computeSize;
    }
    if (visible) {
        widget.type = widget._coinveOrigType;
        widget.hidden = false;
        if (widget._coinveOrigComputeSize) {
            widget.computeSize = widget._coinveOrigComputeSize;
        } else {
            delete widget.computeSize;
        }
        if (widget.inputEl) {
            widget.inputEl.style.display = "";
        }
    } else {
        widget.type = "hidden";
        widget.hidden = true;
        widget.computeSize = () => [0, -4];
        if (widget.inputEl) {
            widget.inputEl.style.display = "none";
        }
    }
}

function ensureMaskInputMeta(node) {
    if (!node._coinveMaskMeta) {
        node._coinveMaskMeta = {};
    }
    for (let i = 1; i <= MAX_REGIONS; i++) {
        const idx = findMaskInputIndex(node, i);
        if (idx !== -1 && !node._coinveMaskMeta[i]) {
            const src = node.inputs[idx];
            node._coinveMaskMeta[i] = {
                type: src.type || "MASK",
                label: src.label,
                shape: src.shape,
            };
        }
    }
}

function ensureAllMaskInputs(node) {
    ensureMaskInputMeta(node);
    for (let i = 1; i <= MAX_REGIONS; i++) {
        if (findMaskInputIndex(node, i) === -1) {
            const meta = node._coinveMaskMeta[i] || { type: "MASK" };
            const extra = {};
            if (meta.label !== undefined) extra.label = meta.label;
            if (meta.shape !== undefined) extra.shape = meta.shape;
            node.addInput(`mask_${i}`, meta.type, extra);
        }
    }
}

function isMaskConnected(node, index) {
    const idx = findMaskInputIndex(node, index);
    return idx !== -1 && node.inputs[idx].link != null;
}

function isPromptFilled(node, index) {
    const w = findPromptWidget(node, index);
    return !!w && String(w.value ?? "").trim().length > 0;
}

function updateRegionVisibility(node, resize = true) {
    if (node._coinveUpdating || node._coinveConfiguring) return;
    node._coinveUpdating = true;
    try {
        ensureMaskInputMeta(node);

        let highestUsed = 0;
        for (let i = 1; i <= MAX_REGIONS; i++) {
            if (isPromptFilled(node, i) || isMaskConnected(node, i)) {
                highestUsed = i;
            }
        }
        const showCount = Math.min(MAX_REGIONS, Math.max(1, highestUsed + 1));

        // Ensure visible mask_1..mask_showCount exist in order.
        for (let i = 1; i <= showCount; i++) {
            if (findMaskInputIndex(node, i) === -1) {
                const meta = node._coinveMaskMeta[i] || { type: "MASK" };
                const extra = {};
                if (meta.label !== undefined) extra.label = meta.label;
                if (meta.shape !== undefined) extra.shape = meta.shape;
                node.addInput(`mask_${i}`, meta.type, extra);
            }
        }
        // Remove unused trailing mask_i sockets (never remove a linked socket).
        for (let i = MAX_REGIONS; i > showCount; i--) {
            const idx = findMaskInputIndex(node, i);
            if (idx !== -1 && node.inputs[idx].link == null) {
                node.removeInput(idx);
            }
        }

        // Toggle prompt_1..prompt_5 widget visibility.
        for (let i = 1; i <= MAX_REGIONS; i++) {
            setWidgetVisible(findPromptWidget(node, i), i <= showCount);
        }

        if (resize && typeof node.computeSize === "function") {
            const minSize = node.computeSize();
            const width = Math.max(node.size?.[0] || 0, minSize[0]);
            node.setSize([width, minSize[1]]);
        }
        node.setDirtyCanvas?.(true, true);
    } finally {
        node._coinveUpdating = false;
    }
}

function hookPromptWidgets(node) {
    for (let i = 1; i <= MAX_REGIONS; i++) {
        const w = findPromptWidget(node, i);
        if (!w || w._coinveHooked) continue;
        w._coinveHooked = true;

        const origCallback = w.callback;
        w.callback = function (...args) {
            const ret = origCallback ? origCallback.apply(this, args) : undefined;
            updateRegionVisibility(node, true);
            return ret;
        };

        if (w.inputEl) {
            w.inputEl.addEventListener("input", () => {
                updateRegionVisibility(node, true);
            });
        }
    }
}

app.registerExtension({
    name: "CoinVE.EditRegionsDynamic",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "CoinVEEditRegions") return;

        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const ret = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;
            ensureMaskInputMeta(this);
            hookPromptWidgets(this);
            updateRegionVisibility(this, true);
            return ret;
        };

        const origOnConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function (...args) {
            const ret = origOnConnectionsChange ? origOnConnectionsChange.apply(this, args) : undefined;
            updateRegionVisibility(this, true);
            return ret;
        };

        const origConfigure = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info) {
            this._coinveConfiguring = true;
            try {
                // Restore all mask slots before LiteGraph binds saved links by slot index.
                ensureAllMaskInputs(this);
                return origConfigure ? origConfigure.apply(this, arguments) : undefined;
            } finally {
                this._coinveConfiguring = false;
                hookPromptWidgets(this);
                updateRegionVisibility(this, false);
            }
        };
    },
});
