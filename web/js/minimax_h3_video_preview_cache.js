import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

// Keeps the frontend's video preview out of the prompt, so a node that has shown a video stays cached.
//
// The ComfyUI frontend adds a "video-preview" DOM widget to a node the first time the node shows a
// video (a UI output with animated frames). It marks that widget serialize = false, which only keeps
// it out of the saved workflow: the prompt builder skips a widget only when options.serialize is
// false. So every later prompt sends "video-preview": "" for that node, the node's backend cache key
// changes, and the node and everything after it run again. In the MiniMax H3 Director this re-shot
// every SEED HUNT take on the first PICK run. The preview is display only, so leaving it out of the
// prompt changes no result.

const PREVIEW_WIDGET = "video-preview";
const PATCHED = Symbol("minimaxH3VideoPreviewCache");

function keepOutOfPrompt(widget) {
    if (!widget || widget.name !== PREVIEW_WIDGET) return widget;
    widget.serialize = false;
    if (widget.options && typeof widget.options === "object") {
        widget.options.serialize = false;
    } else {
        widget.options = { serialize: false };
    }
    return widget;
}

function patchAddDOMWidget(proto) {
    const original = proto?.addDOMWidget;
    if (typeof original !== "function" || original[PATCHED]) return;
    const patched = function (...args) {
        return keepOutOfPrompt(original.apply(this, args));
    };
    patched[PATCHED] = true;
    proto.addDOMWidget = patched;
}

function stripPreviewInputs(output) {
    if (!output || typeof output !== "object") return;
    for (const node of Object.values(output)) {
        const inputs = node?.inputs;
        if (inputs && Object.prototype.hasOwnProperty.call(inputs, PREVIEW_WIDGET)) {
            delete inputs[PREVIEW_WIDGET];
        }
    }
}

app.registerExtension({
    name: "TeaCache.MiniMaxH3VideoPreviewCache",
    beforeRegisterNodeDef(nodeType) {
        // The widget fix: graphToPrompt (Run, Export API) then skips the preview widget.
        patchAddDOMWidget(nodeType.prototype);
    },
    setup() {
        // The safety net: whatever path created the widget, the queued prompt never carries it.
        const original = api.queuePrompt;
        if (typeof original !== "function" || original[PATCHED]) return;
        const patched = async function (number, data, ...rest) {
            stripPreviewInputs(data?.output);
            return original.call(this, number, data, ...rest);
        };
        patched[PATCHED] = true;
        api.queuePrompt = patched;
    },
});
