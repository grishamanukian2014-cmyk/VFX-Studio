/* Pure geometry shared by the UI and its regression checks. No model-specific constants. */
(function (root) {
  'use strict';
  function fromFile(width, height, multiple, maxWidth, maxHeight, tolerance = .02) {
    if (![width, height, multiple, maxWidth, maxHeight].every(v => Number.isFinite(v) && v > 0)) return null;
    multiple = Math.max(1, Math.trunc(multiple));
    const scale = Math.min(1, maxWidth/width, maxHeight/height);
    const targetW = width*scale, targetH = height*scale;
    const maxW = Math.floor(maxWidth/multiple)*multiple, maxH = Math.floor(maxHeight/multiple)*multiple;
    const round = (value, limit) => Math.max(multiple, Math.min(limit, Math.round(value/multiple)*multiple));
    const w = round(targetW, maxW), h = round(targetH, maxH);
    const compatible = (cw, ch) => cw >= multiple && ch >= multiple && cw <= maxW && ch <= maxH && Math.abs((width/height)/(cw/ch)-1) <= tolerance;
    if (compatible(w, h)) return {width: w, height: h};
    // Small or unusually narrow clips may need a neighbouring pair to preserve aspect.
    let best = null, score = Infinity;
    for (let cw = multiple; cw <= maxW; cw += multiple) {
      const idealH = cw*height/width;
      for (const ch of [Math.floor(idealH/multiple)*multiple, Math.ceil(idealH/multiple)*multiple]) {
        if (!compatible(cw, ch)) continue;
        const distance = ((cw-targetW)/targetW)**2 + ((ch-targetH)/targetH)**2;
        if (distance < score) { best = {width: cw, height: ch}; score = distance; }
      }
    }
    return best;
  }
  const api = {fromFile};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.VFXSizing = api;
})(typeof window !== 'undefined' ? window : this);
