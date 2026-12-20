// A complete circle needs no arc special case. pathLength normalises the
// proportions to percentages, including the common one-kind startup state.
export function drawDial(segments, entries, total) {
  segments.replaceChildren();
  let offset = 0;
  for (const { count, color } of entries) {
    if (!total || !count) continue;
    const percent = 100 * count / total;
    const arc = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    for (const [attr, val] of Object.entries({
      cx: 100, cy: 100, r: 79, pathLength: 100, stroke: color,
      'stroke-dasharray': percent + ' 100', 'stroke-dashoffset': -offset,
    })) arc.setAttribute(attr, val);
    segments.append(arc);
    offset += percent;
  }
}
