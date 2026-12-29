// Hand-measured eye geometry in source-image pixels (492x740).
// "open" = visible eyeball region between the lids, listed clockwise starting at the outer/left corner.
export const EYES = [
  {
    name: 'L',
    open: [[103,214],[112,207],[122,202],[135,199],[150,198],[165,198.5],[180,200],[193,204],[205,210],[215,217],[224,226],[231,234],[236,239],
           [228,241.5],[215,243],[200,243.5],[185,243.5],[170,243],[155,242],[140,239.5],[127,234],[116,226],[108,219]],
    iris: { cx: 152.5, cy: 216, rx: 27.5, ry: 27.5 },
    pupil: 7,
  },
  {
    name: 'R',
    open: [[351,226],[358,217],[368,210],[381,206],[396,205],[410,206],[424,209],[436,214],[445,220],[451,226.5],[455,232],
           [448,237.5],[438,242],[424,245],[408,247],[392,247.5],[377,246],[365,242],[356,236]],
    iris: { cx: 385, cy: 223, rx: 25, ry: 26 },
    pupil: 6.5,
  },
];
// Outline of the face where the blurred lashes of the far eye hang over the backdrop and hide
// it: [x, y] from top to bottom. To the right of it there is only backdrop and lashes.
export const FAR_EYE_OUTLINE = [[463.5,203],[463,206],[460.5,212],[457,218],[454,224],[453.5,230],[452.5,236],[452,242],[452,248],[452,254],[452.5,260],[453.5,268],[454.5,274]];
// The strap and the shoulder are far out of focus: inside this polygon their edge against the
// backdrop is a blur some 25 px wide. Its left side follows the (sharp) edge of the chin.
export const DEFOCUS_ZONE = [[369,596],[492,596],[492,672],[333,672],[336,660],[342,650],[348,640],[353,630],[358,620],[361,614],[364,606]];
// closed Catmull-Rom -> cubic bezier SVG path
export function smoothPath(pts, ox = 0, oy = 0, s = 1) {
  const n = pts.length; const P = (i) => pts[(i + n) % n];
  let d = `M ${(P(0)[0]-ox)*s} ${(P(0)[1]-oy)*s}`;
  for (let i = 0; i < n; i++) {
    const p0 = P(i - 1), p1 = P(i), p2 = P(i + 1), p3 = P(i + 2);
    const c1 = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6];
    const c2 = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6];
    d += ` C ${(c1[0]-ox)*s} ${(c1[1]-oy)*s}, ${(c2[0]-ox)*s} ${(c2[1]-oy)*s}, ${(p2[0]-ox)*s} ${(p2[1]-oy)*s}`;
  }
  return d + ' Z';
}
