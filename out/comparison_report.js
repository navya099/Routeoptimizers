(() => {
  const tip = document.getElementById('tip');
  const show = (e, text) => {
    tip.textContent = text;
    tip.hidden = false;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + 'px';
    tip.style.top = Math.max(e.clientY - tip.offsetHeight - 10, 8) + 'px';
  };
  document.querySelectorAll('[data-tip]').forEach(el => {
    el.addEventListener('pointermove', e => { e.stopPropagation(); show(e, el.dataset.tip); });
    el.addEventListener('pointerleave', () => { tip.hidden = true; });
  });
  const parse = text => text.split(' ').map(p => p.split(',').map(Number));
  const at = (points, s) => {
    const i = Math.max(1, points.findIndex(p => p[0] >= s));
    const [a, b] = [points[i - 1], points[i]];
    return a[1] + (b[1] - a[1]) * (s - a[0]) / Math.max(b[0] - a[0], 1e-9);
  };
  document.querySelectorAll('.profile').forEach(svg => {
    const d = svg.dataset, ground = parse(d.ground), design = parse(d.design);
    const cross = svg.querySelector('.cross');
    svg.addEventListener('pointermove', e => {
      const x = (e.clientX - svg.getBoundingClientRect().left) * svg.viewBox.baseVal.width / svg.clientWidth;
      const s = (x - d.left) / d.width * d.length;
      if (s < 0 || s > d.length) { cross.setAttribute('visibility', 'hidden'); tip.hidden = true; return; }
      cross.setAttribute('x1', x); cross.setAttribute('x2', x); cross.setAttribute('visibility', 'visible');
      const z = at(design, s), g = at(ground, s);
      show(e, `${(s / 1000).toFixed(2)} km\n계획고 ${z.toFixed(1)} m\n지반 ${g.toFixed(1)} m (${(z - g).toFixed(1)} m)`);
    });
    svg.addEventListener('pointerleave', () => { cross.setAttribute('visibility', 'hidden'); tip.hidden = true; });
  });
})();
