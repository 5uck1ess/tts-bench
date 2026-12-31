/* Pareto frontier chart for the homepage. pareto.py inlines this file into index.html.
   The top half is pure (no DOM) so scoring/tests/test_pareto.py can run it under node. */
(function (root) {
  'use strict';

  function dominates(q, p) {
    return q.naq >= p.naq && q.wer <= p.wer && (q.naq > p.naq || q.wer < p.wer);
  }

  /* Models no other model beats on both axes, best NAQ first. */
  function frontier(points) {
    return points.filter(function (p) {
      return !points.some(function (q) { return dominates(q, p); });
    }).sort(function (a, b) { return b.naq - a.naq || a.wer - b.wer; });
  }

  function inFocus(p, focus) { return p.naq >= focus.naq && p.wer <= focus.wer; }

  // Keep closely spaced frontier markers distinct without moving their data coordinates.
  // Hit testing uses the original centers and the full pointer/touch tolerance.
  function frontierRadius(dot, tops) {
    var r = dot.r;
    tops.forEach(function (other) {
      if (dot !== other) {
        var distance = Math.hypot(dot.x - other.x, dot.y - other.y);
        r = Math.min(r, Math.max(3.5, (distance - 1) / 2.25));
      }
    });
    return r;
  }

  function overlap(a, b, pad) {
    var w = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x) + pad;
    var h = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y) + pad;
    return w > 0 && h > 0 ? w * h : 0;
  }

  function cross(a, b, c, d) {  // do segments ab and cd intersect?
    function s(p, q, r) { return (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x); }
    return s(a, b, c) * s(a, b, d) < 0 && s(c, d, a) * s(c, d, b) < 0;
  }

  /* The point of a label box nearest its dot: where the leader line ends. */
  function anchor(box, p) {
    return {x: Math.max(box.x, Math.min(p.x, box.x + box.w)),
            y: Math.max(box.y, Math.min(p.y, box.y + box.h))};
  }

  /* Place one box per item ({x, y, w, h, r}) so labels do not cover each other. Cheap local
     search: score a ring of positions per label, then revisit each label a few times. */
  function placeLabels(items, dots, bounds, blocks, line = []) {
    var placed = items.map(function () { return null; });
    function cost(i, box) {
      var it = items[i], c = 0, end = anchor(box, it);
      var out = Math.max(0, bounds.x - box.x) + Math.max(0, box.x + box.w - bounds.x - bounds.w) +
        Math.max(0, bounds.y - box.y) + Math.max(0, box.y + box.h - bounds.y - bounds.h);
      if (out > 0) c += 1e6 + out * 1e3;
      blocks.forEach(function (b) { if (overlap(box, b, 2)) c += 1e5; });
      // Frontier segments slope up to the right. A segment through a label
      // crosses its opposite diagonal unless an endpoint is inside (checked below).
      var tl = {x: box.x - 3, y: box.y - 3};
      var br = {x: box.x + box.w + 3, y: box.y + box.h + 3};
      for (var k = 1; k < line.length; k++) {
        if (cross(line[k - 1], line[k], tl, br)) c += 1200;
      }
      placed.forEach(function (o, j) {
        if (!o || j === i) return;
        var area = overlap(box, o, 5);
        if (area) c += 1e5 + area * 100;
        if (cross(it, end, items[j], anchor(o, items[j]))) c += 3e3;
        if (overlap({x: Math.min(it.x, end.x), y: Math.min(it.y, end.y),
                     w: Math.abs(it.x - end.x), h: Math.abs(it.y - end.y)}, o, 0)) c += 400;
      });
      dots.forEach(function (d) {
        var area = overlap(box, {x: d.x - d.r, y: d.y - d.r, w: 2 * d.r, h: 2 * d.r}, 2);
        if (area) c += (d.front ? 4e3 : 120) + area * (d.front ? 20 : 1.2);
      });
      var dist = Math.hypot(end.x - it.x, end.y - it.y) - it.r;
      return c + Math.max(0, dist) * 5 + (box.x + box.w / 2 > it.x ? 6 : 0);
    }
    function best(i) {
      var it = items[i], bestBox = null, bestCost = Infinity;
      for (var gap = 5; gap <= 185; gap += gap < 40 ? 7 : 16) {
        for (var a = 0; a < 24; a++) {
          var t = a * Math.PI / 12, ux = Math.cos(t), uy = Math.sin(t), d = it.r + gap;
          var box = {w: it.w, h: it.h,
                     x: it.x + ux * d - it.w / 2 + ux * it.w / 2,
                     y: it.y + uy * d - it.h / 2 + uy * it.h / 2};
          var c = cost(i, box);
          if (c < bestCost) { bestCost = c; bestBox = box; }
        }
      }
      return bestBox;
    }
    // The result depends on who picks first, so try several orders and keep the cheapest.
    var n = items.length, winner = placed, lowest = Infinity;
    var down = items.map(function (_, i) { return i; }), orders = [down, down.slice().reverse()];
    for (var k = 1; k < Math.min(n, 7); k++) orders.push(down.slice(k).concat(down.slice(0, k)));
    orders.forEach(function (order) {
      placed = items.map(function () { return null; });
      for (var pass = 0; pass < 4; pass++) {
        order.forEach(function (i) { placed[i] = null; placed[i] = best(i); });
      }
      var total = placed.reduce(function (sum, box, i) { return sum + cost(i, box); }, 0);
      if (total < lowest) { lowest = total; winner = placed; }
    });
    return winner;
  }

  var api = {frontier: frontier, dominates: dominates, inFocus: inFocus,
             placeLabels: placeLabels, overlap: overlap, frontierRadius: frontierRadius};
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; return; }

  // ---------------------------------------------------------------- browser
  var host = document.getElementById('pareto');
  var dataEl = document.getElementById('pareto-data');
  if (!host || !dataEl) return;
  var DATA = JSON.parse(dataEl.textContent), ALL = DATA.points, FOCUS = DATA.focus;
  var plot = host.querySelector('.pf-plot'), tip = host.querySelector('.pf-tip');
  var detail = host.querySelector('.pf-detail'), list = host.querySelector('.pf-list');
  var note = host.querySelector('.pf-note'), find = host.querySelector('.pf-find');
  var NS = 'http://www.w3.org/2000/svg';
  var state = {source: 'both', view: 'focus', id: null};
  var hits = [], svg = null, hoverId = null;
  var ctx = document.createElement('canvas').getContext('2d');

  function el(name, attrs, parent, text) {
    var n = document.createElementNS(NS, name);
    Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    if (text != null) n.textContent = text;
    if (parent) parent.appendChild(n);
    return n;
  }
  function h(tag, cls, text, parent) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    if (parent) parent.appendChild(n);
    return n;
  }
  function pct(v) { return v.toFixed(2) + '%'; }
  function pool() {
    return ALL.filter(function (p) { return state.source === 'both' || p.src === state.source; });
  }
  function byId(id) { return ALL.find(function (p) { return p.id === id; }); }

  function width(t) { return ctx.measureText(t).width; }
  /* Split a name that is too wide at the space that leaves the two lines most even. */
  function wrap(name, max) {
    if (width(name) <= max) return [name];
    var best = [name], w = Infinity;
    name.split(' ').forEach(function (_, i, parts) {
      if (!i) return;
      var two = [parts.slice(0, i).join(' '), parts.slice(i).join(' ')];
      var size = Math.max(width(two[0]), width(two[1]));
      if (size < w) { w = size; best = two; }
    });
    return best;
  }

  function mark(parent, p, x, y, r, cls) {
    var g = el('g', {'class': 'pf-dot ' + p.src + ' ' + cls, transform: 'translate(' + x + ',' + y + ')'}, parent);
    if (p.src === 'hosted') {
      var d = r * 1.25;
      el('path', {d: 'M0 ' + -d + 'L' + d + ' 0L0 ' + d + 'L' + -d + ' 0Z'}, g);
    } else el('circle', {r: r}, g);
    return g;
  }

  function scales(W, H, m, pts) {
    var x0, x1, y0, y1, xt, yt, f = function (v) { return v; };
    if (state.view === 'focus') {
      var wers = pts.map(function (p) { return p.wer; }), naqs = pts.map(function (p) { return p.naq; });
      x0 = W < 600 ? 0 : Math.max(0, Math.floor(Math.min.apply(null, wers.concat(FOCUS.wer - 1)) - 0.5));
      x1 = FOCUS.wer + 0.2;
      y0 = FOCUS.naq - 1.5;
      y1 = Math.min(100, Math.max.apply(null, naqs.concat(FOCUS.naq + 5)) + 4);
      xt = []; for (var i = Math.ceil(x0); i <= x1; i++) xt.push(i);
      yt = []; for (var j = Math.ceil(y0 / 5) * 5; j <= y1; j += 5) yt.push(j);
    } else {
      f = Math.sqrt;  // a linear axis would squash every good model into the first few pixels
      x0 = 0; x1 = Math.max.apply(null, pts.map(function (p) { return p.wer; }).concat(10)) * 1.08;
      y0 = 0; y1 = 100;
      xt = [0, 1, 2, 5, 10, 20, 40, 60, 80, 100].filter(function (v) { return v <= x1; });
      yt = [0, 20, 40, 60, 80, 100];
    }
    return {
      x: function (v) { return m.l + (f(v) - f(x0)) / (f(x1) - f(x0)) * (W - m.l - m.r); },
      y: function (v) { return H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b); },
      xt: xt, yt: yt
    };
  }

  function render() {
    var W = Math.max(280, Math.round(plot.clientWidth)), small = W < 600;
    var H = small ? 540 : Math.round(Math.max(480, Math.min(620, W * 0.58)));
    var m = {l: small ? 34 : 46, r: small ? 12 : 20, t: 34, b: 50};
    var pts = pool(), front = frontier(pts), onFront = new Set(front.map(function (p) { return p.id; }));
    var shown = state.view === 'focus' ? pts.filter(function (p) { return inFocus(p, FOCUS); }) : pts;
    var s = scales(W, H, m, shown), right = W - m.r, bottom = H - m.b;
    var rBase = small ? 5.5 : 7, rFront = small ? 8 : 10.5, font = small ? 12.5 : 15;

    if (svg) svg.remove();
    svg = el('svg', {width: W, height: H, viewBox: '0 0 ' + W + ' ' + H, role: 'group',
                     'aria-label': 'Naturalness against word error rate. Upper left is better.'});
    plot.insertBefore(svg, tip);
    var defs = el('defs', {}, svg);
    var grad = el('linearGradient', {id: 'pf-good', x1: 0, y1: 0, x2: 0.6, y2: 0.75}, defs);
    el('stop', {offset: 0, 'class': 'pf-g0'}, grad);
    el('stop', {offset: 1, 'class': 'pf-g1'}, grad);
    el('rect', {x: m.l, y: m.t, width: right - m.l, height: bottom - m.t, fill: 'url(#pf-good)'}, svg);

    var axes = el('g', {'class': 'pf-axis'}, svg);
    s.yt.forEach(function (v) {
      el('line', {x1: m.l, x2: right, y1: s.y(v), y2: s.y(v)}, axes);
      el('text', {x: m.l - 8, y: s.y(v) + 4, 'text-anchor': 'end'}, axes, v);
    });
    s.xt.forEach(function (v) {
      el('line', {x1: s.x(v), x2: s.x(v), y1: m.t, y2: bottom}, axes);
      el('text', {x: s.x(v), y: bottom + 18, 'text-anchor': 'middle'}, axes, v + '%');
    });
    el('text', {x: small ? 2 : 6, y: 17, 'class': 'pf-title'}, svg, '↑ Naturalness (NAQ), higher is better');
    el('text', {x: small ? 2 : m.l, y: H - 8, 'class': 'pf-title'}, svg,
       '← Word error rate, lower is better' + (state.view === 'all' && !small ? ' (square-root scale)' : ''));

    var better = {x: m.l + 8, y: m.t + 8, w: small ? 74 : 86, h: 26};
    var b = el('g', {'class': 'pf-better'}, svg);
    el('rect', {x: better.x, y: better.y, width: better.w, height: better.h, rx: 13}, b);
    el('text', {x: better.x + better.w / 2, y: better.y + 18, 'text-anchor': 'middle'}, b, '↖ Better');

    var dots = shown.map(function (p) {
      var f = onFront.has(p.id);
      return {p: p, x: s.x(p.wer), y: s.y(p.naq), r: f ? rFront : rBase, front: f};
    });
    hits = dots;
    var tops = dots.filter(function (d) { return d.front; })
      .sort(function (a, c) { return c.p.naq - a.p.naq; });
    tops.forEach(function (d) { d.r = frontierRadius(d, tops); });
    // Stop at the first and last visible frontier models.
    if (tops.length > 1) {
      var points = tops.map(function (d) { return d.x + ',' + d.y; }).join(' ');
      el('polyline', {points: points, 'class': 'pf-line'}, svg);
    }
    var layer = el('g', {}, svg);
    dots.filter(function (d) { return !d.front; }).forEach(function (d) {
      mark(layer, d.p, d.x, d.y, d.r, '');
    });

    ctx.font = '650 ' + font + 'px system-ui, "Segoe UI", sans-serif';
    var items = tops.map(function (d) {
      var text = wrap(d.p.name, small ? 105 : Infinity);
      return {x: d.x, y: d.y, r: d.r, text: text, h: text.length * (font + 2) + 5,
              w: Math.ceil(Math.max.apply(null, text.map(width))) + 8};
    });
    var boxes = placeLabels(items, dots, {x: m.l + 2, y: m.t + 2, w: right - m.l - 2, h: bottom - m.t - 4}, [better], tops);
    var labels = el('g', {'class': 'pf-labels'}, svg);
    boxes.forEach(function (box, i) {
      var end = anchor(box, items[i]);
      if (items[i].r < rFront || Math.hypot(end.x - items[i].x, end.y - items[i].y) > items[i].r + 9)
        el('line', {x1: items[i].x, y1: items[i].y, x2: end.x, y2: end.y, 'class': tops[i].p.src}, labels);
    });
    var topLayer = el('g', {}, svg);
    tops.forEach(function (d) {
      var g = mark(topLayer, d.p, d.x, d.y, d.r, 'front');
      g.setAttribute('tabindex', '0');
      g.setAttribute('role', 'button');
      g.setAttribute('aria-label', d.p.name + ', on the frontier: NAQ ' + d.p.naq.toFixed(1) +
        ', word error rate ' + pct(d.p.wer));
      g.addEventListener('keydown', function (e) {
        if (e.key !== 'Enter' && e.key !== ' ') return;
        e.preventDefault();
        select(d.p.id);
        var again = svg.querySelector('[data-id="' + CSS.escape(d.p.id) + '"]');
        if (again) again.focus();
      });
      g.dataset.id = d.p.id;
    });
    var names = el('g', {'class': 'pf-names'}, svg);
    boxes.forEach(function (box, i) {
      items[i].text.forEach(function (t, k) {
        el('text', {x: box.x + box.w / 2, y: box.y + font + 1 + k * (font + 2), 'text-anchor': 'middle',
                    'data-label-id': tops[i].p.id, style: 'font-size:' + font + 'px'}, names, t);
      });
    });

    var sel = dots.find(function (d) { return d.p.id === state.id; });
    if (sel) {
      var g = mark(svg, sel.p, sel.x, sel.y, sel.r, sel.front ? 'front selected' : 'selected');
      el('circle', {r: sel.r + 7, 'class': 'pf-ring'}, g);
    }
    el('g', {'class': 'pf-hover'}, svg);
    renderNote(pts, shown, front);
    renderList(front);
  }

  function renderNote(pts, shown, front) {
    note.replaceChildren();
    if (state.view === 'focus') {
      var out = front.filter(function (p) { return !inFocus(p, FOCUS); });
      note.append('Zoomed in on NAQ ' + FOCUS.naq + '+ and word error rate up to ' + FOCUS.wer +
        '%: ' + shown.length + ' of ' + pts.length + ' models. ');
      if (out.length) note.append('Also on the frontier but outside this view: ' + out.map(function (p) {
        return p.name + ' (NAQ ' + p.naq.toFixed(1) + ', ' + pct(p.wer) + ')';
      }).join('; ') + '. ');
      if (shown.length < pts.length) {
        var b = h('button', 'pf-link', 'Show all ' + pts.length, note);
        b.type = 'button';
        b.addEventListener('click', function () { set('view', 'all'); });
      }
    } else {
      note.append('All ' + pts.length + ' scored models, outliers included. The horizontal axis uses a square-root scale.');
    }
  }

  function renderList(front) {
    list.replaceChildren();
    front.forEach(function (p) {
      var li = h('li', '', null, list), b = h('button', p.id === state.id ? 'active' : '', null, li);
      b.type = 'button';
      h('i', 'key ' + p.src, null, b);
      h('span', 'pf-n', p.name, b);
      h('span', 'pf-v', p.naq.toFixed(1), b);
      h('span', 'pf-v', pct(p.wer), b);
      b.addEventListener('click', function () { select(p.id); });
    });
  }

  function fact(parent, k, v) {
    if (!v) return;
    h('dt', '', k, parent);
    h('dd', '', v, parent);
  }

  function renderDetail() {
    var p = byId(state.id);
    detail.replaceChildren();
    if (!p) {
      h('h2', '', 'Compare default voices', h('div', 'pf-d-head', null, detail));
      h('p', '', 'Select a point or a name below to hear a sample and see its scores.', detail);
      h('p', 'muted', 'The dashed line shows trade-offs between predicted naturalness and word errors. It leaves out speed, price and cloning.', detail);
      return;
    }
    var head = h('div', 'pf-d-head', null, detail);
    h('i', 'key ' + p.src, null, head);
    h('h2', '', p.name, head);
    var pts = pool(), beat = frontier(pts.filter(function (q) { return dominates(q, p); }))[0];
    h('p', 'pf-status' + (beat ? '' : ' on'), beat ? 'Outperformed by ' + beat.name
      : 'On the Pareto frontier', detail);
    var big = h('div', 'pf-big', null, detail);
    [[p.naq.toFixed(1), 'NAQ'], [pct(p.wer), 'Word errors'],
     [p.utmos == null ? '—' : p.utmos.toFixed(2), 'UTMOS']].forEach(function (x) {
      var d = h('div', '', null, big);
      h('b', '', x[0], d); h('span', '', x[1], d);
    });
    var dl = h('dl', '', null, detail);
    fact(dl, 'Type', p.src === 'hosted' ? 'Hosted API' : 'Runs locally');
    fact(dl, 'Model id', p.model);
    fact(dl, 'Size', p.size);
    fact(dl, 'License', p.license);
    fact(dl, 'Price', p.price);
    fact(dl, 'Check', p.health);
    if (p.clip) {
      var a = h('audio', '', null, detail);
      a.controls = true; a.preload = 'none'; a.src = p.clip;
      a.setAttribute('aria-label', 'Sample from ' + p.name);
    }
    var links = h('p', 'pf-links', null, detail);
    var l = h('a', '', 'All clips', links); l.href = p.listen;
    if (p.url) { var u = h('a', '', 'Model page ↗', links); u.href = p.url; u.target = '_blank'; u.rel = 'noopener'; }
  }

  function press() {
    ['source', 'view'].forEach(function (key) {
      root.pickOne(host.querySelectorAll('[data-' + key + ']'),
                   host.querySelector('[data-' + key + '="' + state[key] + '"]'));
    });
  }
  function set(key, value) {
    state[key] = value;
    var p = byId(state.id);
    if (p && ((state.source !== 'both' && p.src !== state.source) ||
              (state.view === 'focus' && !inFocus(p, FOCUS)))) state.id = null;
    hover(null);
    press(); renderDetail(); render();
  }
  function select(id) {
    state.id = id;
    if (!inFocus(byId(id), FOCUS)) state.view = 'all';
    hover(null); press(); renderDetail(); render();
  }

  function nearest(e) {
    // A label can be much easier to tap than a point in a dense cluster.
    var id = e.target.getAttribute('data-label-id');
    if (id) return hits.find(function (d) { return d.p.id === id; });
    var r = svg.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    var best = null, dist = e.pointerType === 'touch' ? 30 : 20;
    hits.forEach(function (d) {
      var q = Math.hypot(d.x - x, d.y - y) - (d.front ? 3 : 0);
      if (q < dist) { dist = q; best = d; }
    });
    return best;
  }
  function hover(d) {
    var id = d ? d.p.id : null;
    if (id === hoverId) return;
    hoverId = id;
    var layer = svg && svg.querySelector('.pf-hover');
    if (layer) layer.replaceChildren();
    tip.hidden = !d;
    plot.style.cursor = d ? 'pointer' : '';
    if (!d) return;
    if (layer) mark(layer, d.p, d.x, d.y, d.r + 2, 'front');
    tip.replaceChildren();
    h('b', '', d.p.name, tip);
    h('span', '', 'NAQ ' + d.p.naq.toFixed(1) + ' · ' + pct(d.p.wer) + ' word errors', tip);
    h('span', '', d.p.src === 'hosted' ? 'Hosted API' : 'Local', tip);
    var w = tip.offsetWidth, th = tip.offsetHeight;
    tip.style.left = Math.max(0, Math.min(plot.clientWidth - w, d.x - w / 2)) + 'px';
    tip.style.top = (d.y - th - 18 < 0 ? d.y + 18 : d.y - th - 18) + 'px';
  }

  plot.addEventListener('pointermove', function (e) { if (e.pointerType !== 'touch') hover(nearest(e)); });
  plot.addEventListener('pointerleave', function () { hover(null); });
  plot.addEventListener('click', function (e) { var d = nearest(e); if (d) select(d.p.id); });
  ['source', 'view'].forEach(function (key) {
    host.querySelectorAll('[data-' + key + ']').forEach(function (b) {
      b.addEventListener('click', function () { set(key, b.dataset[key]); });
    });
  });
  find.addEventListener('change', function () {
    var q = find.value.trim().toLowerCase();
    if (!q) return;
    var p = ALL.find(function (x) { return x.name.toLowerCase() === q; }) ||
      ALL.find(function (x) { return x.name.toLowerCase().indexOf(q) >= 0; });
    find.setCustomValidity(p ? '' : 'No scored model with that name');
    if (!p) { find.reportValidity(); return; }
    if (state.source !== 'both' && p.src !== state.source) state.source = 'both';
    if (!inFocus(p, FOCUS)) state.view = 'all';
    state.id = p.id;
    find.value = '';
    set('view', state.view);
  });
  find.addEventListener('input', function () { find.setCustomValidity(''); });

  host.classList.add('ready');
  set('source', 'both');
  var lastW = plot.clientWidth;
  new ResizeObserver(function () {
    if (plot.clientWidth !== lastW) { lastW = plot.clientWidth; render(); }
  }).observe(plot);
})(this);
