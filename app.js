(function () {
  'use strict';
  var DATA = window.QA_DATA;
  var ITEMS = DATA.items;
  var PAGE_SIZE = 25;
  var STORE = 'devopsqa.v1';
  var TYPE_LABEL = { C: 'Conceptual', T: 'Troubleshooting', S: 'Case study' };

  var state = { domain: '', section: '', type: '', status: 'all', query: '', page: 1, expandAll: false };
  var saved = { bm: {}, ms: {}, theme: '' };
  var open = {};

  try {
    var raw = JSON.parse(localStorage.getItem(STORE) || '{}');
    saved.bm = raw.bm || {}; saved.ms = raw.ms || {}; saved.theme = raw.theme || '';
  } catch (e) { /* ignore corrupt storage */ }

  function persist() {
    try { localStorage.setItem(STORE, JSON.stringify(saved)); } catch (e) { /* storage unavailable */ }
  }

  // search index
  ITEMS.forEach(function (it) {
    var a = it.a, parts = [it.q, a.s];
    (a.d || []).forEach(function (x) { parts.push(x); });
    (a.p || []).forEach(function (x) { parts.push(x[0], x[1]); });
    it.blob = parts.join(' \n ').toLowerCase();
  });

  var $ = function (id) { return document.getElementById(id); };
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }

  // ---------- theme ----------
  function applyTheme(t) {
    if (!t) t = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    document.documentElement.setAttribute('data-theme', t);
  }
  applyTheme(saved.theme);
  $('themeBtn').addEventListener('click', function () {
    var cur = document.documentElement.getAttribute('data-theme');
    saved.theme = cur === 'dark' ? 'light' : 'dark';
    applyTheme(saved.theme); persist();
  });

  // ---------- filtering ----------
  function terms() {
    return state.query.toLowerCase().split(/\s+/).filter(Boolean);
  }
  function filtered() {
    var ts = terms();
    return ITEMS.filter(function (it) {
      if (state.domain && it.d !== state.domain) return false;
      if (state.section && it.s !== state.section) return false;
      if (state.type && it.t !== state.type) return false;
      if (state.status === 'mastered' && !saved.ms[it.id]) return false;
      if (state.status === 'todo' && saved.ms[it.id]) return false;
      if (state.status === 'bookmarked' && !saved.bm[it.id]) return false;
      for (var i = 0; i < ts.length; i++) if (it.blob.indexOf(ts[i]) < 0) return false;
      return true;
    });
  }

  // ---------- rendering ----------
  function highlight(parent, text, ts) {
    if (!ts.length) { parent.appendChild(document.createTextNode(text)); return; }
    var esc = ts.map(function (t) { return t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); });
    var re = new RegExp('(' + esc.join('|') + ')', 'ig');
    text.split(re).forEach(function (seg, i) {
      if (i % 2 === 1) parent.appendChild(el('mark', null, seg));
      else if (seg) parent.appendChild(document.createTextNode(seg));
    });
  }

  function renderAnswer(it, ts) {
    var a = it.a, box = el('div', 'answer');
    var s = el('p', 'summary'); highlight(s, a.s, ts); box.appendChild(s);
    if (a.d && a.d.length) {
      box.appendChild(el('h4', null, 'Details'));
      var ul = el('ul');
      a.d.forEach(function (x) { var li = el('li'); highlight(li, x, ts); ul.appendChild(li); });
      box.appendChild(ul);
    }
    if (a.p && a.p.length) {
      box.appendChild(el('h4', null, 'Troubleshooting steps'));
      var ol = el('ol');
      a.p.forEach(function (x) {
        var li = el('li');
        var t = el('span', 'step-title'); highlight(t, x[0], ts);
        li.appendChild(t); li.appendChild(document.createTextNode(': '));
        highlight(li, x[1], ts);
        ol.appendChild(li);
      });
      box.appendChild(ol);
    }
    return box;
  }

  function renderCard(it, ts) {
    var card = el('article', 'card' + (saved.ms[it.id] ? ' mastered' : ''));
    var head = el('div', 'q-head');
    var main = el('div', 'q-main');
    main.setAttribute('role', 'button'); main.tabIndex = 0;
    var meta = el('div', 'q-meta');
    meta.appendChild(el('span', null, '#' + it.id));
    meta.appendChild(el('span', 'badge', domainLabel(it.d)));
    meta.appendChild(el('span', null, it.s));
    meta.appendChild(el('span', 'badge t-' + it.t, TYPE_LABEL[it.t]));
    main.appendChild(meta);
    var q = el('div', 'q-text'); highlight(q, it.q, ts); main.appendChild(q);

    var acts = el('div', 'q-actions');
    var star = el('button', 'act' + (saved.bm[it.id] ? ' on-star' : ''), saved.bm[it.id] ? '\u2605' : '\u2606');
    star.title = 'Bookmark'; star.setAttribute('aria-label', 'Bookmark');
    var ok = el('button', 'act' + (saved.ms[it.id] ? ' on-ok' : ''), '\u2713');
    ok.title = 'Mark as mastered'; ok.setAttribute('aria-label', 'Mark as mastered');
    acts.appendChild(star); acts.appendChild(ok);
    head.appendChild(main); head.appendChild(acts);
    card.appendChild(head);

    var ansEl = null;
    function sync() {
      var show = state.expandAll || open[it.id];
      if (show && !ansEl) { ansEl = renderAnswer(it, ts); card.appendChild(ansEl); }
      if (!show && ansEl) { card.removeChild(ansEl); ansEl = null; }
    }
    function toggle() {
      if (state.expandAll) return;
      open[it.id] = !open[it.id]; sync();
    }
    main.addEventListener('click', toggle);
    main.addEventListener('keydown', function (e) {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); }
    });
    star.addEventListener('click', function () {
      if (saved.bm[it.id]) delete saved.bm[it.id]; else saved.bm[it.id] = 1;
      persist(); star.className = 'act' + (saved.bm[it.id] ? ' on-star' : '');
      star.textContent = saved.bm[it.id] ? '\u2605' : '\u2606';
      if (state.status === 'bookmarked') render();
    });
    ok.addEventListener('click', function () {
      if (saved.ms[it.id]) delete saved.ms[it.id]; else saved.ms[it.id] = 1;
      persist();
      card.className = 'card' + (saved.ms[it.id] ? ' mastered' : '');
      ok.className = 'act' + (saved.ms[it.id] ? ' on-ok' : '');
      renderNav(); renderStats();
      if (state.status === 'mastered' || state.status === 'todo') render();
    });
    sync();
    return card;
  }

  function domainLabel(key) {
    for (var i = 0; i < DATA.domains.length; i++) if (DATA.domains[i].key === key) return DATA.domains[i].label;
    return key;
  }

  function render() {
    var list = filtered();
    var pages = Math.max(1, Math.ceil(list.length / PAGE_SIZE));
    if (state.page > pages) state.page = pages;
    if (state.page < 1) state.page = 1;
    var start = (state.page - 1) * PAGE_SIZE;
    var slice = list.slice(start, start + PAGE_SIZE);
    var ts = terms();

    var box = $('list'); box.textContent = '';
    if (!slice.length) box.appendChild(el('div', 'empty', 'No questions match the current filters.'));
    slice.forEach(function (it) { box.appendChild(renderCard(it, ts)); });

    $('resultInfo').textContent = list.length + ' question' + (list.length === 1 ? '' : 's') +
      (list.length ? ' (showing ' + (start + 1) + '-' + (start + slice.length) + ')' : '');
    renderPager(pages);
    $('expandBtn').textContent = state.expandAll ? 'Collapse all' : 'Expand all';
    document.querySelectorAll('#typeChips .chip').forEach(function (c) {
      c.classList.toggle('active', c.getAttribute('data-type') === state.type);
    });
  }

  function renderPager(pages) {
    var p = $('pager'); p.textContent = '';
    if (pages <= 1) return;
    function btn(label, page, cur, dis) {
      var b = el('button', 'btn' + (cur ? ' cur' : ''), label);
      b.disabled = !!dis;
      b.addEventListener('click', function () { state.page = page; render(); window.scrollTo(0, 0); });
      p.appendChild(b);
    }
    btn('Prev', state.page - 1, false, state.page === 1);
    var show = {};
    [1, pages, state.page - 1, state.page, state.page + 1, state.page - 2, state.page + 2].forEach(function (n) {
      if (n >= 1 && n <= pages) show[n] = 1;
    });
    var last = 0;
    Object.keys(show).map(Number).sort(function (a, b) { return a - b; }).forEach(function (n) {
      if (n - last > 1) p.appendChild(el('span', null, '\u2026'));
      btn(String(n), n, n === state.page, false); last = n;
    });
    btn('Next', state.page + 1, false, state.page === pages);
  }

  function renderStats() {
    var done = Object.keys(saved.ms).length, bm = Object.keys(saved.bm).length;
    $('topStats').textContent = done + ' / ' + ITEMS.length + ' mastered \u00b7 ' + bm + ' bookmarked';
  }

  // ---------- navigation ----------
  var counts = {};
  ITEMS.forEach(function (it) {
    var d = counts[it.d] = counts[it.d] || { total: 0, sec: {} };
    d.total++; d.sec[it.s] = (d.sec[it.s] || 0) + 1;
  });

  function masteredIn(domain, section) {
    var n = 0;
    ITEMS.forEach(function (it) {
      if (it.d === domain && (!section || it.s === section) && saved.ms[it.id]) n++;
    });
    return n;
  }

  function navButton(label, count, active, pct, onClick, extra) {
    var b = el('button', 'nav-item' + (active ? ' active' : '') + (extra ? ' ' + extra : ''));
    var row = el('div', 'nav-row');
    row.appendChild(el('span', null, label));
    row.appendChild(el('span', 'nav-count', String(count)));
    b.appendChild(row);
    if (pct != null) {
      var bar = el('div', 'bar'), fill = el('span');
      fill.style.width = pct + '%'; bar.appendChild(fill); b.appendChild(bar);
    }
    b.addEventListener('click', onClick);
    return b;
  }

  function select(domain, section) {
    state.domain = domain; state.section = section; state.page = 1;
    renderNav(); render();
    $('sidebar').classList.remove('open');
    window.scrollTo(0, 0);
  }

  function renderNav() {
    var nav = $('sidebar'); var scroll = nav.scrollTop; nav.textContent = '';
    nav.appendChild(navButton('All topics', ITEMS.length, !state.domain, Math.round(100 * Object.keys(saved.ms).length / ITEMS.length),
      function () { select('', ''); }));
    DATA.domains.forEach(function (d) {
      var c = counts[d.key]; if (!c) return;
      var pct = Math.round(100 * masteredIn(d.key) / c.total);
      nav.appendChild(navButton(d.label, c.total, state.domain === d.key && !state.section, pct,
        function () { select(d.key, ''); }));
      if (state.domain === d.key) {
        var sub = el('div', 'sub-list');
        d.sections.forEach(function (s) {
          sub.appendChild(navButton(s, c.sec[s], state.section === s, null, function () { select(d.key, s); }));
        });
        nav.appendChild(sub);
      }
    });
    nav.scrollTop = scroll;
  }

  // ---------- controls ----------
  (function initChips() {
    var box = $('typeChips');
    [['', 'All'], ['C', 'Conceptual'], ['T', 'Troubleshooting'], ['S', 'Case study']].forEach(function (t) {
      var c = el('button', 'chip', t[1]); c.setAttribute('data-type', t[0]);
      c.addEventListener('click', function () { state.type = t[0]; state.page = 1; render(); });
      box.appendChild(c);
    });
  })();

  var timer;
  $('search').addEventListener('input', function (e) {
    clearTimeout(timer);
    var v = e.target.value;
    timer = setTimeout(function () { state.query = v; state.page = 1; render(); }, 180);
  });
  $('statusSel').addEventListener('change', function (e) { state.status = e.target.value; state.page = 1; render(); });
  $('expandBtn').addEventListener('click', function () { state.expandAll = !state.expandAll; render(); });
  $('resetBtn').addEventListener('click', function () {
    state.domain = ''; state.section = ''; state.type = ''; state.status = 'all'; state.query = ''; state.page = 1;
    $('search').value = ''; $('statusSel').value = 'all';
    renderNav(); render();
  });
  $('menuBtn').addEventListener('click', function () { $('sidebar').classList.toggle('open'); });
  document.addEventListener('keydown', function (e) {
    var tag = (e.target.tagName || '').toLowerCase();
    if (e.key === '/' && tag !== 'input' && tag !== 'select') { e.preventDefault(); $('search').focus(); }
    else if (e.key === 'Escape' && tag === 'input') { e.target.blur(); }
  });

  $('exportBtn').addEventListener('click', function () {
    var blob = new Blob([JSON.stringify({ bm: saved.bm, ms: saved.ms }, null, 2)], { type: 'application/json' });
    var a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = 'devops-qa-progress.json';
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
  });
  $('importFile').addEventListener('change', function (e) {
    var f = e.target.files[0]; if (!f) return;
    var r = new FileReader();
    r.onload = function () {
      try {
        var o = JSON.parse(r.result);
        saved.bm = o.bm && typeof o.bm === 'object' ? o.bm : {};
        saved.ms = o.ms && typeof o.ms === 'object' ? o.ms : {};
        persist(); renderNav(); renderStats(); render();
      } catch (err) { alert('Invalid progress file.'); }
    };
    r.readAsText(f); e.target.value = '';
  });
  $('clearBtn').addEventListener('click', function () {
    if (!confirm('Clear all bookmarks and mastered marks?')) return;
    saved.bm = {}; saved.ms = {}; persist(); renderNav(); renderStats(); render();
  });

  renderNav(); renderStats(); render();
})();
