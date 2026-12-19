// Client side of the docs site: hash routing (#page or #page--heading),
// search, copy buttons, the mobile menu and the "On this page" highlight.
// Wrapped in a block by build-docs.mjs; INDEX is the search index.
const articles = [...document.querySelectorAll('main > article')];
const sideLinks = [...document.querySelectorAll('.side a')];
const body = document.body;
const menu = document.querySelector('.menu');

function setMenu(open) {
  body.classList.toggle('nav-open', open);
  menu.setAttribute('aria-expanded', String(open));
}

function route() {
  const hash = decodeURIComponent(location.hash.slice(1));
  const cut = hash.indexOf('--');
  const pageId = cut === -1 ? hash : hash.slice(0, cut);
  const page = articles.find((a) => a.id === pageId) ?? articles[0];
  for (const a of articles) a.hidden = a !== page;
  for (const l of sideLinks) {
    if (l.dataset.p === page.id) l.setAttribute('aria-current', 'page');
    else l.removeAttribute('aria-current');
  }
  document.title = `${page.dataset.title} · react-native-learnkit`;
  setMenu(false);
  const target = cut === -1 ? null : document.getElementById(hash);
  if (target) target.scrollIntoView();
  else window.scrollTo(0, 0);
  watchToc(page);
}

// "On this page": mark the section currently at the top of the screen.
let tocObserver;
function watchToc(page) {
  tocObserver?.disconnect();
  const links = [...page.querySelectorAll('.toc a')];
  if (!links.length || !('IntersectionObserver' in window)) return;
  const byId = new Map(links.map((l) => [l.getAttribute('href').slice(1), l]));
  tocObserver = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        for (const l of links) l.classList.toggle('on', l === byId.get(e.target.id));
      }
    },
    { rootMargin: '-64px 0px -70% 0px' }
  );
  for (const id of byId.keys()) {
    const h = document.getElementById(id);
    if (h) tocObserver.observe(h);
  }
}

// Search: every word must appear; title hits rank above body hits.
const q = document.getElementById('q');
const results = document.getElementById('results');
// On a narrow screen the box is a magnifier until it's in use (style.css).
const searchBox = q.closest('.search');
let hits = [];
let sel = 0;

function search(text) {
  const words = text.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  const scored = [];
  for (const e of INDEX) {
    const t = e.t.toLowerCase();
    const x = e.x.toLowerCase();
    let score = 0;
    let ok = true;
    for (const w of words) {
      if (t.includes(w)) score += t.startsWith(w) ? 12 : 8;
      else if (x.includes(w)) score += 2;
      else {
        ok = false;
        break;
      }
    }
    if (ok) scored.push({ e, score: score + (e.id === e.p ? 1 : 0) });
  }
  return scored.sort((a, b) => b.score - a.score).slice(0, 8).map((s) => s.e);
}

function snippet(e, words) {
  const x = e.x;
  const lower = x.toLowerCase();
  let at = -1;
  for (const w of words) {
    at = lower.indexOf(w);
    if (at !== -1) break;
  }
  const start = Math.max(0, at - 40);
  return (start > 0 ? '…' : '') + x.slice(start, start + 140) + (x.length > start + 140 ? '…' : '');
}

function renderResults() {
  results.replaceChildren();
  const text = q.value.trim();
  if (!text) {
    results.hidden = true;
    return;
  }
  const words = text.toLowerCase().split(/\s+/).filter(Boolean);
  hits = search(text);
  sel = 0;
  if (!hits.length) {
    const none = document.createElement('div');
    none.className = 'none';
    none.textContent = `No results for “${text}”`;
    results.append(none);
  }
  hits.forEach((e, i) => {
    const a = document.createElement('a');
    a.href = `#${e.id}`;
    a.setAttribute('role', 'option');
    a.setAttribute('aria-selected', String(i === sel));
    const b = document.createElement('b');
    b.textContent = e.t === e.pt ? e.t : `${e.t} — ${e.pt}`;
    const s = document.createElement('small');
    s.textContent = snippet(e, words);
    a.append(b, s);
    results.append(a);
  });
  results.hidden = false;
}

function closeSearch() {
  results.hidden = true;
  q.value = '';
  q.blur();
  searchBox.classList.remove('open');
}

q.addEventListener('focus', () => searchBox.classList.add('open'));
// Kept open while it holds a query, so its results can still be tapped.
q.addEventListener('blur', () => {
  if (!q.value) searchBox.classList.remove('open');
});

q.addEventListener('input', renderResults);
q.addEventListener('keydown', (ev) => {
  const items = [...results.querySelectorAll('a')];
  if (ev.key === 'ArrowDown' || ev.key === 'ArrowUp') {
    if (!items.length) return;
    ev.preventDefault();
    sel = (sel + (ev.key === 'ArrowDown' ? 1 : items.length - 1)) % items.length;
    items.forEach((a, i) => a.setAttribute('aria-selected', String(i === sel)));
    items[sel].scrollIntoView({ block: 'nearest' });
  } else if (ev.key === 'Enter' && items[sel]) {
    ev.preventDefault();
    location.hash = items[sel].getAttribute('href');
    closeSearch();
  } else if (ev.key === 'Escape') {
    closeSearch();
  }
});
results.addEventListener('click', (ev) => {
  if (ev.target.closest('a')) closeSearch();
});
document.addEventListener('click', (ev) => {
  if (!ev.target.closest('.search')) {
    results.hidden = true;
    searchBox.classList.remove('open');
  }
});
document.addEventListener('keydown', (ev) => {
  if (ev.key === '/' && document.activeElement !== q && !ev.target.closest?.('input,textarea')) {
    ev.preventDefault();
    q.focus();
  }
});

// Copy buttons on code blocks.
document.addEventListener('click', async (ev) => {
  const btn = ev.target.closest('.copy');
  if (!btn) return;
  const code = btn.parentElement.querySelector('code').textContent;
  try {
    await navigator.clipboard.writeText(code);
    btn.textContent = 'Copied';
  } catch {
    btn.textContent = 'Select and copy';
  }
  btn.classList.add('done');
  setTimeout(() => {
    btn.textContent = 'Copy';
    btn.classList.remove('done');
  }, 1600);
});

menu.addEventListener('click', () => setMenu(!body.classList.contains('nav-open')));
document.getElementById('main').addEventListener('click', () => setMenu(false));
window.addEventListener('hashchange', route);
route();
