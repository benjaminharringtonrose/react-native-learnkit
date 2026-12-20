// Builds the documentation site from docs/*.md into one self-contained HTML
// file (build/docs/index.html). Pages are routed on the URL hash (#page or
// #page--heading), so the same file works on GitHub Pages, from disk, or
// embedded anywhere.
//
//   node scripts/build-docs.mjs [outDir]
import { copyFileSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join, posix, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Marked } from 'marked';
import hljs from 'highlight.js/lib/core';
import typescript from 'highlight.js/lib/languages/typescript';
import javascript from 'highlight.js/lib/languages/javascript';
import python from 'highlight.js/lib/languages/python';
import bash from 'highlight.js/lib/languages/bash';
import json from 'highlight.js/lib/languages/json';

hljs.registerLanguage('ts', typescript);
hljs.registerLanguage('tsx', typescript);
hljs.registerLanguage('js', javascript);
hljs.registerLanguage('python', python);
hljs.registerLanguage('sh', bash);
hljs.registerLanguage('json', json);
hljs.registerLanguage('jsonc', json);

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const docsDir = join(root, 'docs');
const outDir = resolve(root, process.argv[2] ?? 'build/docs');
const pkg = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8'));
const repoUrl = 'https://github.com/benjaminharringtonrose/react-native-learnkit';
const siteUrl = pkg.homepage;
// The picture a shared link shows: the README's banner, copied beside the page.
const socialImage = { file: 'social.jpg', source: join(root, '.github', 'hero.jpg'), width: 1774, height: 887 };
const socialUrl = new URL(socialImage.file, siteUrl).href;
// The tab icon: the hero's leaf node, in the title strip's teal.
const favicon =
  'data:image/svg+xml,' +
  encodeURIComponent(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="7" fill="#0c6b5a"/>' +
      '<path d="M16 7 L8 15 M16 7 L24 15 M8 15 V19 M24 15 V19 M8 19 L16 25 M24 19 L16 25" fill="none" stroke="#fff" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>'
  );

// Sidebar order. Each id is a docs/<id>.md file; its hash route is the id with
// "/" as "-" (docs/format/trees.md is #format-trees).
const ORDER = [
  'introduction',
  'installation',
  'quick-start',
  'example-apps',
  'compared-with-onnx',
  'exporting-models',
  'loading-models',
  'predicting',
  'categories-and-missing',
  'async-and-threads',
  'worklets',
  'checking-parity',
  'errors',
  'security',
  'migrating-from-forest',
  'migrating-to-1.0',
  'api-reference',
  'supported-models',
  'versions-and-stability',
  'model-format',
  'troubleshooting',
  'how-it-works',
  'contributing',
  'format/preprocessing',
  'format/decomposition',
  'format/encoders',
  'format/text',
  'format/linear',
  'format/trees',
  'format/svm-mlp',
  'format/boosters',
  'format/neighbors',
  'format/ensembles',
  'format/probabilistic',
];
const route = (file) => file.replace(/\//g, '-');

const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const slug = (s) =>
  s
    .toLowerCase()
    .replace(/<[^>]+>/g, '')
    .replace(/&[a-z]+;|&#\d+;/g, '')
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '');
const plain = (html) =>
  html
    .replace(/<[^>]+>/g, ' ')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&amp;/g, '&')
    .replace(/\s+/g, ' ')
    .trim();

function parseFrontMatter(src, file) {
  const m = /^---\n([\s\S]*?)\n---\n/.exec(src);
  if (!m) throw new Error(`${file}: missing front matter`);
  const meta = {};
  for (const line of m[1].split('\n')) {
    const i = line.indexOf(':');
    if (i > 0) meta[line.slice(0, i).trim()] = line.slice(i + 1).trim();
  }
  return { meta, body: src.slice(m[0].length) };
}

const pages = ORDER.map((path) => {
  const id = route(path);
  const file = `docs/${path}.md`;
  const { meta, body } = parseFrontMatter(readFileSync(join(docsDir, `${path}.md`), 'utf8'), file);
  if (!meta.title || !meta.group) throw new Error(`${file}: front matter needs title and group`);

  const headings = []; // { depth, text, id }
  const seen = new Set();
  const marked = new Marked({
    gfm: true,
    renderer: {
      heading({ tokens, depth }) {
        const inner = this.parser.parseInline(tokens);
        if (depth === 1) return id === 'introduction' ? '' : `<h1>${inner}</h1>\n`;
        let anchor = slug(inner);
        for (let n = 2; seen.has(anchor); n++) anchor = `${slug(inner)}-${n}`;
        seen.add(anchor);
        const full = `${id}--${anchor}`;
        headings.push({ depth, text: plain(inner), id: full });
        return `<h${depth} id="${full}"><a class="hl" href="#${full}">${inner}</a></h${depth}>\n`;
      },
      code({ text, lang }) {
        const language = (lang || '').trim();
        const body = hljs.getLanguage(language)
          ? hljs.highlight(text, { language }).value
          : esc(text);
        return `<div class="code"><button class="copy" type="button">Copy</button><pre><code>${body}</code></pre></div>\n`;
      },
      link({ href, title, tokens }) {
        const inner = this.parser.parseInline(tokens);
        const t = title ? ` title="${esc(title)}"` : '';
        // A link to another page (`predicting.md#one-row`, `../model-format.md#steps`
        // from docs/format/) becomes its hash route (`#predicting--one-row`), so
        // the files also read on GitHub.
        const md = /^([a-z0-9./-]+)\.md(?:#(.+))?$/.exec(href);
        if (md) {
          const to = route(posix.normalize(posix.join(posix.dirname(path), md[1])));
          href = md[2] ? `#${to}--${md[2]}` : `#${to}`;
        }
        else if (href.startsWith('#')) href = `#${id}--${href.slice(1)}`;
        if (href.startsWith('#')) return `<a href="${esc(href)}"${t}>${inner}</a>`;
        return `<a href="${esc(href)}"${t} target="_blank" rel="noopener">${inner}</a>`;
      },
    },
  });
  let html = marked.parse(body);
  html = html.replace(/<table>/g, '<div class="scroll tbl"><table>').replace(/<\/table>/g, '</table></div>');
  return { id, title: meta.title, group: meta.group, html, headings };
});

// --- Check every internal link points at a real page or heading. ----------
const anchors = new Set(pages.flatMap((p) => [p.id, ...p.headings.map((h) => h.id)]));
const broken = [];
for (const p of pages) {
  for (const m of p.html.matchAll(/href="#([^"]*)"/g)) {
    if (!anchors.has(m[1])) broken.push(`${p.id}: #${m[1]}`);
  }
}
if (broken.length) {
  console.error('Broken internal links:\n  ' + broken.join('\n  '));
  process.exit(1);
}

// --- Search index: one entry per page section. -----------------------------
const index = [];
for (const p of pages) {
  const parts = p.html.split(/(?=<h[23] id=")/);
  for (const part of parts) {
    const h = /^<h[23] id="([^"]+)">/.exec(part);
    const heading = h ? p.headings.find((x) => x.id === h[1]) : null;
    const text = plain(part.replace(/<div class="code">[\s\S]*?<\/div>/g, ' ')).slice(0, 600);
    index.push({ p: p.id, id: heading ? heading.id : p.id, t: heading ? heading.text : p.title, pt: p.title, x: text });
  }
}

// --- Hero for the introduction page. ---------------------------------------
// The example app's pipeline with one row going through it.
const hero = `
<section class="hero">
  <div class="hero-text">
    <h1>Your fitted pipelines, running inside your React Native app</h1>
    <p class="lede">Export a fitted scikit-learn model or <code>Pipeline</code> in Python, import the file in your app, and score rows on the device in C++ over JSI. Preprocessing comes along, and the numbers match scikit-learn.</p>
    <div class="cta">
      <a class="btn primary" href="#quick-start">Quick start</a>
      <a class="btn" href="#api-reference">API reference</a>
    </div>
    <div class="code hero-code"><button class="copy" type="button">Copy</button><pre><code>npm install react-native-learnkit</code></pre></div>
  </div>
  <figure class="hero-fig" aria-label="One row through a scikit-learn pipeline">
    <svg viewBox="0 0 520 380" role="img">
      <title>A row with plan "pro", device "ios", tenure 14 and spend missing goes through a ColumnTransformer: a OneHotEncoder for the strings, and a SimpleImputer then StandardScaler for the numbers. The 100-tree random forest gives a churn probability of 0.31.</title>
      <g class="edges">
        <path d="M260 66 L140 118" class="on"/>
        <path d="M260 66 L380 118" class="on"/>
        <path d="M140 156 L140 238" class="on"/>
        <path d="M380 156 L380 182" class="on"/>
        <path d="M380 218 L380 238" class="on"/>
        <path d="M140 274 L260 312" class="on"/>
        <path d="M380 274 L260 312" class="on"/>
      </g>
      <g class="nodes">
        <g class="on"><rect x="110" y="26" width="300" height="40" rx="8"/><text x="260" y="51">{ plan: 'pro', spend: null, … }</text></g>
        <g class="on"><rect x="40" y="118" width="200" height="38" rx="8"/><text x="140" y="142">OneHotEncoder</text></g>
        <g class="on"><rect x="280" y="118" width="200" height="38" rx="8"/><text x="380" y="142">SimpleImputer</text></g>
        <g class="on"><rect x="280" y="182" width="200" height="36" rx="8"/><text x="380" y="205">StandardScaler</text></g>
        <g><rect x="40" y="238" width="200" height="36" rx="18"/><text x="140" y="261">0 0 1 0 · 0 1 0</text></g>
        <g><rect x="280" y="238" width="200" height="36" rx="18"/><text x="380" y="261">-0.62 0.04 1.3</text></g>
        <g class="leaf on"><rect x="140" y="312" width="240" height="38" rx="19"/><text x="260" y="336">RandomForest → p = 0.31</text></g>
      </g>
      <text class="edge-l" x="260" y="110" text-anchor="middle">ColumnTransformer</text>
    </svg>
  </figure>
</section>
<div class="facts">
  <div><b>Identical</b><span>to the scikit-learn <code>predict_proba</code> on 1,000 held-out rows of the example pipeline; ONNX Runtime was off by up to 0.015</span></div>
  <div><b>6.1 µs</b><span>for one row through a <code>ColumnTransformer</code> and a 100-tree forest on a Pixel 7, about 90× faster than onnxruntime-react-native</span></div>
  <div><b>0</b><span>runtime dependencies: the benchmark app's whole native library was 859 KB in v0.8, against ONNX Runtime's 36 MB</span></div>
</div>`;

// --- Assemble. ---------------------------------------------------------------
const groups = [];
for (const p of pages) {
  let g = groups.find((x) => x.name === p.group);
  if (!g) groups.push((g = { name: p.group, pages: [] }));
  g.pages.push(p);
}
const nav = groups
  .map(
    (g) =>
      `<div class="grp"><h2>${esc(g.name)}</h2>${g.pages
        .map((p) => `<a href="#${p.id}" data-p="${p.id}">${esc(p.title)}</a>`)
        .join('')}</div>`
  )
  .join('');

const articles = pages
  .map((p, i) => {
    const prev = pages[i - 1];
    const next = pages[i + 1];
    const toc = p.headings.filter((h) => h.depth === 2);
    return `<article id="${p.id}" data-title="${esc(p.title)}" hidden>
${p.id === 'introduction' ? hero : ''}
<div class="page"><div class="prose">${p.html}
<nav class="pn">${prev ? `<a href="#${prev.id}"><small>Previous</small>${esc(prev.title)}</a>` : '<span></span>'}${
      next ? `<a class="nx" href="#${next.id}"><small>Next</small>${esc(next.title)}</a>` : ''
    }</nav></div>
${toc.length > 1 ? `<aside class="toc"><h2>On this page</h2>${toc.map((h) => `<a href="#${h.id}">${esc(h.text)}</a>`).join('')}</aside>` : ''}
</div></article>`;
  })
  .join('\n');

const css = readFileSync(join(docsDir, 'site', 'style.css'), 'utf8');
const js = readFileSync(join(docsDir, 'site', 'app.js'), 'utf8');

const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>react-native-learnkit docs</title>
<meta name="claude:search" content="Documentation website for react-native-learnkit, a React Native library that runs fitted scikit-learn models and pipelines on the device over JSI. Readers browse guides, an API reference, the model file format, supported models and troubleshooting from a sidebar, with search. Styled like an engineering datasheet with a teal title strip.">
<meta name="description" content="${esc(pkg.description)}">
<link rel="canonical" href="${esc(siteUrl)}">
<meta property="og:type" content="website">
<meta property="og:title" content="react-native-learnkit">
<meta property="og:description" content="${esc(pkg.description)}">
<meta property="og:url" content="${esc(siteUrl)}">
<meta property="og:image" content="${esc(socialUrl)}">
<meta property="og:image:width" content="${socialImage.width}">
<meta property="og:image:height" content="${socialImage.height}">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="${favicon}">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Space+Grotesk:wght@500;600&display=swap">
<style>
${css}
</style>
</head>
<body>
<header class="bar">
  <button class="menu" type="button" aria-label="Menu" aria-expanded="false" aria-controls="side"><span></span></button>
  <a class="brand" href="#introduction">react-native-learnkit <small>v${esc(pkg.version)}</small></a>
  <div class="search">
    <input id="q" type="search" placeholder="Search docs" autocomplete="off" aria-label="Search docs" aria-controls="results">
    <div id="results" role="listbox" hidden></div>
  </div>
  <a class="gh" href="${repoUrl}" target="_blank" rel="noopener">GitHub</a>
</header>
<div class="shell">
  <nav id="side" class="side" aria-label="Documentation">${nav}</nav>
  <main id="main">
${articles}
  </main>
</div>
<footer class="foot">react-native-learnkit ${esc(pkg.version)} · MIT licence · <a href="${repoUrl}" target="_blank" rel="noopener">Source on GitHub</a><br>react-native-learnkit is not officially associated with scikit-learn. scikit-learn is a trademark operated under exclusive trademark licence granted to PROBABL in the US and other countries.</footer>
<script>
{
const INDEX = ${JSON.stringify(index).replace(/</g, '\\u003c')};
${js}
}
</script>
</body>
</html>
`;

mkdirSync(outDir, { recursive: true });
writeFileSync(join(outDir, 'index.html'), html);
writeFileSync(join(outDir, '.nojekyll'), '');
copyFileSync(socialImage.source, join(outDir, socialImage.file));
console.log(
  `docs: ${pages.length} pages, ${index.length} search entries, ${(html.length / 1024).toFixed(0)} KB → ${join(outDir, 'index.html')}`
);
