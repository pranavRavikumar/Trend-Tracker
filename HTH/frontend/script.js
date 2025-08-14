const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const brandInput = $('#brandInput');
const searchBtn = $('#searchBtn');
const loadingSpinner = $('#loadingSpinner');
const searchIcon = $('#searchIcon');
const results = $('#results');
const brandNameEl = $('#brandName');
const analysisMeta = $('#analysisMeta');
const posVal = $('#posVal');
const neuVal = $('#neuVal');
const negVal = $('#negVal');
const sentimentCircle = $('#sentimentCircle');
const keywordsEl = $('#keywords');
const summaryText = $('#summaryText');
const newsList = $('#newsList');
const postsList = $('#postsList');
const notificationEl = $('#notification');
const backBtn = $('#backBtn');
// bar elements
const barPos = document.getElementById('barPos');
const barNeu = document.getElementById('barNeu');
const barNeg = document.getElementById('barNeg');
const barPosVal = document.getElementById('barPosVal');
const barNeuVal = document.getElementById('barNeuVal');
const barNegVal = document.getElementById('barNegVal');

// Live refresh state
let currentBrand = '';
let analyzeRefreshTimer = null;
let trendingRefreshTimer = null;

// Simple router for sections
const sections = {
  home: $('#home'),
  analyze: $('#analyze'),
  trending: $('#trending'),
  about: $('#about'),
};

// Utility: debounce rapid calls
function debounce(fn, delay) {
  let timerId = null;
  return (...args) => {
    clearTimeout(timerId);
    timerId = setTimeout(() => fn(...args), delay);
  };
}

function showSection(id) {
  Object.entries(sections).forEach(([key, el]) => {
    el.style.display = key === id ? (key === 'home' ? 'grid' : 'block') : 'none';
  });
  backBtn.style.display = id !== 'home' ? 'block' : 'none';

  // Manage live refresh timers based on section
  if (analyzeRefreshTimer) { clearInterval(analyzeRefreshTimer); analyzeRefreshTimer = null; }
  if (trendingRefreshTimer) { clearInterval(trendingRefreshTimer); trendingRefreshTimer = null; }

  if (id === 'analyze' && currentBrand) {
    // Backend caches for ~5 minutes; refresh slightly after that window
    analyzeRefreshTimer = setInterval(() => analyze(currentBrand, { silent: true }), 330_000);
  }
  if (id === 'trending') {
    fetchTrending();
    trendingRefreshTimer = setInterval(fetchTrending, 60_000);
  }
}

// Particles background
function initParticles() {
  const canvas = document.getElementById('particles');
  const ctx = canvas.getContext('2d');
  function resize() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
  }
  resize();
  window.addEventListener('resize', resize);
  const particles = new Array(60).fill(0).map(() => ({
    x: Math.random() * canvas.width,
    y: Math.random() * canvas.height,
    r: Math.random() * 2 + 1,
    s: Math.random() * 0.6 + 0.2,
  }));
  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = 'rgba(255,255,255,0.3)';
    particles.forEach(p => {
      p.y -= p.s;
      if (p.y < -10) { p.y = canvas.height + 10; p.x = Math.random() * canvas.width; }
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fill();
    });
    requestAnimationFrame(draw);
  }
  draw();
}

function notify(msg, type = 'success', timeout = 2500) {
  notificationEl.textContent = msg;
  notificationEl.className = `notification ${type} show`;
  setTimeout(() => notificationEl.classList.remove('show'), timeout);
}

function setLoading(isLoading) {
  if (isLoading) {
    searchIcon.style.display = 'none';
    loadingSpinner.style.display = 'inline-block';
    searchBtn.disabled = true;
  } else {
    searchIcon.style.display = 'inline';
    loadingSpinner.style.display = 'none';
    searchBtn.disabled = false;
  }
}

function renderKeywords(keywords) {
  keywordsEl.innerHTML = '';
  (keywords || []).forEach(k => {
    const tag = document.createElement('span');
    tag.className = 'keyword-tag';
    tag.textContent = k;
    keywordsEl.appendChild(tag);
  });
}

function renderNews(articles) {
  newsList.innerHTML = '';
  (articles || []).forEach(a => {
    const li = document.createElement('li');
    li.className = 'news-item';
    li.innerHTML = `<h4>${a.title || ''}</h4><a href="${a.url}" target="_blank" rel="noopener">Read more →</a>`;
    newsList.appendChild(li);
  });
}

function renderPosts(posts) {
  postsList.innerHTML = '';
  (posts || []).forEach(p => {
    const div = document.createElement('div');
    const type = (p.source || '').toLowerCase();
    div.className = `post-item ${type}`;
    const ts = p.timestamp ? new Date(p.timestamp).toLocaleString() : '';
    div.innerHTML = `
      <div class="post-header">
        <span class="post-source">${p.source}</span>
        <a href="${p.url}" target="_blank" rel="noopener">Open</a>
      </div>
      <div class="post-text">${p.text}</div>
      <div style="opacity:.7;font-size:.8rem;margin-top:.4rem;">${ts}</div>
    `;
    postsList.appendChild(div);
  });
}

function updateSentimentCircle(pos, neu) {
  const posAngle = Math.round((pos / 100) * 360);
  const neuAngle = Math.round(((pos + neu) / 100) * 360);
  sentimentCircle.style.setProperty('--positive-angle', `${posAngle}deg`);
  sentimentCircle.style.setProperty('--neutral-angle', `${neuAngle}deg`);
}

function renderSentimentBars(positive, neutral, negative) {
  if (barPos) { barPos.style.width = `${positive}%`; }
  if (barNeu) { barNeu.style.width = `${neutral}%`; }
  if (barNeg) { barNeg.style.width = `${negative}%`; }
  if (barPosVal) { barPosVal.textContent = `${positive}%`; }
  if (barNeuVal) { barNeuVal.textContent = `${neutral}%`; }
  if (barNegVal) { barNegVal.textContent = `${negative}%`; }
}

async function fetchTrending() {
  try {
    const res = await fetch('/api/trending');
    const data = await res.json();
    const grid = document.getElementById('trendingGrid');
    grid.innerHTML = '';
    (data.trending_topics || []).forEach(t => {
      const card = document.createElement('div');
      card.className = 'result-card';
      card.innerHTML = `
        <h3>${t.topic}</h3>
        <div style="display:flex;justify-content:space-between;">
          <div><div style="opacity:.8;font-size:.85rem;">Mentions</div><div style="font-weight:700;">${t.mentions}</div></div>
          <div><div style="opacity:.8;font-size:.85rem;">Sentiment</div><div style="font-weight:700;">${t.sentiment}</div></div>
          <div><div style="opacity:.8;font-size:.85rem;">Score</div><div style="font-weight:700;">${t.score ?? '-'}</div></div>
        </div>`;
      // Make cards clickable to analyze that topic as a brand
      card.style.cursor = 'pointer';
      card.addEventListener('click', () => {
        showSection('analyze');
        brandInput.value = t.topic;
        analyze(t.topic);
      });
      grid.appendChild(card);
    });
  } catch (e) {
    // ignore for now
  }
}

async function analyze(brand, options = {}) {
  if (!brand) return;
  const { silent = false } = options;
  if (!silent) setLoading(true);
  try {
    const res = await fetch('/api/sentiment', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ brand })
    });
    const data = await res.json();
    if (!res.ok || data.status !== 'success') {
      throw new Error(data.error || 'Failed to analyze');
    }
    results.style.display = 'block';
    currentBrand = data.brand || brand;
    brandNameEl.textContent = data.brand;
    analysisMeta.textContent = `${data.total_mentions} mentions • Avg score ${data.average_sentiment_score}`;
    const { positive, neutral, negative } = data.sentiment_breakdown || { positive: 0, neutral: 0, negative: 0 };
    posVal.textContent = `${positive}%`;
    neuVal.textContent = `${neutral}%`;
    negVal.textContent = `${negative}%`;
    sentimentCircle.dataset.score = `${positive - negative}`;
    updateSentimentCircle(positive, neutral);
    renderSentimentBars(positive, neutral, negative);
    renderKeywords(data.trending_keywords || []);
    summaryText.textContent = data.summary || '';
    renderNews(data.news || []);
    renderPosts(data.posts || []);
    if (!silent) notify('Analysis complete', 'success');
  } catch (e) {
    if (!silent) notify(e.message || 'Something went wrong', 'error');
  } finally {
    if (!silent) setLoading(false);
  }
}

function bindEvents() {
  $('#startBtn').addEventListener('click', () => { showSection('analyze'); brandInput.focus(); });
  backBtn.addEventListener('click', () => showSection('home'));
  $('#nav-home').addEventListener('click', (e) => { e.preventDefault(); showSection('home'); });
  $('#nav-analyze').addEventListener('click', (e) => { e.preventDefault(); showSection('analyze'); });
  $('#nav-trending').addEventListener('click', async (e) => { e.preventDefault(); showSection('trending'); await fetchTrending(); });
  $('#nav-about').addEventListener('click', (e) => { e.preventDefault(); showSection('about'); });

  searchBtn.addEventListener('click', () => analyze(brandInput.value.trim()));
  brandInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') analyze(brandInput.value.trim()); });
  $$('.action-card').forEach(c => c.addEventListener('click', () => { brandInput.value = c.dataset.brand; analyze(c.dataset.brand); }));

  // Dynamic analyze: as the user types, update after a short pause
  const debouncedAnalyze = debounce(() => {
    const value = brandInput.value.trim();
    if (!value) { results.style.display = 'none'; currentBrand = ''; return; }
    if (value && value !== currentBrand) {
      analyze(value, { silent: true });
    }
  }, 700);
  brandInput.addEventListener('input', debouncedAnalyze);
}

document.addEventListener('DOMContentLoaded', () => {
  initParticles();
  bindEvents();
});


