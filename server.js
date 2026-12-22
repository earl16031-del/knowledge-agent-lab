/**
 * Knowledge-Agent-Lab · v1.0（第 2 轮 Step 2：透视版生产级 RAG 引擎）
 * 零第三方依赖纯 Node.js（Node 18+/24+ 原生运行）
 *
 * 【完整生产级 RAG 链路（全透明可透视）】
 * 1. 文档解析：支持 .md/.txt 直接解析 + .pdf 经 Gemini 多模态 VLM 还原表格与标题
 * 2. 可调切片（Chunking）：按语义段落切分，支持自定义 chunkSize 与 chunkOverlap
 * 3. 真实向量化（Embedding）：调用 Gemini gemini-embedding-001 (768维) 持久化至 data/vector_store.json
 * 4. 混合检索（Hybrid Search）：余弦向量相似度 + 中文 Bi-gram BM25 关键词 + RRF 倒数排名融合
 * 5. LLM 精排（Rerank）：可选调用 DeepSeek 对粗排候选逐条打分重排
 * 6. 防幻觉溯源生成：优先 DeepSeek（自动容灾降级 Gemini），强制逐句标注 [1][2] 出处、无依据则拒答
 */

const http = require('http');
const fs = require('fs');
const path = require('path');
const agent = require('./agent');
const evalEngine = require('./eval');

const ENV_PATH = path.join(__dirname, '.env');
const PUBLIC_INDEX = path.join(__dirname, 'public', 'index.html');
const DATA_DIR = path.join(__dirname, 'data');
const STORE_PATH = path.join(__dirname, 'data', 'vector_store.json');
const SAMPLE_DIR = path.join(__dirname, 'sample_docs');

function isValidKey(val) {
  return Boolean(val && !val.startsWith('your_') && val.length > 8);
}

// 1. 热读取 .env
function readEnvConfig() {
  const cfg = {
    DEEPSEEK_API_KEY: process.env.DEEPSEEK_API_KEY || '',
    DEEPSEEK_MODEL: process.env.DEEPSEEK_MODEL || 'deepseek-chat',
    DEEPSEEK_BASE_URL: process.env.DEEPSEEK_BASE_URL || 'https://api.deepseek.com',
    GEMINI_API_KEY: process.env.GEMINI_API_KEY || '',
    GEMINI_EMBED_MODEL: process.env.GEMINI_EMBED_MODEL || 'gemini-embedding-001',
    GEMINI_PRIMARY_MODEL: process.env.GEMINI_PRIMARY_MODEL || 'gemini-3.5-flash',
    GEMINI_FALLBACK_MODEL: process.env.GEMINI_FALLBACK_MODEL || 'gemini-3.5-flash-lite',
    GEMINI_BASE_URL: process.env.GEMINI_BASE_URL || 'https://generativelanguage.googleapis.com',
    PORT: process.env.PORT || '3001'
  };

  if (fs.existsSync(ENV_PATH)) {
    const raw = fs.readFileSync(ENV_PATH, 'utf8');
    for (const line of raw.split(/\r?\n/)) {
      const t = line.trim();
      if (!t || t.startsWith('#')) continue;
      const eq = t.indexOf('=');
      if (eq === -1) continue;
      const k = t.slice(0, eq).trim();
      let v = t.slice(eq + 1).trim();
      if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) v = v.slice(1, -1);
      cfg[k] = v;
    }
  }

  return {
    ...cfg,
    PORT: Number(cfg.PORT) || 3001,
    hasDeepSeek: isValidKey(cfg.DEEPSEEK_API_KEY),
    hasGemini: isValidKey(cfg.GEMINI_API_KEY)
  };
}

// 2. 本地透明向量数据库（data/vector_store.json）
function loadStore() {
  if (!fs.existsSync(DATA_DIR)) fs.mkdirSync(DATA_DIR, { recursive: true });
  if (!fs.existsSync(STORE_PATH)) return { docs: [], chunks: [] };
  try {
    return JSON.parse(fs.readFileSync(STORE_PATH, 'utf8'));
  } catch (_) {
    return { docs: [], chunks: [] };
  }
}

function saveStore(store) {
  if (!fs.existsSync(DATA_DIR)) fs.mkdirSync(DATA_DIR, { recursive: true });
  fs.writeFileSync(STORE_PATH, JSON.stringify(store, null, 2), 'utf8');
}

// 3. 语义段落优先的可调切片器（Chunking Engine）
function chunkText(text, chunkSize = 380, chunkOverlap = 60) {
  const clean = String(text || '').replace(/\r\n/g, '\n').trim();
  if (!clean) return [];
  const size = Math.max(80, Math.min(2000, Number(chunkSize) || 380));
  const overlap = Math.max(0, Math.min(Math.floor(size * 0.5), Number(chunkOverlap) || 60));

  const paragraphs = clean.split(/\n{2,}/).map(p => p.trim()).filter(Boolean);
  const chunks = [];
  let current = '';

  const flush = (str) => {
    const s = str.trim();
    if (s) chunks.push(s);
  };

  for (const para of paragraphs) {
    if (para.length > size) {
      if (current) {
        flush(current);
        current = '';
      }
      // 长段落按句号/换行平滑滑窗切分
      let start = 0;
      while (start < para.length) {
        let end = Math.min(para.length, start + size);
        if (end < para.length) {
          const cut = para.lastIndexOf('。', end);
          if (cut > start + size * 0.55) end = cut + 1;
        }
        flush(para.slice(start, end));
        if (end >= para.length) break;
        start = Math.max(start + 1, end - overlap);
      }
    } else if ((current.length + para.length + 2) <= size) {
      current = current ? `${current}\n\n${para}` : para;
    } else {
      if (current) flush(current);
      const tail = overlap > 0 && current.length > overlap ? current.slice(-overlap) : '';
      current = tail ? `${tail}\n${para}` : para;
      if (current.length > size * 1.25) current = para;
    }
  }
  if (current) flush(current);
  return chunks;
}

// 4. 中英文兼容分词器（英文/数字/型号完整保留 + 中文 Uni-gram/Bi-gram，精准命中专有名词）
function tokenizeForBM25(text) {
  const s = String(text || '').toLowerCase();
  const tokens = [];
  // 提取英文单词、带连字符型号（如 AT-508V, ERR-503）、数字百分比
  const alnumMatches = s.match(/[a-z0-9]+(?:[-_.][a-z0-9]+)*%?/g) || [];
  for (const m of alnumMatches) {
    if (m.length >= 1) tokens.push(m);
  }
  // 提取连续汉字，做单字 + 双字切分
  const zhRuns = s.match(/[\u4e00-\u9fa5]+/g) || [];
  for (const run of zhRuns) {
    for (let i = 0; i < run.length; i++) {
      tokens.push(run[i]);
      if (i + 1 < run.length) tokens.push(run.slice(i, i + 2));
    }
  }
  return tokens;
}

// 5. 原生 BM25 关键词检索打分
function scoreBM25(query, chunks) {
  const qTokens = tokenizeForBM25(query);
  if (!qTokens.length || !chunks.length) return chunks.map(() => 0);

  const docTokenLists = chunks.map(c => tokenizeForBM25(c.text));
  const avgLen = docTokenLists.reduce((s, l) => s + l.length, 0) / chunks.length || 1;
  const N = chunks.length;
  const k1 = 1.5;
  const b = 0.75;

  // 文档频率 DF
  const df = new Map();
  const uniqueQ = [...new Set(qTokens)];
  for (const qt of uniqueQ) {
    let count = 0;
    for (const dTokens of docTokenLists) {
      if (dTokens.includes(qt)) count++;
    }
    df.set(qt, count);
  }

  return docTokenLists.map(dTokens => {
    const dl = dTokens.length || 1;
    const tfMap = new Map();
    for (const t of dTokens) tfMap.set(t, (tfMap.get(t) || 0) + 1);

    let score = 0;
    for (const qt of uniqueQ) {
      const tf = tfMap.get(qt) || 0;
      if (!tf) continue;
      const n = df.get(qt) || 0;
      const idf = Math.log((N - n + 0.5) / (n + 0.5) + 1);
      // 型号/英文缩写/长词给额外精确加权
      const boost = /^[a-z0-9]/.test(qt) && qt.length >= 3 ? 2.2 : (qt.length === 2 ? 1.4 : 0.6);
      score += boost * idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (dl / avgLen))));
    }
    return Number(score.toFixed(4));
  });
}

function cosineSim(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length || !a.length) return 0;
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom ? Number((dot / denom).toFixed(4)) : 0;
}

// 6. Gemini 真实向量化（gemini-embedding-001，768维）
async function embedTextsGemini(cfg, texts, taskType = 'RETRIEVAL_DOCUMENT') {
  if (!cfg.hasGemini) return null;
  const base = cfg.GEMINI_BASE_URL.replace(/\/$/, '');
  const model = cfg.GEMINI_EMBED_MODEL || 'gemini-embedding-001';
  const vectors = [];

  // 分批每次最多 20 条，避免超时或超包
  const batchSize = 20;
  for (let i = 0; i < texts.length; i += batchSize) {
    const slice = texts.slice(i, i + batchSize);
    const url = `${base}/v1beta/models/${encodeURIComponent(model)}:batchEmbedContents?key=${encodeURIComponent(cfg.GEMINI_API_KEY)}`;
    const requests = slice.map(t => ({
      model: `models/${model}`,
      content: { parts: [{ text: t }] },
      taskType,
      outputDimensionality: 768
    }));

    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ requests })
    });
    if (!res.ok) {
      const err = await res.text();
      throw new Error(`Gemini Embedding 错误 (${res.status}): ${err.slice(0, 220)}`);
    }
    const data = await res.json();
    for (const emb of (data.embeddings || [])) {
      vectors.push(emb.values || []);
    }
  }
  return vectors;
}

async function embedQueryGemini(cfg, query) {
  const vecs = await embedTextsGemini(cfg, [query], 'RETRIEVAL_QUERY');
  return vecs && vecs[0] ? vecs[0] : null;
}

// 7. Gemini 多模态解析 PDF（还原复杂表格与标题层级）
async function parsePdfWithGemini(cfg, base64Data, filename) {
  if (!cfg.hasGemini) throw new Error('解析 PDF 需要配置 GEMINI_API_KEY（多模态 VLM 通道）');
  const models = [cfg.GEMINI_PRIMARY_MODEL, cfg.GEMINI_FALLBACK_MODEL].filter(Boolean);
  const base = cfg.GEMINI_BASE_URL.replace(/\/$/, '');
  let lastErr = null;

  for (const model of models) {
    try {
      const url = `${base}/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(cfg.GEMINI_API_KEY)}`;
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          contents: [{
            role: 'user',
            parts: [
              { text: `请把这份 PDF 文档（${filename}）完整、精准地转换为干净的 Markdown 文本。要求：保留所有标题层级、关键数据、专有名词和条款；如果包含表格，请准确还原为 Markdown 表格；不要遗漏或总结删减原文事实。` },
              { inline_data: { mime_type: 'application/pdf', data: base64Data } }
            ]
          }],
          generationConfig: { temperature: 0.1 }
        })
      });
      if (!res.ok) throw new Error(`Gemini PDF 解析失败 (${res.status}): ${(await res.text()).slice(0, 180)}`);
      const json = await res.json();
      const text = json?.candidates?.[0]?.content?.parts?.map(p => p.text || '').join('') || '';
      if (text.trim()) return text.trim();
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr || new Error('PDF 解析未返回文本');
}

// 8. 混合检索（Hybrid Search = 向量余弦 + BM25 + RRF 融合）+ 可选 LLM Rerank 精排
async function retrieveChunks(cfg, store, query, opts) {
  const mode = ['hybrid', 'vector', 'bm25'].includes(opts.mode) ? opts.mode : 'hybrid';
  const topK = Math.max(1, Math.min(8, Number(opts.topK) || 3));
  const useRerank = Boolean(opts.useRerank);
  const t0 = Date.now();

  if (!store.chunks.length) {
    return { results: [], meta: { mode, topK, useRerank, retrieveMs: 0, vectorActive: false, note: '知识库为空' } };
  }

  // BM25 得分
  const bm25Scores = scoreBM25(query, store.chunks);

  // 向量得分
  let vectorScores = store.chunks.map(() => 0);
  let vectorActive = false;
  let vectorWarning = '';
  const hasStoredVectors = store.chunks.some(c => Array.isArray(c.vector) && c.vector.length > 0);

  if ((mode === 'hybrid' || mode === 'vector') && hasStoredVectors && cfg.hasGemini) {
    try {
      const qVec = await embedQueryGemini(cfg, query);
      if (qVec) {
        vectorScores = store.chunks.map(c => cosineSim(qVec, c.vector));
        vectorActive = true;
      }
    } catch (e) {
      vectorWarning = `向量检索临时降级为 BM25（原因：${e.message}）`;
    }
  } else if ((mode === 'hybrid' || mode === 'vector') && !hasStoredVectors) {
    vectorWarning = '当前知识库文档暂无向量（请配置 GEMINI_API_KEY 后重新向量化入库），已自动使用 BM25 检索';
  }

  // 计算两路排名
  const indices = store.chunks.map((_, i) => i);
  const vecRankMap = new Map();
  [...indices].sort((a, b) => vectorScores[b] - vectorScores[a]).forEach((idx, r) => vecRankMap.set(idx, r + 1));

  const bm25RankMap = new Map();
  [...indices].sort((a, b) => bm25Scores[b] - bm25Scores[a]).forEach((idx, r) => bm25RankMap.set(idx, r + 1));

  // RRF 融合或单路打分
  const kRrf = 60;
  let scored = store.chunks.map((c, i) => {
    const vScore = vectorScores[i];
    const bScore = bm25Scores[i];
    const vRank = vecRankMap.get(i);
    const bRank = bm25RankMap.get(i);

    let coarseScore = 0;
    if (mode === 'bm25' || !vectorActive) {
      coarseScore = bScore;
    } else if (mode === 'vector') {
      coarseScore = vScore;
    } else {
      // Hybrid RRF：仅给 BM25 > 0 的块计入 BM25 排名，防止无关键词匹配块干扰
      const rrfVec = 1 / (kRrf + vRank);
      const rrfBm25 = bScore > 0 ? (1 / (kRrf + bRank)) : 0;
      coarseScore = Number((rrfVec + rrfBm25).toFixed(5));
    }

    return {
      id: c.id,
      docId: c.docId,
      docName: c.docName,
      chunkIndex: c.index,
      text: c.text,
      vectorScore: vScore,
      bm25Score: bScore,
      vectorRank: vectorActive ? vRank : null,
      bm25Rank: bScore > 0 ? bRank : null,
      coarseScore
    };
  });

  scored.sort((a, b) => b.coarseScore - a.coarseScore);
  scored.forEach((item, idx) => { item.coarseRank = idx + 1; });

  // 粗排候选池（若开 Rerank，取前 max(topK*3, 8) 条做精排）
  const candidateCount = useRerank ? Math.min(scored.length, Math.max(topK * 3, 8)) : Math.min(scored.length, topK);
  let candidates = scored.slice(0, candidateCount);
  let rerankMs = 0;
  let rerankApplied = false;

  if (useRerank && candidates.length > 1 && (cfg.hasDeepSeek || cfg.hasGemini)) {
    const rt0 = Date.now();
    try {
      const reranked = await llmRerank(cfg, query, candidates);
      if (reranked && reranked.length) {
        candidates = reranked;
        rerankApplied = true;
      }
    } catch (e) {
      vectorWarning = (vectorWarning ? vectorWarning + '；' : '') + `Rerank 降级跳过（${e.message}）`;
    }
    rerankMs = Date.now() - rt0;
  }

  const finalResults = candidates.slice(0, topK).map((item, idx) => ({
    ...item,
    finalRank: idx + 1
  }));

  return {
    results: finalResults,
    meta: {
      mode,
      effectiveMode: (mode !== 'bm25' && !vectorActive) ? 'bm25 (自动降级)' : mode,
      topK,
      useRerank,
      rerankApplied,
      vectorActive,
      vectorWarning,
      totalChunksSearched: store.chunks.length,
      retrieveMs: Date.now() - t0,
      rerankMs
    }
  };
}

// 9. LLM Rerank 精排（用 DeepSeek 优先，精准读懂跨段落相关性并给出 0~10 分和理由）
async function llmRerank(cfg, query, candidates) {
  const listPrompt = candidates.map((c, idx) =>
    `[候选 ${idx}] 来源:${c.docName}\n${c.text.slice(0, 420)}`
  ).join('\n\n');

  const sys = `你是专业的 RAG Rerank 精排引擎。请根据用户问题，评估每个候选片段包含“直接答案或关键证据”的相关程度（0~10分，10分为精准命中答案，0分为完全无关）。
严格只输出合法 JSON：
{"scores": [{"idx": 0, "score": 9.5, "reason": "简短15字内打分理由"}]}`;

  const userMsg = `用户问题：${query}\n\n候选片段列表：\n${listPrompt}`;

  let rawText = '';
  if (cfg.hasDeepSeek) {
    const url = `${cfg.DEEPSEEK_BASE_URL.replace(/\/$/, '')}/chat/completions`;
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${cfg.DEEPSEEK_API_KEY}` },
      body: JSON.stringify({
        model: cfg.DEEPSEEK_MODEL,
        temperature: 0,
        response_format: { type: 'json_object' },
        messages: [{ role: 'system', content: sys }, { role: 'user', content: userMsg }]
      })
    });
    if (!res.ok) throw new Error(`DeepSeek Rerank HTTP ${res.status}`);
    const j = await res.json();
    rawText = j?.choices?.[0]?.message?.content || '';
  } else if (cfg.hasGemini) {
    const url = `${cfg.GEMINI_BASE_URL.replace(/\/$/, '')}/v1beta/models/${encodeURIComponent(cfg.GEMINI_PRIMARY_MODEL)}:generateContent?key=${encodeURIComponent(cfg.GEMINI_API_KEY)}`;
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        system_instruction: { parts: [{ text: sys }] },
        contents: [{ role: 'user', parts: [{ text: userMsg }] }],
        generationConfig: { temperature: 0, responseMimeType: 'application/json' }
      })
    });
    if (!res.ok) throw new Error(`Gemini Rerank HTTP ${res.status}`);
    const j = await res.json();
    rawText = j?.candidates?.[0]?.content?.parts?.map(p => p.text || '').join('') || '';
  }

  let cleaned = rawText.trim();
  if (cleaned.startsWith('```')) cleaned = cleaned.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '');
  const parsed = JSON.parse(cleaned);
  const scoreMap = new Map();
  for (const s of (parsed.scores || [])) scoreMap.set(Number(s.idx), s);

  return candidates.map((c, idx) => {
    const hit = scoreMap.get(idx);
    return {
      ...c,
      rerankScore: hit ? Number(hit.score) : 0,
      rerankReason: hit ? String(hit.reason || '') : ''
    };
  }).sort((a, b) => b.rerankScore - a.rerankScore);
}

// 10. 流式防幻觉溯源问答（DeepSeek 优先 + Gemini 容灾降级）
function sendSSE(res, event, data) {
  res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
}

function estimateCostCNY(provider, model, inputTokens, outputTokens) {
  if (provider === 'deepseek') return Number(((inputTokens / 1e6) * 2 + (outputTokens / 1e6) * 8).toFixed(5));
  const isLite = String(model || '').includes('lite');
  const usd = (inputTokens / 1e6) * (isLite ? 0.075 : 0.15) + (outputTokens / 1e6) * (isLite ? 0.3 : 0.6);
  return Number((usd * 7.25).toFixed(5));
}

async function streamRAGAnswer(cfg, query, retrieved, temperature, strictGrounding, res) {
  const contextText = retrieved.length
    ? retrieved.map((r, i) => `【片段 [${i + 1}]｜来源：${r.docName} #块${r.chunkIndex + 1}】\n${r.text}`).join('\n\n')
    : '（知识库未检索到任何文档片段）';

  const systemPrompt = strictGrounding
    ? `你是一个严谨的企业级 RAG 知识库问答助手。请严格遵循以下防幻觉铁律：
1. **只能**基于下方提供的【知识库片段】回答问题，严禁编造文档里没有的数字、人名、型号或承诺。
2. 每当你引用某条事实或数据时，必须在句末标注对应来源编号，例如 [1] 或 [1][2]。
3. 如果【知识库片段】中没有包含回答该问题所需的依据，请直接明确回复：「当前私有知识库中未提及该信息，为避免产生幻觉，我不做臆测。」
4. 回答结构清晰、重点突出，优先用简洁要点呈现。

【知识库片段】
${contextText}`
    : `你是一个知识库助手。请优先参考下方【知识库片段】并标注 [1][2] 出处，如片段不足可补充你的通用知识并明确区分。\n\n【知识库片段】\n${contextText}`;

  const candidates = [];
  if (cfg.hasDeepSeek) candidates.push({ provider: 'deepseek', model: cfg.DEEPSEEK_MODEL });
  if (cfg.hasGemini) {
    candidates.push({ provider: 'gemini', model: cfg.GEMINI_PRIMARY_MODEL });
    if (cfg.GEMINI_FALLBACK_MODEL && cfg.GEMINI_FALLBACK_MODEL !== cfg.GEMINI_PRIMARY_MODEL) {
      candidates.push({ provider: 'gemini', model: cfg.GEMINI_FALLBACK_MODEL });
    }
  }

  if (!candidates.length) {
    sendSSE(res, 'error', { message: '请在 D:\\Knowledge-Agent-Lab\\.env 中至少填入 DEEPSEEK_API_KEY 或 GEMINI_API_KEY 后重试！' });
    return;
  }

  let lastErr = null;
  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    const t0 = Date.now();
    try {
      let response, extractFn;
      if (c.provider === 'deepseek') {
        response = await fetch(`${cfg.DEEPSEEK_BASE_URL.replace(/\/$/, '')}/chat/completions`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${cfg.DEEPSEEK_API_KEY}` },
          body: JSON.stringify({
            model: c.model,
            temperature: Number(temperature),
            stream: true,
            stream_options: { include_usage: true },
            messages: [{ role: 'system', content: systemPrompt }, { role: 'user', content: query }]
          })
        });
        if (!response.ok) throw new Error(`DeepSeek (${response.status}): ${(await response.text()).slice(0, 180)}`);
        extractFn = j => ({
          text: j?.choices?.[0]?.delta?.content || '',
          usage: j?.usage ? { inputTokens: j.usage.prompt_tokens || 0, outputTokens: j.usage.completion_tokens || 0 } : null
        });
      } else {
        const url = `${cfg.GEMINI_BASE_URL.replace(/\/$/, '')}/v1beta/models/${encodeURIComponent(c.model)}:streamGenerateContent?alt=sse&key=${encodeURIComponent(cfg.GEMINI_API_KEY)}`;
        response = await fetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            system_instruction: { parts: [{ text: systemPrompt }] },
            contents: [{ role: 'user', parts: [{ text: query }] }],
            generationConfig: { temperature: Number(temperature) }
          })
        });
        if (!response.ok) throw new Error(`Gemini ${c.model} (${response.status}): ${(await response.text()).slice(0, 180)}`);
        extractFn = j => ({
          text: j?.candidates?.[0]?.content?.parts?.map(p => p.text || '').join('') || '',
          usage: j?.usageMetadata ? { inputTokens: j.usageMetadata.promptTokenCount || 0, outputTokens: j.usageMetadata.candidatesTokenCount || 0 } : null
        });
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buf = '', fullText = '', ttftMs = null, usage = null;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split(/\r?\n/);
        buf = lines.pop() || '';
        for (const line of lines) {
          if (!line.startsWith('data:')) continue;
          const d = line.slice(5).trim();
          if (!d || d === '[DONE]') continue;
          try {
            const parsed = JSON.parse(d);
            const r = extractFn(parsed);
            if (r.usage) usage = r.usage;
            if (r.text) {
              if (ttftMs === null) ttftMs = Date.now() - t0;
              fullText += r.text;
              sendSSE(res, 'chunk', { text: r.text, ttftMs });
            }
          } catch (_) {}
        }
      }

      const genMs = Date.now() - t0;
      const finalUsage = usage || {
        inputTokens: Math.round((systemPrompt.length + query.length) * 0.7),
        outputTokens: Math.round(fullText.length * 0.7)
      };
      sendSSE(res, 'done', {
        fullText,
        model: c.model,
        provider: c.provider,
        fallbackUsed: i > 0,
        ttftMs: ttftMs ?? genMs,
        genMs,
        usage: finalUsage,
        costCNY: estimateCostCNY(c.provider, c.model, finalUsage.inputTokens, finalUsage.outputTokens),
        systemPrompt
      });
      return;
    } catch (e) {
      lastErr = e;
    }
  }

  sendSSE(res, 'error', { message: `问答生成失败：${lastErr?.message || '未知错误'}` });
}

// 11. 文档入库核心逻辑（切片 + Gemini Embedding 向量化 + 存盘）
async function ingestDocument(cfg, store, { name, rawText, chunkSize, chunkOverlap }) {
  const docId = 'doc_' + Date.now() + '_' + Math.random().toString(36).slice(2, 6);
  const pieces = chunkText(rawText, chunkSize, chunkOverlap);
  if (!pieces.length) throw new Error('文档内容为空，无法切片入库');

  let vectors = null;
  let embedWarning = '';
  if (cfg.hasGemini) {
    try {
      vectors = await embedTextsGemini(cfg, pieces, 'RETRIEVAL_DOCUMENT');
    } catch (e) {
      embedWarning = `向量化暂未成功（已先存入 BM25 文本库，原因：${e.message}）`;
    }
  } else {
    embedWarning = '尚未配置 GEMINI_API_KEY，已先完成切片与 BM25 索引（填好 Key 后可一键重新向量化）';
  }

  // 同名文档先替换旧版本
  store.docs = store.docs.filter(d => d.name !== name);
  store.chunks = store.chunks.filter(c => c.docName !== name);

  const docMeta = {
    id: docId,
    name,
    rawText,
    charCount: rawText.length,
    chunkSize: Number(chunkSize) || 380,
    chunkOverlap: Number(chunkOverlap) || 60,
    chunkCount: pieces.length,
    hasVectors: Boolean(vectors && vectors.length === pieces.length),
    createdAt: new Date().toISOString()
  };
  store.docs.push(docMeta);

  pieces.forEach((text, index) => {
    store.chunks.push({
      id: `${docId}_c${index}`,
      docId,
      docName: name,
      index,
      text,
      vector: vectors ? vectors[index] : []
    });
  });

  saveStore(store);
  return { doc: docMeta, embedWarning };
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    let body = '';
    req.on('data', chunk => {
      body += chunk;
      if (body.length > 20 * 1024 * 1024) reject(new Error('上传文件过大（请控制在 14MB 以内）'));
    });
    req.on('end', () => {
      try { resolve(JSON.parse(body || '{}')); }
      catch (_) { reject(new Error('非法 JSON 请求体')); }
    });
    req.on('error', reject);
  });
}

function sendJson(res, status, data) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' });
  res.end(JSON.stringify(data));
}

// 12. HTTP 路由服务
const server = http.createServer(async (req, res) => {
  const urlObj = new URL(req.url, `http://${req.headers.host}`);
  const cfg = readEnvConfig();

  if (req.method === 'GET' && (urlObj.pathname === '/' || urlObj.pathname === '/index.html')) {
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    return res.end(fs.readFileSync(PUBLIC_INDEX, 'utf8'));
  }

  if (req.method === 'GET' && urlObj.pathname === '/api/config') {
    const store = loadStore();
    return sendJson(res, 200, {
      hasDeepSeek: cfg.hasDeepSeek,
      deepseekModel: cfg.DEEPSEEK_MODEL,
      hasGemini: cfg.hasGemini,
      geminiEmbedModel: cfg.GEMINI_EMBED_MODEL,
      geminiPrimary: cfg.GEMINI_PRIMARY_MODEL,
      geminiFallback: cfg.GEMINI_FALLBACK_MODEL,
      docCount: store.docs.length,
      chunkCount: store.chunks.length
    });
  }

  // 获取知识库文档与切片预览
  if (req.method === 'GET' && urlObj.pathname === '/api/docs') {
    const store = loadStore();
    const docs = store.docs.map(d => ({
      id: d.id, name: d.name, charCount: d.charCount, chunkSize: d.chunkSize,
      chunkOverlap: d.chunkOverlap, chunkCount: d.chunkCount, hasVectors: d.hasVectors, createdAt: d.createdAt,
      chunks: store.chunks.filter(c => c.docId === d.id).map(c => ({
        id: c.id, index: c.index, text: c.text, vectorDim: c.vector ? c.vector.length : 0
      }))
    }));
    return sendJson(res, 200, { docs, totalChunks: store.chunks.length });
  }

  // 一键导入 3 份预置样本研报
  if (req.method === 'POST' && urlObj.pathname === '/api/docs/load-samples') {
    try {
      const body = await readJsonBody(req);
      const chunkSize = Number(body.chunkSize) || 380;
      const chunkOverlap = Number(body.chunkOverlap) || 60;
      const store = loadStore();
      const files = fs.existsSync(SAMPLE_DIR) ? fs.readdirSync(SAMPLE_DIR).filter(f => f.endsWith('.md')) : [];
      const warnings = [];
      for (const f of files) {
        const rawText = fs.readFileSync(path.join(SAMPLE_DIR, f), 'utf8');
        const r = await ingestDocument(cfg, store, { name: f, rawText, chunkSize, chunkOverlap });
        if (r.embedWarning) warnings.push(r.embedWarning);
      }
      return sendJson(res, 200, { ok: true, loaded: files.length, warnings: [...new Set(warnings)] });
    } catch (e) {
      return sendJson(res, 500, { error: e.message });
    }
  }

  // 上传并入库新文档（支持 .md / .txt / .pdf）
  if (req.method === 'POST' && urlObj.pathname === '/api/docs/upload') {
    try {
      const body = await readJsonBody(req);
      const name = String(body.name || '未命名文档.md').trim();
      const chunkSize = Number(body.chunkSize) || 380;
      const chunkOverlap = Number(body.chunkOverlap) || 60;
      let rawText = String(body.text || '');

      if (body.isPdf && body.base64) {
        rawText = await parsePdfWithGemini(cfg, body.base64, name);
      }
      const store = loadStore();
      const result = await ingestDocument(cfg, store, { name, rawText, chunkSize, chunkOverlap });
      return sendJson(res, 200, { ok: true, doc: result.doc, embedWarning: result.embedWarning });
    } catch (e) {
      return sendJson(res, 500, { error: e.message });
    }
  }

  // 调整参数后对全库一键重新切片与向量化（RAG 切片对比实验利器！）
  if (req.method === 'POST' && urlObj.pathname === '/api/docs/rechunk') {
    try {
      const body = await readJsonBody(req);
      const chunkSize = Number(body.chunkSize) || 380;
      const chunkOverlap = Number(body.chunkOverlap) || 60;
      const store = loadStore();
      const oldDocs = [...store.docs];
      const freshStore = { docs: [], chunks: [] };
      const warnings = [];
      for (const d of oldDocs) {
        const r = await ingestDocument(cfg, freshStore, { name: d.name, rawText: d.rawText, chunkSize, chunkOverlap });
        if (r.embedWarning) warnings.push(r.embedWarning);
      }
      return sendJson(res, 200, { ok: true, docCount: freshStore.docs.length, chunkCount: freshStore.chunks.length, warnings: [...new Set(warnings)] });
    } catch (e) {
      return sendJson(res, 500, { error: e.message });
    }
  }

  // 删除单篇文档
  if (req.method === 'DELETE' && urlObj.pathname.startsWith('/api/docs/')) {
    const id = decodeURIComponent(urlObj.pathname.slice('/api/docs/'.length));
    const store = loadStore();
    store.docs = store.docs.filter(d => d.id !== id);
    store.chunks = store.chunks.filter(c => c.docId !== id);
    saveStore(store);
    return sendJson(res, 200, { ok: true });
  }

  // 核心 RAG 检索 + 溯源流式问答
  if (req.method === 'POST' && urlObj.pathname === '/api/ask') {
    let body;
    try { body = await readJsonBody(req); }
    catch (e) { return sendJson(res, 400, { error: e.message }); }

    const query = String(body.query || '').trim();
    if (!query) return sendJson(res, 400, { error: '请输入你想向知识库提问的问题' });

    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache',
      'Connection': 'keep-alive'
    });

    try {
      const store = loadStore();
      const ret = await retrieveChunks(cfg, store, query, {
        mode: body.mode || 'hybrid',
        topK: body.topK || 3,
        useRerank: body.useRerank
      });
      sendSSE(res, 'retrieval', ret);

      await streamRAGAnswer(
        cfg,
        query,
        ret.results,
        body.temperature ?? 0.2,
        body.strictGrounding !== false,
        res
      );
    } catch (e) {
      sendSSE(res, 'error', { message: e.message });
    }
    return res.end();
  }

  // ================= v2.0 行动型 Agent API =================
  if (req.method === 'GET' && urlObj.pathname === '/api/agent/notes') {
    return sendJson(res, 200, {
      notes: agent.listWorkspaceNotes(),
      tools: agent.TOOL_DEFINITIONS.map(t => ({ name: t.name, label: t.label, risk: t.risk }))
    });
  }

  if (req.method === 'POST' && urlObj.pathname === '/api/agent/reset') {
    const body = await readJsonBody(req).catch(() => ({}));
    agent.resetSession(body.sessionId || 'default');
    return sendJson(res, 200, { ok: true });
  }

  if (req.method === 'POST' && urlObj.pathname === '/api/agent/run') {
    let body;
    try { body = await readJsonBody(req); }
    catch (e) { return sendJson(res, 400, { error: e.message }); }

    const prompt = String(body.prompt || '').trim();
    if (!prompt) return sendJson(res, 400, { error: '请输入给 Agent 的任务指令' });

    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache',
      'Connection': 'keep-alive'
    });

    try {
      const session = agent.getOrCreateSession(body.sessionId || 'default');
      session.pendingApproval = null;
      session.messages.push({ role: 'user', content: prompt });

      await agent.runReActLoop(
        session,
        { cfg, loadStore, retrieveChunks, estimateCostCNY },
        (ev, data) => sendSSE(res, ev, data)
      );
    } catch (e) {
      sendSSE(res, 'error', { message: e.message });
    }
    return res.end();
  }

  if (req.method === 'POST' && urlObj.pathname === '/api/agent/approve') {
    let body;
    try { body = await readJsonBody(req); }
    catch (e) { return sendJson(res, 400, { error: e.message }); }

    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache',
      'Connection': 'keep-alive'
    });

    try {
      await agent.resumeAfterApproval(
        body.sessionId || 'default',
        Boolean(body.approved),
        body.rejectReason || '',
        { cfg, loadStore, retrieveChunks, estimateCostCNY },
        (ev, data) => sendSSE(res, ev, data)
      );
    } catch (e) {
      sendSSE(res, 'error', { message: e.message });
    }
    return res.end();
  }

  // ================= v3.0 Eval 自动化评测与调优 API =================
  if (req.method === 'GET' && urlObj.pathname === '/api/eval/cases') {
    return sendJson(res, 200, {
      cases: evalEngine.loadCases(),
      categories: evalEngine.CATEGORY_LABELS,
      rootCauses: evalEngine.ROOT_CAUSE_LABELS
    });
  }

  if (req.method === 'POST' && urlObj.pathname === '/api/eval/cases') {
    try {
      const body = await readJsonBody(req);
      const question = String(body.question || '').trim();
      const expectedAnswer = String(body.expectedAnswer || '').trim();
      if (!question || !expectedAnswer) {
        return sendJson(res, 400, { error: '请填写完整的「测试问题」与「标准参考答案」' });
      }
      const cases = evalEngine.loadCases();
      const id = 'C' + String(Date.now()).slice(-4);
      const mustInclude = Array.isArray(body.mustInclude)
        ? body.mustInclude.map(x => String(x).trim()).filter(Boolean)
        : String(body.mustInclude || '').split(/[,，、\s]+/).map(x => x.trim()).filter(Boolean);
      const newCase = {
        id,
        category: evalEngine.CATEGORY_LABELS[body.category] ? body.category : 'exact_lookup',
        question,
        expectedAnswer,
        mustInclude,
        mustRefuse: Boolean(body.mustRefuse),
        sourceDoc: String(body.sourceDoc || '自定义业务考题').trim()
      };
      cases.push(newCase);
      evalEngine.saveCases(cases);
      return sendJson(res, 200, { ok: true, item: newCase, cases });
    } catch (e) {
      return sendJson(res, 400, { error: e.message });
    }
  }

  if (req.method === 'POST' && urlObj.pathname === '/api/eval/cases/reset') {
    const cases = evalEngine.resetDefaultCases();
    return sendJson(res, 200, { ok: true, cases });
  }

  if (req.method === 'DELETE' && urlObj.pathname.startsWith('/api/eval/cases/')) {
    const id = decodeURIComponent(urlObj.pathname.slice('/api/eval/cases/'.length));
    const cases = evalEngine.loadCases().filter(c => c.id !== id);
    evalEngine.saveCases(cases);
    return sendJson(res, 200, { ok: true, cases });
  }

  if (req.method === 'GET' && urlObj.pathname === '/api/eval/history') {
    return sendJson(res, 200, {
      runs: evalEngine.loadRuns(),
      categories: evalEngine.CATEGORY_LABELS,
      rootCauses: evalEngine.ROOT_CAUSE_LABELS
    });
  }

  if (req.method === 'DELETE' && urlObj.pathname.startsWith('/api/eval/history/')) {
    const runId = decodeURIComponent(urlObj.pathname.slice('/api/eval/history/'.length));
    const runs = evalEngine.loadRuns().filter(r => r.runId !== runId);
    evalEngine.saveRuns(runs);
    return sendJson(res, 200, { ok: true, runs });
  }

  if (req.method === 'POST' && urlObj.pathname === '/api/eval/run') {
    let body;
    try { body = await readJsonBody(req); }
    catch (e) { return sendJson(res, 400, { error: e.message }); }

    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache',
      'Connection': 'keep-alive'
    });

    try {
      await evalEngine.runEvalSuite(
        body,
        { cfg, loadStore, retrieveChunks, estimateCostCNY, agent },
        (ev, data) => sendSSE(res, ev, data)
      );
    } catch (e) {
      sendSSE(res, 'error', { message: e.message });
    }
    return res.end();
  }

  res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
  res.end('404 Not Found');
});

const initCfg = readEnvConfig();
const HOST = process.env.HOST || '0.0.0.0';
server.listen(initCfg.PORT, HOST, () => {
  console.log(`\n🚀 Knowledge-Agent-Lab v3.0（行动型 Agent + 透视版 RAG + Eval 评测调优台）已启动！`);
  console.log(`👉 请打开浏览器访问：http://localhost:${initCfg.PORT}`);
  console.log(`⚡ DeepSeek 大脑：${initCfg.hasDeepSeek ? `已就绪 (${initCfg.DEEPSEEK_MODEL})` : '未配置 DEEPSEEK_API_KEY'}`);
  console.log(`🌈 Gemini 向量化/PDF通道：${initCfg.hasGemini ? `已就绪 (${initCfg.GEMINI_EMBED_MODEL} + ${initCfg.GEMINI_PRIMARY_MODEL})` : '未配置 GEMINI_API_KEY'}`);
  console.log(`按 Ctrl+C 停止服务\n`);
});
