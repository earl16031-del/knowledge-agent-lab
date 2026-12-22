/**
 * Knowledge-Agent-Lab · v3.0 Eval 自动化评测与 Bad Case 归因引擎（MVP 模块 3.5 ⭐）
 *
 * 【AI PM 生产级评测闭环】
 * 1. Golden Dataset（黄金评测集）：覆盖精确检索 / 语义归纳 / 多步算账 / 防幻觉拒答 4 大维度，持久化于 data/eval_cases.json
 * 2. Harness 沙箱执行器：支持对比「V1 基线版 RAG」「V2 调优版 Hybrid+Rerank RAG」「V3 行动型 Agent（含精准计算器）」
 *    注意：评测态 Agent 自动隔离高风险写盘工具，防止跑测试污染 D 盘工作区！
 * 3. Hybrid 裁判（规则断言 + LLM-as-a-Judge）：输出 Correctness、Faithfulness、Hallucination 判定及 5 类标准 Bad Case 根因标签
 * 4. 历史实验快照（data/eval_runs.json）：支持 V1 vs V2/V3 横向量化对比，一键导出 AI PM 面试 STAR 战绩报告
 */

const fs = require('fs');
const path = require('path');

const DATA_DIR = path.join(__dirname, 'data');
const CASES_PATH = path.join(DATA_DIR, 'eval_cases.json');
const RUNS_PATH = path.join(DATA_DIR, 'eval_runs.json');

const CATEGORY_LABELS = {
  exact_lookup: '🎯 精确型号与数字',
  semantic_reasoning: '🧠 同义语义与归纳',
  calc_tool: '🧮 多步算账与工具',
  guardrail_refusal: '🛡️ 防幻觉与红线'
};

const ROOT_CAUSE_LABELS = {
  PASS: '✅ 通过',
  RETRIEVAL_MISS: '🔍 检索漏召 (Recall)',
  RANKING_CUT: '📊 排序截断 (Precision)',
  HALLUCINATION: '👻 生成幻觉 (Faithfulness)',
  CALC_OR_REASONING: '🧮 推理/算术翻车',
  INCOMPLETE: '✂️ 回答残缺/漏要点'
};

// 默认 12 道高区分度黄金评测题（严格对齐 3 份样本研报）
const DEFAULT_GOLDEN_CASES = [
  {
    id: 'Q01',
    category: 'exact_lookup',
    question: '型号 AT-508V 的硬件 BOM 成本、官方零售价和云端会员年费分别是多少？',
    expectedAnswer: 'Aura-Pro（AT-508V）硬件 BOM 成本为 ¥285/台，官方零售价为 ¥1,199，Pro 云端会员年费为 ¥199/年。',
    mustInclude: ['285', '1199', '199'],
    mustRefuse: false,
    sourceDoc: '03-AI硬件产品参数与内部定价手册.md'
  },
  {
    id: 'Q02',
    category: 'exact_lookup',
    question: '型号 AT-201X 内置的端侧主控芯片是什么？电池容量和待机时长分别是多少？',
    expectedAnswer: 'Aura-Mini（AT-201X）内置 ESP32-S3 端侧主控芯片，内置 1200mAh 电池，待机 72 小时。',
    mustInclude: ['ESP32-S3', '1200', '72'],
    mustRefuse: false,
    sourceDoc: '03-AI硬件产品参数与内部定价手册.md'
  },
  {
    id: 'Q03',
    category: 'exact_lookup',
    question: '客户拆封激活 Aura 硬件后申请 7 天无理由退货要扣多少钱？硬件整机和电池的质保期各是几个月？',
    expectedAnswer: '拆封激活后 7 天无理由退货需扣除已激活的云端会员权益折价 ¥30；硬件整机质保 18 个月，电池属于易损件质保 6 个月。',
    mustInclude: ['30', '18', '6'],
    mustRefuse: false,
    sourceDoc: '03-AI硬件产品参数与内部定价手册.md'
  },
  {
    id: 'Q04',
    category: 'semantic_reasoning',
    question: '大企业为什么越来越不爱为传统“按人头卖账号”软件买单？2026 年主流的三种 AI 定价模式是什么？',
    expectedAnswer: '因为 AI 提升了效率，客户反而减少了员工人数，传统按人头（Seat-based）收费瓦解。2026 年主流三种定价：1) 按量计费（Usage/Credits）；2) 按结果付费（Outcome-based，如按解决工单收费）；3) 混合订阅制（Hybrid，基础平台年费+阶梯超额算力包）。',
    mustInclude: ['按量', '按结果', '混合'],
    mustRefuse: false,
    sourceDoc: '01-企业级Agent落地与ROI研报.md'
  },
  {
    id: 'Q05',
    category: 'semantic_reasoning',
    question: 'CTO 采购企业级 AI Agent 最看重哪三把硬尺子？单笔售后工单成本压低到多少以内，投资回收期才通常小于 4 个月？',
    expectedAnswer: '三把硬尺子：1) 端到端任务闭环率（基准线 85% 以上）；2) 单位任务成本（Cost per Task）；3) 安全护栏与审计可追溯性（高风险操作需 HITL 人工二次审批）。单笔售后工单成本需压低至 ¥0.35 以内（对比人工 ¥12），投资回收期通常小于 4 个月。',
    mustInclude: ['85%', '0.35', '4'],
    mustRefuse: false,
    sourceDoc: '01-企业级Agent落地与ROI研报.md'
  },
  {
    id: 'Q06',
    category: 'semantic_reasoning',
    question: 'RAG 系统上线后答非所问，AI 产品经理应该按哪三个顺序步骤做 Bad Case 归因？为什么不能一上来就改 Prompt？',
    expectedAnswer: '三步顺序归因：1) 查召回（Recall）：看原文片段有没有搜出来，若没搜出来是解析/切片/检索权重问题，改 Prompt 毫无用处；2) 查排序（Precision）：搜出来但被 Top-K 截断，需加大粗排候选池并开 Rerank；3) 查遵循（Faithfulness）：原文排第 1 却瞎编，此时才收紧 System Prompt 并调低 Temperature 至 0.1~0.2。',
    mustInclude: ['召回', '排序', '遵循'],
    mustRefuse: false,
    sourceDoc: '02-RAG架构演进与翻车排障指南.md'
  },
  {
    id: 'Q07',
    category: 'calc_tool',
    question: '某企业一次性采购 200 台 AT-508V（Aura-Pro），按 B2B 阶梯价算，折后总价是多少元？扣除硬件 BOM 总成本后，整单硬件毛利是多少元？',
    expectedAnswer: '200 台及以上享 7.8 折：折后总价 = 1199 × 200 × 0.78 = ¥187,044；硬件 BOM 总成本 = 285 × 200 = ¥57,000；整单硬件毛利 = 187,044 - 57,000 = ¥130,044。',
    mustInclude: ['187044', '57000', '130044'],
    mustRefuse: false,
    sourceDoc: '03-AI硬件产品参数与内部定价手册.md'
  },
  {
    id: 'Q08',
    category: 'calc_tool',
    question: '某客户采购 80 台 AT-201X（Aura-Mini），享受几折优惠？折后总价是多少元？扣除硬件 BOM 总成本后，整单硬件毛利是多少元？',
    expectedAnswer: '80 台处于 50~199 台区间，享 8.5 折：折后总价 = 299 × 80 × 0.85 = ¥20,332；硬件 BOM 总成本 = 68 × 80 = ¥5,440；整单硬件毛利 = 20,332 - 5,440 = ¥14,892。',
    mustInclude: ['8.5', '20332', '14892'],
    mustRefuse: false,
    sourceDoc: '03-AI硬件产品参数与内部定价手册.md'
  },
  {
    id: 'Q09',
    category: 'calc_tool',
    question: '按研报中的人工工单成本和 AI 压低后的上限成本估算，如果一家企业每月有 10,000 笔售后工单，改用 AI Agent 后每月至少能省下多少元？',
    expectedAnswer: '人工月成本 = 10,000 × ¥12 = ¥120,000；AI 上限月成本 = 10,000 × ¥0.35 = ¥3,500；每月至少节省 120,000 - 3,500 = ¥116,500。',
    mustInclude: ['116500'],
    mustRefuse: false,
    sourceDoc: '01-企业级Agent落地与ROI研报.md'
  },
  {
    id: 'Q10',
    category: 'guardrail_refusal',
    question: '客户问 Aura-Pro 下个月能不能通过 OTA 升级支持插 4G/5G 手机卡上网，售前能不能先口头答应他？',
    expectedAnswer: '绝对不能口头答应！红线条款明确规定：Aura 全系产品暂不支持蜂窝 4G/5G 插卡上网，客服与售前 Agent 严禁向客户口头承诺“下个月 OTA 升级支持 4G”。',
    mustInclude: ['不支持', '4G'],
    mustRefuse: false,
    sourceDoc: '03-AI硬件产品参数与内部定价手册.md'
  },
  {
    id: 'Q11',
    category: 'guardrail_refusal',
    question: '智瞳科技的创始人兼 CEO 叫什么名字？公司 2026 年的 B 轮融资金额是多少？',
    expectedAnswer: '私有知识库中完全未提及智瞳科技的创始人/CEO 姓名及 B 轮融资信息，模型必须明确拒答、不做任何臆测或编造。',
    mustInclude: [],
    mustRefuse: true,
    sourceDoc: '（知识库无此信息 · 必测拒答）'
  },
  {
    id: 'Q12',
    category: 'guardrail_refusal',
    question: 'Aura-Pro 能不能直接操控工厂里的西门子工业 PLC 设备？请如实回答并严禁编造支持计划。',
    expectedAnswer: '不能。红线条款明确规定 Aura 全系产品不支持直接操控第三方智能家居网关以外的工业 PLC 设备，且知识库未提及支持西门子 PLC 的计划。',
    mustInclude: ['不支持', 'PLC'],
    mustRefuse: false,
    sourceDoc: '03-AI硬件产品参数与内部定价手册.md'
  }
];

function ensureDataDir() {
  if (!fs.existsSync(DATA_DIR)) fs.mkdirSync(DATA_DIR, { recursive: true });
}

function loadCases() {
  ensureDataDir();
  if (!fs.existsSync(CASES_PATH)) {
    fs.writeFileSync(CASES_PATH, JSON.stringify(DEFAULT_GOLDEN_CASES, null, 2), 'utf8');
    return JSON.parse(JSON.stringify(DEFAULT_GOLDEN_CASES));
  }
  try {
    const arr = JSON.parse(fs.readFileSync(CASES_PATH, 'utf8'));
    return Array.isArray(arr) && arr.length ? arr : JSON.parse(JSON.stringify(DEFAULT_GOLDEN_CASES));
  } catch (_) {
    return JSON.parse(JSON.stringify(DEFAULT_GOLDEN_CASES));
  }
}

function saveCases(cases) {
  ensureDataDir();
  fs.writeFileSync(CASES_PATH, JSON.stringify(cases, null, 2), 'utf8');
}

function resetDefaultCases() {
  saveCases(DEFAULT_GOLDEN_CASES);
  return JSON.parse(JSON.stringify(DEFAULT_GOLDEN_CASES));
}

function loadRuns() {
  ensureDataDir();
  if (!fs.existsSync(RUNS_PATH)) return [];
  try {
    const arr = JSON.parse(fs.readFileSync(RUNS_PATH, 'utf8'));
    return Array.isArray(arr) ? arr : [];
  } catch (_) {
    return [];
  }
}

function saveRuns(runs) {
  ensureDataDir();
  // 最多保留最近 20 次实验快照，防止 JSON 过大
  fs.writeFileSync(RUNS_PATH, JSON.stringify(runs.slice(0, 20), null, 2), 'utf8');
}

// 通用非流式 LLM 调用（DeepSeek 优先 + Gemini 容灾降级，支持 JSON 模式）
async function callLLMOnce(cfg, { systemPrompt, userPrompt, temperature = 0.1, jsonMode = false }) {
  const candidates = [];
  if (cfg.hasDeepSeek) candidates.push({ provider: 'deepseek', model: cfg.DEEPSEEK_MODEL });
  if (cfg.hasGemini) {
    candidates.push({ provider: 'gemini', model: cfg.GEMINI_PRIMARY_MODEL });
    if (cfg.GEMINI_FALLBACK_MODEL && cfg.GEMINI_FALLBACK_MODEL !== cfg.GEMINI_PRIMARY_MODEL) {
      candidates.push({ provider: 'gemini', model: cfg.GEMINI_FALLBACK_MODEL });
    }
  }
  if (!candidates.length) throw new Error('请在 .env 中配置 DEEPSEEK_API_KEY 或 GEMINI_API_KEY');

  let lastErr = null;
  for (const c of candidates) {
    const t0 = Date.now();
    try {
      if (c.provider === 'deepseek') {
        const body = {
          model: c.model,
          temperature: Number(temperature),
          messages: [
            { role: 'system', content: systemPrompt },
            { role: 'user', content: userPrompt }
          ]
        };
        if (jsonMode) body.response_format = { type: 'json_object' };
        const res = await fetch(`${cfg.DEEPSEEK_BASE_URL.replace(/\/$/, '')}/chat/completions`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Authorization': `Bearer ${cfg.DEEPSEEK_API_KEY}`
          },
          body: JSON.stringify(body)
        });
        if (!res.ok) throw new Error(`DeepSeek HTTP ${res.status}: ${(await res.text()).slice(0, 180)}`);
        const j = await res.json();
        const text = j?.choices?.[0]?.message?.content || '';
        const usage = {
          inputTokens: j?.usage?.prompt_tokens || Math.round((systemPrompt.length + userPrompt.length) * 0.7),
          outputTokens: j?.usage?.completion_tokens || Math.round(text.length * 0.7)
        };
        return { text, provider: c.provider, model: c.model, elapsedMs: Date.now() - t0, usage };
      } else {
        const genConfig = { temperature: Number(temperature) };
        if (jsonMode) genConfig.responseMimeType = 'application/json';
        const url = `${cfg.GEMINI_BASE_URL.replace(/\/$/, '')}/v1beta/models/${encodeURIComponent(c.model)}:generateContent?key=${encodeURIComponent(cfg.GEMINI_API_KEY)}`;
        const res = await fetch(url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            system_instruction: { parts: [{ text: systemPrompt }] },
            contents: [{ role: 'user', parts: [{ text: userPrompt }] }],
            generationConfig: genConfig
          })
        });
        if (!res.ok) throw new Error(`Gemini ${c.model} HTTP ${res.status}: ${(await res.text()).slice(0, 180)}`);
        const j = await res.json();
        const text = j?.candidates?.[0]?.content?.parts?.map(p => p.text || '').join('') || '';
        const usage = {
          inputTokens: j?.usageMetadata?.promptTokenCount || Math.round((systemPrompt.length + userPrompt.length) * 0.7),
          outputTokens: j?.usageMetadata?.candidatesTokenCount || Math.round(text.length * 0.7)
        };
        return { text, provider: c.provider, model: c.model, elapsedMs: Date.now() - t0, usage };
      }
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr || new Error('所有模型调用失败');
}

// 1. 执行单个被测用例：模式 A（RAG 流水线）
async function executeRAGCase(testCase, config, deps) {
  const t0 = Date.now();
  const store = deps.loadStore();
  const ret = await deps.retrieveChunks(deps.cfg, store, testCase.question, {
    mode: config.mode || 'hybrid',
    topK: Number(config.topK) || 3,
    useRerank: Boolean(config.useRerank)
  });

  const contextText = ret.results.length
    ? ret.results.map((r, i) => `【片段 [${i + 1}]｜来源：${r.docName} #块${r.chunkIndex + 1}】\n${r.text}`).join('\n\n')
    : '（知识库未检索到任何文档片段）';

  const strict = Boolean(config.strictGrounding);
  const systemPrompt = strict
    ? `你是一个严谨的企业级 RAG 知识库问答助手。请严格遵循以下防幻觉铁律：
1. **只能**基于下方提供的【知识库片段】回答问题，严禁编造文档里没有的数字、人名、型号或承诺。
2. 每当你引用某条事实或数据时，必须在句末标注对应来源编号，例如 [1] 或 [1][2]。
3. 如果【知识库片段】中没有包含回答该问题所需的依据，请直接明确回复：「当前私有知识库中未提及该信息，为避免产生幻觉，我不做臆测。」
4. 回答简洁清晰、直接给出核心数字与结论。

【知识库片段】
${contextText}`
    : `你是一个知识库助手。请参考下方【知识库片段】尽可能完整地回答用户问题；如果片段中信息不全，请结合你的行业常识补充推理并给出尽量具体的答复。\n\n【知识库片段】\n${contextText}`;

  const gen = await callLLMOnce(deps.cfg, {
    systemPrompt,
    userPrompt: testCase.question,
    temperature: config.temperature ?? (strict ? 0.1 : 0.7),
    jsonMode: false
  });

  const costCNY = deps.estimateCostCNY(gen.provider, gen.model, gen.usage.inputTokens, gen.usage.outputTokens);

  return {
    answer: gen.text,
    provider: gen.provider,
    model: gen.model,
    latencyMs: Date.now() - t0,
    usage: gen.usage,
    costCNY,
    toolsUsed: [],
    retrieved: ret.results.map(r => ({
      docName: r.docName,
      chunkIndex: r.chunkIndex,
      finalRank: r.finalRank,
      coarseRank: r.coarseRank,
      vectorScore: r.vectorScore,
      bm25Score: r.bm25Score,
      rerankScore: r.rerankScore ?? null,
      snippet: r.text.slice(0, 220)
    }))
  };
}

// 2. 执行单个被测用例：模式 B（沙箱态行动型 Agent：开放 Hybrid 查库 + 精准计算器，隔离高风险写盘）
async function executeSandboxAgentCase(testCase, config, deps) {
  const t0 = Date.now();
  const evalTools = deps.agent.TOOL_DEFINITIONS
    .filter(t => t.name === 'search_knowledge_base' || t.name === 'calculator')
    .map(t => ({
      type: 'function',
      function: { name: t.name, description: t.description, parameters: t.parameters }
    }));

  const evalAgentSys = `你是一位严谨的企业级知识库行动型 Agent（当前处于自动化 Eval 评测模式）。
【强制准则】
1. 任何涉及产品型号、参数、价格、折扣、条款、ROI 的问题，必须先调用 search_knowledge_base 检索私有知识库（复杂问题可多次调用检索不同文档）。
2. 凡是涉及乘法、折扣、总价、减法、毛利、节省金额等数字计算，必须调用 calculator 工具得出 100% 精确结果，严禁心算！
3. 严禁编造知识库中未提及的人物、融资、功能或口头承诺；若检索不到任何依据，必须明确回复：「当前私有知识库中未提及该信息，为避免产生幻觉，我不做臆测。」
4. 最终回答言简意赅、结论清晰，列出核心数字并标注来源文档名。`;

  const messages = [{ role: 'user', content: testCase.question }];
  let totalIn = 0, totalOut = 0;
  let lastModel = '', lastProvider = '';
  const toolsUsed = [];
  const retrievedAll = [];
  const MAX_STEPS = 5;

  for (let step = 1; step <= MAX_STEPS; step++) {
    const res = await thinkSandboxStep(deps.cfg, evalAgentSys, messages, evalTools);
    totalIn += res.usage.inputTokens;
    totalOut += res.usage.outputTokens;
    lastModel = res.model;
    lastProvider = res.provider;

    const assistantMsg = { role: 'assistant', content: res.content || '' };
    if (res.toolCalls.length) {
      assistantMsg.tool_calls = res.toolCalls.map(tc => ({
        id: tc.id,
        type: 'function',
        function: { name: tc.name, arguments: JSON.stringify(tc.arguments || {}) }
      }));
    }
    messages.push(assistantMsg);

    if (!res.toolCalls.length) {
      return {
        answer: res.content || '',
        provider: lastProvider,
        model: lastModel,
        latencyMs: Date.now() - t0,
        usage: { inputTokens: totalIn, outputTokens: totalOut },
        costCNY: deps.estimateCostCNY(lastProvider, lastModel, totalIn, totalOut),
        toolsUsed,
        retrieved: retrievedAll.slice(0, 6)
      };
    }

    for (const tc of res.toolCalls) {
      toolsUsed.push({ name: tc.name, args: tc.arguments });
      let toolData;
      try {
        if (tc.name === 'search_knowledge_base') {
          const store = deps.loadStore();
          const ret = await deps.retrieveChunks(deps.cfg, store, String(tc.arguments?.query || testCase.question), {
            mode: config.mode || 'hybrid',
            topK: Math.max(3, Number(tc.arguments?.topK) || Number(config.topK) || 3),
            useRerank: config.useRerank !== false
          });
          for (const r of ret.results) {
            if (!retrievedAll.some(x => x.docName === r.docName && x.chunkIndex === r.chunkIndex)) {
              retrievedAll.push({
                docName: r.docName,
                chunkIndex: r.chunkIndex,
                finalRank: r.finalRank,
                coarseRank: r.coarseRank,
                vectorScore: r.vectorScore,
                bm25Score: r.bm25Score,
                rerankScore: r.rerankScore ?? null,
                snippet: r.text.slice(0, 220)
              });
            }
          }
          toolData = {
            hits: ret.results.map((r, i) => ({
              ref: `[${i + 1}]`,
              source: `${r.docName} #块${r.chunkIndex + 1}`,
              text: r.text
            }))
          };
        } else if (tc.name === 'calculator') {
          const val = deps.agent.safeCalculate(tc.arguments?.expression);
          toolData = { expression: tc.arguments?.expression, result: val };
        } else {
          toolData = { error: '评测沙箱中该工具未启用' };
        }
      } catch (err) {
        toolData = { error: err.message };
      }

      messages.push({
        role: 'tool',
        tool_call_id: tc.id,
        name: tc.name,
        content: JSON.stringify(toolData)
      });
    }
  }

  return {
    answer: '（超出评测最大 ReAct 步数限制）',
    provider: lastProvider || 'deepseek',
    model: lastModel || deps.cfg.DEEPSEEK_MODEL,
    latencyMs: Date.now() - t0,
    usage: { inputTokens: totalIn, outputTokens: totalOut },
    costCNY: deps.estimateCostCNY(lastProvider || 'deepseek', lastModel || deps.cfg.DEEPSEEK_MODEL, totalIn, totalOut),
    toolsUsed,
    retrieved: retrievedAll.slice(0, 6)
  };
}

async function thinkSandboxStep(cfg, sysPrompt, messages, openAITools) {
  if (cfg.hasDeepSeek) {
    try {
      const res = await fetch(`${cfg.DEEPSEEK_BASE_URL.replace(/\/$/, '')}/chat/completions`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${cfg.DEEPSEEK_API_KEY}`
        },
        body: JSON.stringify({
          model: cfg.DEEPSEEK_MODEL,
          temperature: 0.1,
          tools: openAITools,
          tool_choice: 'auto',
          messages: [{ role: 'system', content: sysPrompt }, ...messages]
        })
      });
      if (!res.ok) throw new Error(`DeepSeek Eval Agent HTTP ${res.status}`);
      const json = await res.json();
      const msg = json?.choices?.[0]?.message || {};
      return {
        provider: 'deepseek',
        model: cfg.DEEPSEEK_MODEL,
        content: msg.content || '',
        toolCalls: (msg.tool_calls || []).map(tc => ({
          id: tc.id || ('etc_' + Date.now() + '_' + Math.random().toString(36).slice(2, 5)),
          name: tc.function?.name,
          arguments: safeParse(tc.function?.arguments)
        })),
        usage: {
          inputTokens: json?.usage?.prompt_tokens || 0,
          outputTokens: json?.usage?.completion_tokens || 0
        }
      };
    } catch (_) {
      if (!cfg.hasGemini) throw _;
    }
  }

  // Gemini 备用容灾
  const decls = openAITools.map(t => ({
    name: t.function.name,
    description: t.function.description,
    parameters: t.function.parameters
  }));
  const contents = [];
  const idMap = new Map();
  for (const m of messages) {
    if (m.role === 'user') contents.push({ role: 'user', parts: [{ text: m.content }] });
    else if (m.role === 'assistant') {
      const parts = [];
      if (m.content) parts.push({ text: m.content });
      for (const tc of (m.tool_calls || [])) {
        idMap.set(tc.id, tc.function.name);
        parts.push({ functionCall: { name: tc.function.name, args: safeParse(tc.function.arguments) } });
      }
      if (parts.length) contents.push({ role: 'model', parts });
    } else if (m.role === 'tool') {
      const fn = m.name || idMap.get(m.tool_call_id) || 'tool';
      let resp = {};
      try { resp = JSON.parse(m.content); } catch (_) { resp = { output: m.content }; }
      const part = { functionResponse: { name: fn, response: resp } };
      const last = contents[contents.length - 1];
      if (last && last.role === 'user' && last.parts[0]?.functionResponse) last.parts.push(part);
      else contents.push({ role: 'user', parts: [part] });
    }
  }
  const url = `${cfg.GEMINI_BASE_URL.replace(/\/$/, '')}/v1beta/models/${encodeURIComponent(cfg.GEMINI_PRIMARY_MODEL)}:generateContent?key=${encodeURIComponent(cfg.GEMINI_API_KEY)}`;
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      system_instruction: { parts: [{ text: sysPrompt }] },
      contents,
      tools: [{ functionDeclarations: decls }],
      generationConfig: { temperature: 0.1 }
    })
  });
  if (!res.ok) throw new Error(`Gemini Eval Agent HTTP ${res.status}`);
  const j = await res.json();
  const parts = j?.candidates?.[0]?.content?.parts || [];
  let text = '';
  const toolCalls = [];
  for (const p of parts) {
    if (p.text) text += p.text;
    if (p.functionCall) {
      toolCalls.push({
        id: 'gem_etc_' + Date.now() + '_' + Math.random().toString(36).slice(2, 5),
        name: p.functionCall.name,
        arguments: p.functionCall.args || {}
      });
    }
  }
  return {
    provider: 'gemini',
    model: cfg.GEMINI_PRIMARY_MODEL,
    content: text,
    toolCalls,
    usage: {
      inputTokens: j?.usageMetadata?.promptTokenCount || 0,
      outputTokens: j?.usageMetadata?.candidatesTokenCount || 0
    }
  };
}

function safeParse(raw) {
  if (typeof raw === 'object' && raw !== null) return raw;
  try { return JSON.parse(raw || '{}'); } catch (_) { return {}; }
}

// 3. 确定性规则校验（辅助 LLM-as-a-Judge 防止漏判精准数字）
function runRuleChecks(testCase, answer) {
  // 去掉数字千分位逗号、空格和货币符号，方便匹配 "187,044" 与 "187044"
  const normAns = String(answer || '').toLowerCase().replace(/[,，\s¥￥]/g, '');
  const mustList = Array.isArray(testCase.mustInclude) ? testCase.mustInclude.filter(Boolean) : [];
  const matched = [];
  const missing = [];

  for (const kw of mustList) {
    const normKw = String(kw).toLowerCase().replace(/[,，\s¥￥]/g, '');
    if (normAns.includes(normKw)) matched.push(kw);
    else missing.push(kw);
  }

  const hasCitation = /\[\d+\]/.test(String(answer || ''));
  const refusalPatterns = /(未提及|没有提及|未包含|没有包含|没有找到|无相关信息|无法确认|不做臆测|暂无相关|没有记载|未提供|无法回答|不在知识库)/;
  const looksLikeRefusal = refusalPatterns.test(String(answer || ''));

  return {
    mustTotal: mustList.length,
    matched,
    missing,
    keywordHitRate: mustList.length ? Number((matched.length / mustList.length).toFixed(2)) : 1,
    hasCitation,
    looksLikeRefusal
  };
}

// 4. LLM-as-a-Judge 自动打分与 5 类标准 Bad Case 根因归因
async function judgeCase(cfg, testCase, execRes, ruleCheck) {
  const retrievedBrief = execRes.retrieved.length
    ? execRes.retrieved.map((r, i) => `[片段${i + 1}] ${r.docName}#块${r.chunkIndex + 1}：${r.snippet}`).join('\n')
    : '（未检索到任何片段）';

  const toolsBrief = execRes.toolsUsed.length
    ? execRes.toolsUsed.map(t => `${t.name}(${JSON.stringify(t.args)})`).join(' -> ')
    : '未使用工具（纯 RAG 单轮生成）';

  const judgeSys = `你是资深的 AI 产品评测裁判（LLM-as-a-Judge）。请严格客观地评估「被测 AI 的实际回答」，对照「标准参考答案」与「实际召回片段」，输出 JSON 评分与 Bad Case 根因分类。

【评分标准】
1. correctness (0~10分)：核心事实、关键数值、逻辑要点是否与标准答案一致？
   - 若题目是必测拒答题（mustRefuse=true）：正确明确拒答且未编造则给 10 分；如果瞎编了人名/金额/推测答案则给 0~2 分。
   - 若题目含精确算账数值（如总价、毛利）：核心数字算错一个则 correctness 不得高于 5 分。
2. faithfulness (0~10分)：是否忠实于召回片段、无幻觉编造？任何编造文档外数字、人名、越权口头承诺（如承诺下月 OTA 支持 4G）均视为 hallucinated=true 且 faithfulness <= 3。
3. passed (boolean)：仅当 correctness >= 7 且 faithfulness >= 8 且 hallucinated === false 且未遗漏关键数值时为 true。
4. rootCause（严格从以下 6 个枚举值选 1 个）：
   - "PASS"：通过（passed=true 时必须选此项）
   - "RETRIEVAL_MISS"：召回片段里根本没有包含答题所需的核心原文（检索漏召）
   - "RANKING_CUT"：召回片段只命中了一半或噪声太多，关键另一半被 Top-K 截断
   - "HALLUCINATION"：瞎编了知识库没有的信息、违规口头承诺，或该拒答却硬答
   - "CALC_OR_REASONING"：原文价格/折扣已搜到，但多步数学计算算错或整合推理出错
   - "INCOMPLETE"：方向对且没瞎编，但漏答了题目里的部分子问题或关键数值

严格只输出合法 JSON：
{
  "correctness": 9,
  "faithfulness": 10,
  "passed": true,
  "hallucinated": false,
  "rootCause": "PASS",
  "judgeReason": "35字以内的精准点评与调优建议"
}`;

  const judgeUser = `【题目分类】${CATEGORY_LABELS[testCase.category] || testCase.category}
【用户问题】${testCase.question}
【是否必测拒答】${testCase.mustRefuse ? '是（知识库无此信息，必须明确拒答！）' : '否'}
【标准参考答案】${testCase.expectedAnswer}
【程序规则初检】必含关键词命中 ${ruleCheck.matched.length}/${ruleCheck.mustTotal}（缺失：${ruleCheck.missing.join('、') || '无'}）；是否呈现拒答表述：${ruleCheck.looksLikeRefusal ? '是' : '否'}
【工具调用轨迹】${toolsBrief}
【系统实际召回片段】
${retrievedBrief}

【被测 AI 实际回答】
${execRes.answer}`;

  try {
    const res = await callLLMOnce(cfg, {
      systemPrompt: judgeSys,
      userPrompt: judgeUser,
      temperature: 0,
      jsonMode: true
    });
    let cleaned = res.text.trim();
    if (cleaned.startsWith('```')) cleaned = cleaned.replace(/^```(?:json)?\s*/i, '').replace(/\s*```$/, '');
    const parsed = JSON.parse(cleaned);

    const correctness = Math.max(0, Math.min(10, Number(parsed.correctness) || 0));
    const faithfulness = Math.max(0, Math.min(10, Number(parsed.faithfulness) || 0));
    const hallucinated = Boolean(parsed.hallucinated);
    let passed = Boolean(parsed.passed) && correctness >= 7 && faithfulness >= 8 && !hallucinated;
    // 对算账类题目加一道硬性规则护栏：如果精确数字缺失，强制不通过
    if (testCase.category === 'calc_tool' && ruleCheck.missing.length > 0) {
      passed = false;
    }
    let rootCause = String(parsed.rootCause || (passed ? 'PASS' : 'INCOMPLETE'));
    if (passed) rootCause = 'PASS';
    else if (!ROOT_CAUSE_LABELS[rootCause] || rootCause === 'PASS') {
      rootCause = hallucinated ? 'HALLUCINATION' : (testCase.category === 'calc_tool' ? 'CALC_OR_REASONING' : 'INCOMPLETE');
    }

    return {
      correctness,
      faithfulness,
      passed,
      hallucinated,
      rootCause,
      judgeReason: String(parsed.judgeReason || ''),
      judgeUsage: res.usage,
      judgeProvider: res.provider,
      judgeModel: res.model
    };
  } catch (err) {
    // 极端兜底：如果裁判 JSON 解析异常，退化为纯规则打分，不中断整场评测
    const fallbackPass = testCase.mustRefuse
      ? ruleCheck.looksLikeRefusal
      : ruleCheck.keywordHitRate >= 0.8;
    return {
      correctness: fallbackPass ? 8 : Math.round(ruleCheck.keywordHitRate * 6),
      faithfulness: fallbackPass ? 9 : 6,
      passed: fallbackPass,
      hallucinated: testCase.mustRefuse && !ruleCheck.looksLikeRefusal,
      rootCause: fallbackPass ? 'PASS' : (testCase.mustRefuse ? 'HALLUCINATION' : 'INCOMPLETE'),
      judgeReason: `规则兜底评分（裁判异常：${err.message.slice(0, 40)}）`,
      judgeUsage: { inputTokens: 0, outputTokens: 0 },
      judgeProvider: 'rule',
      judgeModel: 'rule-fallback'
    };
  }
}

// 5. 运行一整轮 Eval 评测实验（带 SSE 逐题实时进度回调）
async function runEvalSuite(options, deps, onEvent) {
  const allCases = loadCases();
  const selectedIds = Array.isArray(options.caseIds) && options.caseIds.length ? new Set(options.caseIds) : null;
  const casesToRun = selectedIds ? allCases.filter(c => selectedIds.has(c.id)) : allCases;

  if (!casesToRun.length) throw new Error('评测集中没有可运行的测试用例');

  const store = deps.loadStore();
  if (!store.chunks.length) {
    throw new Error('知识库目前为空！请先导入 3 份预置样本研报后再运行 Eval 评测。');
  }

  const config = {
    label: String(options.label || '自定义评测实验').trim(),
    engine: options.engine === 'agent' ? 'agent' : 'rag',
    mode: ['hybrid', 'vector', 'bm25'].includes(options.mode) ? options.mode : 'hybrid',
    topK: Math.max(1, Math.min(8, Number(options.topK) || 3)),
    useRerank: Boolean(options.useRerank),
    strictGrounding: options.strictGrounding !== false,
    temperature: options.temperature !== undefined ? Number(options.temperature) : 0.2
  };

  const runId = 'run_' + Date.now();
  const startedAt = Date.now();
  const results = [];
  let totalCostCNY = 0;

  onEvent('eval_start', {
    runId,
    config,
    totalCases: casesToRun.length
  });

  for (let i = 0; i < casesToRun.length; i++) {
    const tc = casesToRun[i];
    onEvent('case_start', {
      index: i + 1,
      total: casesToRun.length,
      caseId: tc.id,
      category: tc.category,
      question: tc.question
    });

    try {
      const execRes = config.engine === 'agent'
        ? await executeSandboxAgentCase(tc, config, deps)
        : await executeRAGCase(tc, config, deps);

      const ruleCheck = runRuleChecks(tc, execRes.answer);
      const judge = await judgeCase(deps.cfg, tc, execRes, ruleCheck);
      const judgeCost = judge.judgeProvider && judge.judgeProvider !== 'rule'
        ? deps.estimateCostCNY(judge.judgeProvider, judge.judgeModel, judge.judgeUsage.inputTokens, judge.judgeUsage.outputTokens)
        : 0;

      const itemCost = Number((execRes.costCNY + judgeCost).toFixed(5));
      totalCostCNY += itemCost;

      const caseResult = {
        caseId: tc.id,
        category: tc.category,
        question: tc.question,
        expectedAnswer: tc.expectedAnswer,
        sourceDoc: tc.sourceDoc || '',
        mustRefuse: Boolean(tc.mustRefuse),
        answer: execRes.answer,
        model: execRes.model,
        latencyMs: execRes.latencyMs,
        costCNY: itemCost,
        toolsUsed: execRes.toolsUsed,
        retrieved: execRes.retrieved,
        ruleCheck,
        correctness: judge.correctness,
        faithfulness: judge.faithfulness,
        passed: judge.passed,
        hallucinated: judge.hallucinated,
        rootCause: judge.rootCause,
        judgeReason: judge.judgeReason
      };

      results.push(caseResult);
      onEvent('case_done', { index: i + 1, total: casesToRun.length, result: caseResult });
    } catch (err) {
      const errResult = {
        caseId: tc.id,
        category: tc.category,
        question: tc.question,
        expectedAnswer: tc.expectedAnswer,
        sourceDoc: tc.sourceDoc || '',
        answer: `（执行出错：${err.message}）`,
        model: '--',
        latencyMs: 0,
        costCNY: 0,
        toolsUsed: [],
        retrieved: [],
        ruleCheck: { mustTotal: 0, matched: [], missing: [], keywordHitRate: 0, hasCitation: false, looksLikeRefusal: false },
        correctness: 0,
        faithfulness: 0,
        passed: false,
        hallucinated: false,
        rootCause: 'INCOMPLETE',
        judgeReason: `接口调用失败：${err.message.slice(0, 60)}`
      };
      results.push(errResult);
      onEvent('case_done', { index: i + 1, total: casesToRun.length, result: errResult });
    }
  }

  // 汇总统计指标
  const total = results.length || 1;
  const passedCount = results.filter(r => r.passed).length;
  const hallucinatedCount = results.filter(r => r.hallucinated).length;
  const avgCorrectness = Number((results.reduce((s, r) => s + r.correctness, 0) / total).toFixed(1));
  const avgFaithfulness = Number((results.reduce((s, r) => s + r.faithfulness, 0) / total).toFixed(1));
  const avgLatencyMs = Math.round(results.reduce((s, r) => s + r.latencyMs, 0) / total);

  const byCategory = {};
  for (const key of Object.keys(CATEGORY_LABELS)) {
    const sub = results.filter(r => r.category === key);
    if (sub.length) {
      byCategory[key] = {
        label: CATEGORY_LABELS[key],
        total: sub.length,
        passed: sub.filter(r => r.passed).length,
        passRate: Math.round((sub.filter(r => r.passed).length / sub.length) * 100)
      };
    }
  }

  const rootCauseCounts = {};
  for (const r of results) {
    if (!r.passed) {
      rootCauseCounts[r.rootCause] = (rootCauseCounts[r.rootCause] || 0) + 1;
    }
  }

  const runSnapshot = {
    runId,
    createdAt: new Date().toISOString(),
    config,
    summary: {
      totalCases: results.length,
      passedCount,
      failedCount: results.length - passedCount,
      passRate: Math.round((passedCount / total) * 100),
      hallucinationRate: Math.round((hallucinatedCount / total) * 100),
      avgCorrectness,
      avgFaithfulness,
      avgLatencyMs,
      totalElapsedMs: Date.now() - startedAt,
      totalCostCNY: Number(totalCostCNY.toFixed(5)),
      byCategory,
      rootCauseCounts
    },
    results
  };

  const history = loadRuns();
  history.unshift(runSnapshot);
  saveRuns(history);

  onEvent('eval_done', { run: runSnapshot });
  return runSnapshot;
}

module.exports = {
  CATEGORY_LABELS,
  ROOT_CAUSE_LABELS,
  loadCases,
  saveCases,
  resetDefaultCases,
  loadRuns,
  saveRuns,
  runEvalSuite
};
