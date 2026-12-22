/**
 * Knowledge-Agent-Lab · v2.0 行动型 Agent 引擎（ReAct 循环 + Function Calling + HITL 人工审批护栏 + 多轮记忆）
 *
 * 【AI PM 架构核心透视】
 * 1. Tools（手脚）：4 个标准化工具（查知识库 / 精准计算器 / 查本地笔记 / 写 Markdown 笔记）
 * 2. Guardrails（护栏）：低风险只读工具自动执行；高风险写入工具（save_markdown_note）强制挂起，
 *    必须经前端 Human-in-the-loop 人工批准后才真正落盘！
 * 3. Memory（上下文记忆）：按 sessionId 维护多轮对话历史，并自动滑动窗口裁剪防止上下文污染。
 */

const fs = require('fs');
const path = require('path');

const NOTES_DIR = path.join(__dirname, 'workspace_notes');

// 内存会话池（短期记忆 + 挂起审批状态）
const sessions = new Map();

function ensureNotesDir() {
  if (!fs.existsSync(NOTES_DIR)) fs.mkdirSync(NOTES_DIR, { recursive: true });
}

function getOrCreateSession(sessionId) {
  const id = String(sessionId || 'default');
  if (!sessions.has(id)) {
    sessions.set(id, {
      id,
      messages: [], // OpenAI 标准对话历史（不含动态 system）
      pendingApproval: null,
      updatedAt: Date.now()
    });
  }
  const s = sessions.get(id);
  s.updatedAt = Date.now();
  return s;
}

function resetSession(sessionId) {
  sessions.delete(String(sessionId || 'default'));
}

// 防上下文污染：保留最近 N 轮有效对话，且确保不从孤立的 tool 消息开头截断
function trimSessionMessages(messages, maxMsgs = 16) {
  if (messages.length <= maxMsgs) return messages;
  let sliced = messages.slice(-maxMsgs);
  while (sliced.length && sliced[0].role !== 'user') {
    sliced.shift();
  }
  return sliced;
}

// 1. 定义 4 个标准工具（Function Calling Schema）
const TOOL_DEFINITIONS = [
  {
    name: 'search_knowledge_base',
    risk: 'low',
    label: '检索私有知识库 (Hybrid RAG)',
    description: '在用户的私有知识库中检索研报、产品参数、报价折扣、ROI 数据和排障指南。遇到需要查事实、查型号、查条款的问题时必须先调用此工具。可针对不同子主题分多次调用。',
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: '精准的检索关键词或完整问题（包含精确型号或核心业务词）' },
        topK: { type: 'number', description: '返回最相关的片段数量，默认 3，复杂问题可设为 5' }
      },
      required: ['query']
    }
  },
  {
    name: 'calculator',
    risk: 'low',
    label: '精准数学计算器',
    description: '执行精确的数学四则运算（如批量采购总价、折扣金额、毛利率、投资回收期等）。严禁心算多位数乘除，必须调用此工具保证 100% 零算术幻觉。',
    parameters: {
      type: 'object',
      properties: {
        expression: { type: 'string', description: '纯数学表达式，仅允许数字、小数点、括号和 +-*/ 运算符，例如: (1199 * 200 * 0.78) - (285 * 200)' },
        purpose: { type: 'string', description: '简短说明这步在算什么，例如：计算 200 台 Aura-Pro 折后总价' }
      },
      required: ['expression']
    }
  },
  {
    name: 'list_workspace_notes',
    risk: 'low',
    label: '查看已沉淀本地笔记',
    description: '列出 D:\\Knowledge-Agent-Lab\\workspace_notes 目录下已保存的 Markdown 笔记文件名与大小，方便了解已有沉淀或避免重名覆盖。',
    parameters: {
      type: 'object',
      properties: {},
      required: []
    }
  },
  {
    name: 'save_markdown_note',
    risk: 'high', // 高风险写磁盘操作 -> 强制触发 Human-in-the-loop 人工审批！
    label: '写入本地 Markdown 笔记',
    description: '将整理好的研报总结、报价方案或复盘报告保存为一个本地 Markdown (.md) 文件到用户的 D 盘工作区。注意：这是写文件动作，系统会自动弹窗请求用户人工审批。',
    parameters: {
      type: 'object',
      properties: {
        filename: { type: 'string', description: '英文或中文文件名，必须以 .md 结尾，不能包含路径斜杠，例如：AT-508V采购报价分析.md' },
        content: { type: 'string', description: '完整的 Markdown 笔记正文（需结构清晰、带数据出处与结论）' }
      },
      required: ['filename', 'content']
    }
  }
];

function getToolMeta(name) {
  return TOOL_DEFINITIONS.find(t => t.name === name);
}

// 2. 安全计算器实现（严格白名单正则，杜绝任意代码注入）
function safeCalculate(expr) {
  const cleaned = String(expr || '').replace(/\s+/g, '');
  if (!cleaned || !/^[0-9+\-*/().]+$/.test(cleaned)) {
    throw new Error('计算表达式包含非法字符，仅支持数字、括号和 +-*/');
  }
  if (cleaned.length > 120) throw new Error('表达式过长');
  // 经过严格字符白名单校验后安全求值
  const result = Function(`"use strict"; return (${cleaned});`)();
  if (typeof result !== 'number' || !Number.isFinite(result)) {
    throw new Error('计算结果无效（可能除以 0）');
  }
  return Number(result.toFixed(4));
}

// 3. 安全写笔记（路径锁定在 workspace_notes 目录内，严防路径穿越）
function safeSaveNote(filename, content) {
  ensureNotesDir();
  let safeName = String(filename || '未命名笔记.md').replace(/[\\/:*?"<>|]/g, '_').trim();
  if (!safeName.toLowerCase().endsWith('.md')) safeName += '.md';
  const targetPath = path.join(NOTES_DIR, safeName);
  fs.writeFileSync(targetPath, String(content || ''), 'utf8');
  return {
    saved: true,
    filename: safeName,
    fullPath: targetPath,
    bytes: Buffer.byteLength(String(content || ''), 'utf8')
  };
}

function listWorkspaceNotes() {
  ensureNotesDir();
  return fs.readdirSync(NOTES_DIR)
    .filter(f => f.endsWith('.md'))
    .map(f => {
      const fullPath = path.join(NOTES_DIR, f);
      const stat = fs.statSync(fullPath);
      return {
        filename: f,
        fullPath,
        sizeKB: Math.max(0.1, Number((stat.size / 1024).toFixed(1))),
        updatedAt: stat.mtime.toISOString(),
        preview: fs.readFileSync(fullPath, 'utf8').slice(0, 260)
      };
    })
    .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
}

// 4. 执行单个工具
async function executeTool(name, args, deps) {
  const t0 = Date.now();
  if (name === 'search_knowledge_base') {
    const query = String(args?.query || '').trim();
    const topK = Math.max(1, Math.min(6, Number(args?.topK) || 3));
    const store = deps.loadStore();
    const ret = await deps.retrieveChunks(deps.cfg, store, query, {
      mode: 'hybrid',
      topK,
      useRerank: true
    });
    const compactHits = ret.results.map((r, i) => ({
      ref: `[${i + 1}]`,
      source: `${r.docName} #块${r.chunkIndex + 1}`,
      rerankScore: r.rerankScore ?? null,
      text: r.text
    }));
    return {
      ok: true,
      elapsedMs: Date.now() - t0,
      summary: `命中 ${compactHits.length} 条片段（${ret.meta.effectiveMode}${ret.meta.rerankApplied ? '+Rerank' : ''}）`,
      data: { query, hits: compactHits, totalSearched: ret.meta.totalChunksSearched }
    };
  }

  if (name === 'calculator') {
    const val = safeCalculate(args?.expression);
    return {
      ok: true,
      elapsedMs: Date.now() - t0,
      summary: `${args?.expression} = ${val}`,
      data: { expression: args?.expression, purpose: args?.purpose || '', result: val }
    };
  }

  if (name === 'list_workspace_notes') {
    const list = listWorkspaceNotes();
    return {
      ok: true,
      elapsedMs: Date.now() - t0,
      summary: `当前工作区共有 ${list.length} 篇本地笔记`,
      data: { notes: list.map(x => ({ filename: x.filename, sizeKB: x.sizeKB })) }
    };
  }

  if (name === 'save_markdown_note') {
    const info = safeSaveNote(args?.filename, args?.content);
    return {
      ok: true,
      elapsedMs: Date.now() - t0,
      summary: `已安全写入 D 盘：${info.filename} (${info.bytes} 字节)`,
      data: info
    };
  }

  throw new Error(`未知工具：${name}`);
}

// 5. 调用具备原生 Function Calling 的大模型（优先 DeepSeek，异常自动降级 Gemini）
const AGENT_SYSTEM_PROMPT = `你是一位专业、严谨且行动导向的「私域研报与知识库行动型 Agent」。

【你的工作法则（ReAct 范式）】
1. **先思考再行动**：遇到涉及具体产品参数、价格折扣、ROI、行业条款的问题，必须先调用 search_knowledge_base 查私有知识库，严禁凭空编造！如果问题涉及多个实体或对比，请分步骤或并行多次检索。
2. **绝不心算**：凡是涉及总价、折扣、毛利、差额、回收期等数字计算，必须调用 calculator 工具算出精确值，杜绝算术幻觉。
3. **写文件必走护栏**：当用户要求将总结/报告/方案保存为笔记文件时，调用 save_markdown_note 工具；系统会自动弹出人工确认框让用户审阅批准。如果用户拒绝了写文件，请礼貌尊重决定，改为直接在回复中输出完整内容。
4. **严格防幻觉与溯源**：若私有知识库检索不到相关信息，必须如实告知“知识库未提及”，禁止瞎编或越权承诺。最终回复结构清晰、结论先行，标明数据来源文档名。`;

async function callDeepSeekWithTools(cfg, messages) {
  const url = `${cfg.DEEPSEEK_BASE_URL.replace(/\/$/, '')}/chat/completions`;
  const openAITools = TOOL_DEFINITIONS.map(t => ({
    type: 'function',
    function: { name: t.name, description: t.description, parameters: t.parameters }
  }));

  const res = await fetch(url, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${cfg.DEEPSEEK_API_KEY}`
    },
    body: JSON.stringify({
      model: cfg.DEEPSEEK_MODEL,
      temperature: 0.2,
      tools: openAITools,
      tool_choice: 'auto',
      messages: [{ role: 'system', content: AGENT_SYSTEM_PROMPT }, ...messages]
    })
  });

  if (!res.ok) throw new Error(`DeepSeek Agent HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
  const json = await res.json();
  const msg = json?.choices?.[0]?.message || {};
  const usage = json?.usage ? {
    inputTokens: json.usage.prompt_tokens || 0,
    outputTokens: json.usage.completion_tokens || 0
  } : { inputTokens: 0, outputTokens: 0 };

  return {
    provider: 'deepseek',
    model: cfg.DEEPSEEK_MODEL,
    content: msg.content || '',
    toolCalls: (msg.tool_calls || []).map(tc => ({
      id: tc.id || ('tc_' + Date.now() + '_' + Math.random().toString(36).slice(2, 6)),
      name: tc.function?.name,
      arguments: safeParseArgs(tc.function?.arguments)
    })),
    usage
  };
}

// Gemini Function Calling 适配（作为 DeepSeek 不可用时的容灾备用大脑）
function toGeminiContents(messages) {
  const contents = [];
  const toolIdToName = new Map();

  for (const m of messages) {
    if (m.role === 'user') {
      contents.push({ role: 'user', parts: [{ text: m.content }] });
    } else if (m.role === 'assistant') {
      const parts = [];
      if (m.content) parts.push({ text: m.content });
      for (const tc of (m.tool_calls || [])) {
        toolIdToName.set(tc.id, tc.function.name);
        parts.push({
          functionCall: {
            name: tc.function.name,
            args: safeParseArgs(tc.function.arguments)
          }
        });
      }
      if (parts.length) contents.push({ role: 'model', parts });
    } else if (m.role === 'tool') {
      const fnName = m.name || toolIdToName.get(m.tool_call_id) || 'tool';
      let respObj = {};
      try { respObj = JSON.parse(m.content); } catch (_) { respObj = { output: m.content }; }
      const part = { functionResponse: { name: fnName, response: respObj } };
      // 合并连续的 functionResponse 到同一个 user turn
      const last = contents[contents.length - 1];
      if (last && last.role === 'user' && last.parts[0]?.functionResponse) {
        last.parts.push(part);
      } else {
        contents.push({ role: 'user', parts: [part] });
      }
    }
  }
  return contents;
}

async function callGeminiWithTools(cfg, model, messages) {
  const url = `${cfg.GEMINI_BASE_URL.replace(/\/$/, '')}/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(cfg.GEMINI_API_KEY)}`;
  const decls = TOOL_DEFINITIONS.map(t => ({
    name: t.name,
    description: t.description,
    parameters: t.parameters
  }));

  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      system_instruction: { parts: [{ text: AGENT_SYSTEM_PROMPT }] },
      contents: toGeminiContents(messages),
      tools: [{ functionDeclarations: decls }],
      generationConfig: { temperature: 0.2 }
    })
  });

  if (!res.ok) throw new Error(`Gemini ${model} Agent HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
  const json = await res.json();
  const parts = json?.candidates?.[0]?.content?.parts || [];
  let text = '';
  const toolCalls = [];

  for (const p of parts) {
    if (p.text) text += p.text;
    if (p.functionCall) {
      toolCalls.push({
        id: 'gem_tc_' + Date.now() + '_' + Math.random().toString(36).slice(2, 6),
        name: p.functionCall.name,
        arguments: p.functionCall.args || {}
      });
    }
  }

  const usage = json?.usageMetadata ? {
    inputTokens: json.usageMetadata.promptTokenCount || 0,
    outputTokens: json.usageMetadata.candidatesTokenCount || 0
  } : { inputTokens: 0, outputTokens: 0 };

  return { provider: 'gemini', model, content: text, toolCalls, usage };
}

function safeParseArgs(raw) {
  if (typeof raw === 'object' && raw !== null) return raw;
  try { return JSON.parse(raw || '{}'); } catch (_) { return {}; }
}

async function thinkNextStep(cfg, messages) {
  const attempts = [];
  if (cfg.hasDeepSeek) attempts.push(() => callDeepSeekWithTools(cfg, messages));
  if (cfg.hasGemini) {
    attempts.push(() => callGeminiWithTools(cfg, cfg.GEMINI_PRIMARY_MODEL, messages));
    if (cfg.GEMINI_FALLBACK_MODEL && cfg.GEMINI_FALLBACK_MODEL !== cfg.GEMINI_PRIMARY_MODEL) {
      attempts.push(() => callGeminiWithTools(cfg, cfg.GEMINI_FALLBACK_MODEL, messages));
    }
  }
  if (!attempts.length) throw new Error('请在 .env 中填入 DEEPSEEK_API_KEY 或 GEMINI_API_KEY');

  let lastErr = null;
  for (const fn of attempts) {
    try { return await fn(); }
    catch (e) { lastErr = e; }
  }
  throw lastErr || new Error('所有 Agent 模型通道均调用失败');
}

// 6. 核心 ReAct 推进循环（支持在遇到高风险工具时挂起等待人工审批，批准后从断点无缝续跑！）
async function runReActLoop(session, deps, sendSSE) {
  const MAX_STEPS = 6;
  const startedAt = Date.now();
  let totalIn = 0, totalOut = 0;
  let lastModel = '', lastProvider = '';

  for (let step = 1; step <= MAX_STEPS; step++) {
    sendSSE('step_think', { step, message: `第 ${step} 轮思考：Agent 正在判断是否需要调用工具...` });

    const stepT0 = Date.now();
    const res = await thinkNextStep(deps.cfg, session.messages);
    totalIn += res.usage.inputTokens;
    totalOut += res.usage.outputTokens;
    lastModel = res.model;
    lastProvider = res.provider;

    // 存入 assistant 消息（标准 OpenAI 格式）
    const assistantMsg = { role: 'assistant', content: res.content || '' };
    if (res.toolCalls.length) {
      assistantMsg.tool_calls = res.toolCalls.map(tc => ({
        id: tc.id,
        type: 'function',
        function: { name: tc.name, arguments: JSON.stringify(tc.arguments || {}) }
      }));
    }
    session.messages.push(assistantMsg);

    // 情况 A：Agent 认为信息已足够，给出最终回答
    if (!res.toolCalls.length) {
      session.messages = trimSessionMessages(session.messages);
      const totalMs = Date.now() - startedAt;
      sendSSE('final', {
        answer: res.content,
        model: lastModel,
        provider: lastProvider,
        steps: step,
        totalMs,
        memoryCount: session.messages.length,
        usage: { inputTokens: totalIn, outputTokens: totalOut },
        costCNY: deps.estimateCostCNY(lastProvider, lastModel, totalIn, totalOut)
      });
      return;
    }

    // 情况 B：Agent 决定调用一个或多个工具
    if (res.content) {
      sendSSE('thought_text', { step, text: res.content });
    }

    for (let idx = 0; idx < res.toolCalls.length; idx++) {
      const tc = res.toolCalls[idx];
      const meta = getToolMeta(tc.name);

      // 安全护栏检查：高风险工具（如写文件）强制暂停并请求 Human-in-the-loop 人工审批！
      if (meta && meta.risk === 'high') {
        const remainingCalls = res.toolCalls.slice(idx + 1);
        session.pendingApproval = {
          toolCall: tc,
          remainingCalls,
          step
        };
        sendSSE('approval_required', {
          step,
          sessionId: session.id,
          toolCallId: tc.id,
          toolName: tc.name,
          toolLabel: meta.label,
          risk: 'high',
          arguments: tc.arguments,
          elapsedMs: Date.now() - stepT0
        });
        return; // 优雅挂起，等待用户调用 /api/agent/approve 续跑！
      }

      // 低风险工具：自动执行并实时推送结果给前端 Tracing 面板
      sendSSE('tool_call', {
        step,
        toolName: tc.name,
        toolLabel: meta ? meta.label : tc.name,
        arguments: tc.arguments
      });

      let toolOutput;
      try {
        toolOutput = await executeTool(tc.name, tc.arguments, deps);
      } catch (err) {
        toolOutput = { ok: false, summary: `工具执行失败：${err.message}`, error: err.message };
      }

      sendSSE('tool_result', {
        step,
        toolName: tc.name,
        toolLabel: meta ? meta.label : tc.name,
        ok: toolOutput.ok,
        summary: toolOutput.summary,
        elapsedMs: toolOutput.elapsedMs || 0,
        data: toolOutput.data || { error: toolOutput.error }
      });

      session.messages.push({
        role: 'tool',
        tool_call_id: tc.id,
        name: tc.name,
        content: JSON.stringify(toolOutput.ok ? toolOutput.data : { error: toolOutput.error })
      });
    }
  }

  sendSSE('final', {
    answer: '已达到单轮最大工具调用步数（6 步），为防止死循环与成本失控，安全护栏已自动终止本次规划。',
    model: lastModel,
    provider: lastProvider,
    steps: MAX_STEPS,
    totalMs: Date.now() - startedAt,
    memoryCount: session.messages.length,
    usage: { inputTokens: totalIn, outputTokens: totalOut },
    costCNY: deps.estimateCostCNY(lastProvider, lastModel, totalIn, totalOut)
  });
}

// 7. 人工审批后无缝续跑
async function resumeAfterApproval(sessionId, approved, rejectReason, deps, sendSSE) {
  const session = getOrCreateSession(sessionId);
  const pending = session.pendingApproval;
  if (!pending) {
    sendSSE('error', { message: '当前没有等待审批的操作（可能已处理或已过期）' });
    return;
  }

  const { toolCall: tc, remainingCalls, step } = pending;
  const meta = getToolMeta(tc.name);
  session.pendingApproval = null;

  if (approved) {
    sendSSE('approval_resolved', { approved: true, toolName: tc.name, toolLabel: meta?.label || tc.name });
    let toolOutput;
    try {
      toolOutput = await executeTool(tc.name, tc.arguments, deps);
    } catch (err) {
      toolOutput = { ok: false, summary: `写入失败：${err.message}`, error: err.message };
    }
    sendSSE('tool_result', {
      step,
      toolName: tc.name,
      toolLabel: meta?.label || tc.name,
      ok: toolOutput.ok,
      summary: toolOutput.summary,
      elapsedMs: toolOutput.elapsedMs || 0,
      data: toolOutput.data || { error: toolOutput.error }
    });
    session.messages.push({
      role: 'tool',
      tool_call_id: tc.id,
      name: tc.name,
      content: JSON.stringify(toolOutput.ok ? toolOutput.data : { error: toolOutput.error })
    });
  } else {
    const reason = rejectReason || '用户在人工审批环节拒绝了本次写入磁盘操作';
    sendSSE('approval_resolved', { approved: false, toolName: tc.name, toolLabel: meta?.label || tc.name, reason });
    session.messages.push({
      role: 'tool',
      tool_call_id: tc.id,
      name: tc.name,
      content: JSON.stringify({ rejected_by_human: true, reason })
    });
  }

  // 若同一轮还剩余其他工具调用，补齐执行
  for (const rtc of (remainingCalls || [])) {
    const rmeta = getToolMeta(rtc.name);
    let rOut;
    try { rOut = await executeTool(rtc.name, rtc.arguments, deps); }
    catch (err) { rOut = { ok: false, error: err.message, summary: err.message }; }
    sendSSE('tool_result', {
      step,
      toolName: rtc.name,
      toolLabel: rmeta?.label || rtc.name,
      ok: rOut.ok,
      summary: rOut.summary,
      data: rOut.data || { error: rOut.error }
    });
    session.messages.push({
      role: 'tool',
      tool_call_id: rtc.id,
      name: rtc.name,
      content: JSON.stringify(rOut.ok ? rOut.data : { error: rOut.error })
    });
  }

  // 继续 ReAct 循环，让 Agent 汇总最终回复
  await runReActLoop(session, deps, sendSSE);
}

module.exports = {
  TOOL_DEFINITIONS,
  safeCalculate,
  getOrCreateSession,
  resetSession,
  listWorkspaceNotes,
  runReActLoop,
  resumeAfterApproval
};
