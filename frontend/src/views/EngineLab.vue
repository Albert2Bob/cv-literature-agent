<template>
  <div class="lab-page">
    <header class="app-brand-bar">
      <div class="brand-lockup">
        <strong class="brand-mark">AI</strong>
        <span class="brand-name">AI 科研问答系统</span>
      </div>
      <div class="profile-summary">
        <span class="profile-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24"><circle cx="12" cy="8" r="3" /><path d="M5.5 19c.8-3.3 3-5 6.5-5s5.7 1.7 6.5 5" /></svg>
        </span>
        <span>{{ nickname }}</span>
      </div>
    </header>

    <main class="lab-main">
      <button class="back-link" type="button" @click="goHome">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m15 18-6-6 6-6" /></svg>
        返回首页
      </button>

      <section class="hero">
        <p class="eyebrow">Agent Engine Lab</p>
        <h1>四条引擎，同一个科研助理</h1>
        <p class="hero-sub">
          同一批工具、同一套知识库，换一种「模型怎么行动」的方式。
          从最轻的 Chain 直连，到能写 Python 编排工具链的 CodeAgent —— 按任务复杂度选引擎，
          也可以拿同一个问题在四条引擎上横评。
        </p>
        <div class="hero-meta">
          <span class="meta-pill">4 条引擎</span>
          <span class="meta-pill">2 个引擎家族</span>
          <span class="meta-pill">共享同一批工具</span>
          <span class="meta-pill meta-model">{{ model || 'deepseek-chat' }}</span>
        </div>
      </section>

      <p v-if="loadError" class="load-error">
        引擎目录接口暂不可用（{{ loadError }}），下面展示的是内置说明。
      </p>

      <section v-for="group in groups" :key="group.family" class="engine-group">
        <div class="group-head">
          <h2>{{ group.label }}</h2>
          <p>{{ group.hint }}</p>
        </div>

        <div class="engine-grid">
          <article
            v-for="engine in group.engines"
            :key="engine.key"
            class="engine-card"
            :class="[engine.accent, { disabled: engine.available === false }]"
            role="button"
            tabindex="0"
            @click="enter(engine)"
            @keydown.enter="enter(engine)"
            @keydown.space.prevent="enter(engine)"
          >
            <div class="card-top">
              <span class="engine-icon">
                <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="engine.icon" /></svg>
              </span>
              <span v-if="engine.badge" class="engine-badge">{{ engine.badge }}</span>
            </div>

            <h3 class="engine-name">{{ engine.name }}</h3>
            <p class="engine-tagline">{{ engine.tagline }}</p>
            <p class="engine-desc">{{ engine.description }}</p>

            <div class="mechanism">
              <span class="mechanism-label">执行链路</span>
              <code>{{ engine.mechanism }}</code>
            </div>

            <div class="card-columns">
              <div class="col">
                <span class="col-title">优势</span>
                <ul>
                  <li v-for="item in engine.strengths" :key="item">{{ item }}</li>
                </ul>
              </div>
              <div class="col">
                <span class="col-title">适合</span>
                <ul>
                  <li v-for="item in engine.use_cases" :key="item">{{ item }}</li>
                </ul>
              </div>
            </div>

            <div class="card-foot">
              <span class="tools-hint">{{ engine.tools_hint }}</span>
              <span v-if="engine.available === false" class="unavailable">{{ engine.unavailable_reason }}</span>
              <span v-else class="enter-link">进入对话 <em>→</em></span>
            </div>
          </article>
        </div>
      </section>

      <section class="compare">
        <div class="group-head">
          <h2>怎么选：四条引擎对照表</h2>
          <p>同一张表也解释了为什么「代码作为动作语言」在复杂任务上更省步数。</p>
        </div>
        <div class="table-scroll">
          <table>
            <thead>
              <tr>
                <th>维度</th>
                <th class="th-chain">Chain 直连</th>
                <th class="th-react">ReAct 文本动作</th>
                <th class="th-tool">ToolCallingAgent</th>
                <th class="th-code">CodeAgent</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>动作形式</td>
                <td>无（纯文本回答）</td>
                <td>Thought / Action 文本</td>
                <td>结构化 tool_calls</td>
                <td>一段 Python 程序</td>
              </tr>
              <tr>
                <td>每轮能调几个工具</td>
                <td>0</td>
                <td>通常 1 个</td>
                <td>1 个或多个（并行）</td>
                <td>任意（循环 / 条件 / 组合）</td>
              </tr>
              <tr>
                <td>结束方式</td>
                <td>一次生成即结束</td>
                <td><code>Final Answer:</code> 文本</td>
                <td><code>final_answer</code> 工具</td>
                <td><code>final_answer()</code> 调用</td>
              </tr>
              <tr>
                <td>记忆结构</td>
                <td>无（只带对话历史）</td>
                <td>拼接的 scratchpad 字符串</td>
                <td>结构化 Step 列表</td>
                <td>Step 列表 + 代码 / 变量</td>
              </tr>
              <tr>
                <td>中间计算</td>
                <td>靠模型心算</td>
                <td>调 <code>calc</code> 工具</td>
                <td>调 <code>calc</code> 工具</td>
                <td>直接写表达式算</td>
              </tr>
              <tr>
                <td>典型场景</td>
                <td>概念讲解、翻译</td>
                <td>单工具问答、检索</td>
                <td>多工具串联、结构化检索</td>
                <td>方法对比矩阵、实验方案</td>
              </tr>
              <tr>
                <td>成本 / 延迟</td>
                <td>最低</td>
                <td>低</td>
                <td>中</td>
                <td>中高（步数通常更少）</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="compare-note">
          提示：四条引擎共用 <code>get_time / calc / gpu_status / cv_rag_search / 技能工具 / MCP 检索</code>
          这一批工具，切换引擎后可以直接用同一个问题对比「步数、工具调用准确率与答案质量」。
        </p>
      </section>
    </main>

    <AppFooter />
  </div>
</template>

<script setup>
import { computed, onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import { useHead } from '@vueuse/head'
import AppFooter from '../components/AppFooter.vue'
import { listEngines } from '../api'
import { ENGINES } from '../engines'

useHead({
  title: 'Agent 引擎实验室 - AI 科研问答系统',
  meta: [
    {
      name: 'description',
      content: 'Agent 引擎实验室：对比 Chain、ReAct、ToolCallingAgent 与 CodeAgent 四条引擎，按任务复杂度选择最合适的科研智能体'
    },
    {
      name: 'keywords',
      content: 'Agent引擎,CodeAgent,ToolCallingAgent,ReAct,MultiStepAgent,LangChain,smolagents,AI科研助手'
    }
  ]
})

const router = useRouter()
const nickname = computed(() => {
  try {
    return JSON.parse(localStorage.getItem('user') || '{}').nickname || '研究者'
  } catch {
    return '研究者'
  }
})

// 后端返回的完整目录；接口失败时用本地兜底，保证页面仍可用
const catalog = ref([])
const loadError = ref('')
const model = ref('')

const FALLBACK = {
  chain: {
    description: 'LangChain LCEL 组合，一次模型调用直接流式回答，没有工具与循环。',
    mechanism: 'Prompt → LLM → 文本流',
    strengths: ['首字延迟最低', '成本最省'],
    use_cases: ['术语解释', '段落翻译'],
    tools_hint: '无工具',
    badge: '最快'
  },
  react: {
    description: 'LangChain AgentExecutor + ReAct 模板，模型用文本写出动作，框架解析后执行工具。',
    mechanism: 'Prompt → LLM → 解析 → 工具 → 观察 → 循环',
    strengths: ['实现简单', '可解释'],
    use_cases: ['单工具问答', '知识库检索'],
    tools_hint: '全部工具（单字符串输入）',
    badge: '基线'
  },
  tool_calling: {
    description: '手写多步循环 + 原生 function calling，参数结构化，不再依赖文本格式。',
    mechanism: 'Memory → LLM(tool_calls) → 工具 → 记忆 → 循环',
    strengths: ['参数结构化', '步骤可回放'],
    use_cases: ['多工具串联', '论文检索'],
    tools_hint: '全部工具（JSON Schema）',
    badge: '推荐'
  },
  code: {
    description: '让模型写 Python 来编排工具、处理结果、控制流程，最后用 final_answer() 提交。',
    mechanism: 'Memory → LLM(Thought+Code) → 执行器 → Observation → 循环',
    strengths: ['一次编排多个工具', '复杂任务步数更少'],
    use_cases: ['方法对比矩阵', '实验方案'],
    tools_hint: '全部工具（Python 函数）',
    badge: '最强编排'
  }
}

const engines = computed(() => {
  const source = catalog.value.length ? catalog.value : ENGINES
  return source.map((item) => {
    const local = ENGINES.find(e => e.key === item.key) || item
    const fallback = FALLBACK[item.key] || {}
    return {
      key: item.key,
      name: item.name || local.name,
      accent: local.accent || item.family,
      icon: local.icon || 'M4 12h16',
      family: item.family,
      tagline: item.tagline || '',
      badge: item.badge || '',
      description: item.description || fallback.description || '',
      mechanism: item.mechanism || fallback.mechanism || '',
      strengths: item.strengths || fallback.strengths || [],
      use_cases: item.use_cases || fallback.use_cases || [],
      tools_hint: item.tools_hint || fallback.tools_hint || '',
      available: item.available !== false,
      unavailable_reason: item.unavailable_reason || ''
    }
  })
})

const groups = computed(() => [
  {
    family: 'langchain',
    label: 'LangChain 引擎',
    hint: '复用现成的 Chain 与 ReAct AgentExecutor：上手快、行为稳，适合作为对照基线。',
    engines: engines.value.filter(e => e.family === 'langchain')
  },
  {
    family: 'multistep',
    label: 'MultiStepAgent 引擎',
    hint: '手写多步循环（借鉴 smolagents）：记忆可回放、工具协议统一，动作可以是 JSON 也可以是 Python。',
    engines: engines.value.filter(e => e.family === 'multistep')
  }
].filter(group => group.engines.length))

// 卡片里的工具数是运行期才知道的（MCP 可能离线），这里不做展示；
// 只在 hero 里说明「四条引擎共享同一批工具」。
onMounted(async () => {
  try {
    const res = await listEngines()
    catalog.value = res.data || []
    model.value = res.model || ''
  } catch (error) {
    loadError.value = error?.message || '网络异常'
  }
})

function enter(engine) {
  if (engine.available === false) return
  router.push(`/engines/${engine.key}`)
}

function goHome() {
  router.push('/')
}
</script>

<style scoped>
.lab-page {
  min-height: 100vh;
  background:
    radial-gradient(circle at 50% 0%, rgba(23, 105, 232, 0.07), transparent 34rem),
    var(--canvas);
}

.lab-main {
  width: min(1180px, calc(100% - 48px));
  margin: 0 auto;
  padding: 28px 0 90px;
}

.back-link {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 8px 10px 8px 4px;
  color: var(--muted);
  background: transparent;
  border: 0;
  border-radius: 8px;
  cursor: pointer;
  font-size: 13px;
  font-weight: 550;
}
.back-link:hover { color: var(--ink); }
.back-link svg { width: 18px; height: 18px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; }

/* ---------- hero ---------- */
.hero { max-width: 780px; padding: 22px 0 34px; }
.eyebrow {
  margin: 0 0 14px;
  color: var(--primary);
  font-size: 12px;
  font-weight: 700;
  letter-spacing: .18em;
  text-transform: uppercase;
}
.hero h1 {
  margin: 0 0 16px;
  color: var(--ink);
  font-size: clamp(2.1rem, 4.2vw, 3.3rem);
  font-weight: 750;
  line-height: 1.12;
  letter-spacing: -.045em;
}
.hero-sub {
  margin: 0 0 22px;
  color: var(--muted);
  font-size: 15px;
  line-height: 1.8;
}
.hero-meta { display: flex; flex-wrap: wrap; gap: 8px; }
.meta-pill {
  padding: 6px 11px;
  color: #2c4a72;
  background: #fff;
  border: 1px solid var(--line);
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
}
.meta-model { color: #1769e8; background: #eef5ff; border-color: #cfe0fa; }

.load-error {
  margin: 0 0 24px;
  padding: 12px 14px;
  color: #8a5a00;
  background: #fff8e8;
  border: 1px solid #f2dfae;
  border-radius: 10px;
  font-size: 13px;
}

/* ---------- 分组 ---------- */
.engine-group { margin-bottom: 46px; }
.group-head { margin-bottom: 18px; }
.group-head h2 {
  margin: 0 0 6px;
  color: var(--ink);
  font-size: 19px;
  font-weight: 700;
  letter-spacing: -.02em;
}
.group-head p { margin: 0; color: var(--muted); font-size: 13.5px; line-height: 1.7; }

.engine-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 18px;
}

.engine-card {
  display: flex;
  flex-direction: column;
  padding: 26px 26px 20px;
  background: #fff;
  border: 1px solid var(--line);
  border-top: 3px solid var(--line);
  border-radius: 16px;
  box-shadow: var(--shadow-sm);
  cursor: pointer;
  transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
}
.engine-card:hover { transform: translateY(-3px); box-shadow: var(--shadow-md); }
.engine-card:focus-visible { outline: 3px solid rgba(23, 105, 232, .22); outline-offset: 2px; }
.engine-card.chain { border-top-color: #0f9f98; }
.engine-card.react { border-top-color: var(--primary); }
.engine-card.tool { border-top-color: #7c5ce5; }
.engine-card.code { border-top-color: #ef8b2c; }
.engine-card.disabled { cursor: not-allowed; opacity: .62; }
.engine-card.disabled:hover { transform: none; box-shadow: var(--shadow-sm); }

.card-top { display: flex; align-items: center; justify-content: space-between; margin-bottom: 18px; }
.engine-icon {
  display: grid;
  width: 48px;
  height: 48px;
  place-items: center;
  border-radius: 13px;
}
.engine-icon svg { width: 24px; height: 24px; fill: none; stroke: currentColor; stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; }
.chain .engine-icon { color: #087f79; background: #e8f7f5; }
.react .engine-icon { color: #155ecf; background: #eaf2ff; }
.tool .engine-icon { color: #6543c5; background: #f0ecff; }
.code .engine-icon { color: #b1560a; background: #fff2e4; }

.engine-badge {
  padding: 4px 10px;
  color: #4b5b72;
  background: #f4f7fb;
  border: 1px solid var(--line);
  border-radius: 999px;
  font-size: 11px;
  font-weight: 650;
}

.engine-name { margin: 0 0 6px; color: var(--ink); font-size: 21px; font-weight: 720; letter-spacing: -.025em; }
.engine-tagline { margin: 0 0 12px; color: #2f4a70; font-size: 13.5px; font-weight: 600; }
.engine-desc { margin: 0 0 16px; color: var(--muted); font-size: 13.5px; line-height: 1.75; }

.mechanism {
  display: flex;
  flex-direction: column;
  gap: 5px;
  margin-bottom: 16px;
  padding: 11px 13px;
  background: #f8fafd;
  border: 1px dashed #d8e2ee;
  border-radius: 10px;
}
.mechanism-label { color: var(--subtle); font-size: 10.5px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; }
.mechanism code {
  color: #36506f;
  font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
  font-size: 12px;
  line-height: 1.6;
  white-space: pre-wrap;
}

.card-columns { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 18px; }
.col-title { display: block; margin-bottom: 6px; color: var(--subtle); font-size: 10.5px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; }
.col ul { margin: 0; padding: 0; list-style: none; }
.col li {
  position: relative;
  padding-left: 13px;
  margin-bottom: 4px;
  color: #4d5f78;
  font-size: 12.5px;
  line-height: 1.6;
}
.col li::before {
  content: "";
  position: absolute;
  top: 8px;
  left: 2px;
  width: 4px;
  height: 4px;
  border-radius: 50%;
  background: #9fb3cc;
}

.card-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-top: auto;
  padding-top: 14px;
  border-top: 1px solid #eef2f8;
}
.tools-hint { color: var(--subtle); font-size: 11.5px; }
.enter-link { color: var(--primary); font-size: 13px; font-weight: 650; }
.enter-link em { font-style: normal; margin-left: 2px; transition: margin .18s ease; }
.engine-card:hover .enter-link em { margin-left: 6px; }
.chain .enter-link { color: #0b7f6f; }
.tool .enter-link { color: #5b3fc4; }
.code .enter-link { color: #b1560a; }
.unavailable { color: #a33a43; font-size: 11.5px; font-weight: 600; }

/* ---------- 对照表 ---------- */
.compare { margin-top: 10px; }
.table-scroll { overflow-x: auto; background: #fff; border: 1px solid var(--line); border-radius: 14px; box-shadow: var(--shadow-sm); }
table { width: 100%; min-width: 760px; border-collapse: collapse; font-size: 13px; }
th, td { padding: 13px 16px; text-align: left; border-bottom: 1px solid #eef2f8; vertical-align: top; }
thead th { color: var(--ink); font-size: 12.5px; font-weight: 700; background: #f8fafd; white-space: nowrap; }
.th-chain { color: #087f79 !important; }
.th-react { color: #155ecf !important; }
.th-tool { color: #6543c5 !important; }
.th-code { color: #b1560a !important; }
tbody td:first-child { color: var(--muted); font-weight: 600; white-space: nowrap; }
tbody tr:last-child td { border-bottom: 0; }
tbody tr:nth-child(even) { background: #fcfdff; }
td code {
  color: #174f9c;
  background: #eef4fd;
  padding: 1px 5px;
  border-radius: 5px;
  font-size: 11.5px;
  font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
}
.compare-note { margin: 14px 0 0; color: var(--muted); font-size: 12.5px; line-height: 1.8; }
.compare-note code { color: #174f9c; background: #eef4fd; padding: 1px 5px; border-radius: 5px; font-size: 11.5px; }

@media (max-width: 860px) {
  .engine-grid { grid-template-columns: 1fr; }
  .lab-main { width: calc(100% - 32px); padding-bottom: 56px; }
  .hero { padding: 14px 0 26px; }
  .engine-card { padding: 22px 20px 18px; }
  .card-columns { gap: 12px; }
}
</style>
