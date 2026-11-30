<template>
  <div class="engine-switcher" :class="[size]">
    <span v-if="label" class="switcher-label">{{ label }}</span>
    <button
      v-for="engine in ENGINES"
      :key="engine.key"
      type="button"
      class="engine-chip"
      :class="[engine.accent, { active: engine.key === current }]"
      :aria-pressed="engine.key === current"
      :title="`切换到 ${engine.name}（每个引擎的会话历史互相独立）`"
      @click="select(engine)"
    >
      <svg class="chip-icon" viewBox="0 0 24 24" aria-hidden="true">
        <path :d="engine.icon" />
      </svg>
      <span class="chip-text">{{ engine.shortName }}</span>
    </button>
  </div>
</template>

<script setup>
/**
 * 引擎切换器（胶囊按钮组）
 *
 * 设计取舍：
 *   - 用「胶囊」而不是下拉框：四个引擎是平级关系，一眼能看到全部选项，
 *     比「点开下拉才知道有哪几个」更有探索感，也让引擎切换这件事本身被看见。
 *   - 点击后跳到该引擎的**会话列表**而不是在当前会话里原地切换：
 *     每条会话在数据库里带 chat_type，原地切会污染历史；
 *     跳列表则天然表达「每个引擎有自己的一串对话」。
 */
import { useRouter } from 'vue-router'
import { ENGINES } from '../engines'

const props = defineProps({
  current: { type: String, default: '' },
  label: { type: String, default: '' },
  size: { type: String, default: 'md' } // md | sm
})

const router = useRouter()

function select(engine) {
  if (engine.key === props.current) return
  router.push(engine.route)
}
</script>

<style scoped>
.engine-switcher {
  display: flex;
  align-items: center;
  gap: 6px;
  overflow-x: auto;
  scrollbar-width: none;
  max-width: 100%;
}
.engine-switcher::-webkit-scrollbar { display: none; }

.switcher-label {
  flex: 0 0 auto;
  margin-right: 4px;
  color: var(--subtle);
  font-size: 11px;
  font-weight: 650;
  letter-spacing: .08em;
  text-transform: uppercase;
}

.engine-chip {
  display: inline-flex;
  flex: 0 0 auto;
  align-items: center;
  gap: 6px;
  height: 34px;
  padding: 0 13px;
  color: var(--muted);
  background: #fff;
  border: 1px solid var(--line);
  border-radius: 999px;
  cursor: pointer;
  font-size: 13px;
  font-weight: 600;
  white-space: nowrap;
  transition: color .16s ease, background .16s ease, border-color .16s ease, box-shadow .16s ease;
}
.engine-chip:hover { color: var(--ink); border-color: #c4d3e6; background: #f8fbff; }
.engine-chip:focus-visible { outline: 3px solid rgba(23,105,232,.2); outline-offset: 2px; }

.chip-icon {
  width: 16px;
  height: 16px;
  fill: none;
  stroke: currentColor;
  stroke-width: 1.7;
  stroke-linecap: round;
  stroke-linejoin: round;
}

/* 当前引擎：主题色描边 + 浅底 */
.engine-chip.active.chain { color: #0b7f6f; background: #e8f7f3; border-color: #9fded2; }
.engine-chip.active.react { color: var(--primary); background: #eaf2ff; border-color: #a9c8f5; }
.engine-chip.active.tool { color: #5b3fc4; background: #f1ecff; border-color: #c5b4f2; }
.engine-chip.active.code { color: #b1560a; background: #fff2e4; border-color: #f0c79a; }

.size-sm .engine-chip { height: 30px; padding: 0 11px; font-size: 12px; }
.size-sm .chip-icon { width: 14px; height: 14px; }

@media (max-width: 640px) {
  .engine-switcher { gap: 5px; }
  .engine-chip { height: 32px; padding: 0 11px; font-size: 12px; }
  .chip-text { font-size: 12px; }
  .switcher-label { display: none; }
}
</style>
