<script setup>
import { useRoute } from 'vue-router'
import StartConversation from '../components/StartConversation.vue'
const route = useRoute()
</script>
<template><div class="page-content new-chat-page"><p class="eyebrow">NEW CONVERSATION</p><h1>开始一次新的探索。</h1><p class="muted">选择任务与引擎，提出你的问题。</p><StartConversation :initial-mode="route.query.mode === 'paper' ? 'paper' : 'research'" /></div></template>
