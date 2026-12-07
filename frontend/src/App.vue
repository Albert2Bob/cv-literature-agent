<script setup>
import { computed } from 'vue'
import { useRoute } from 'vue-router'
import AppShell from './components/AppShell.vue'
const route = useRoute()
const publicPage = computed(() => ['Login', 'Register'].includes(route.name))
</script>

<template>
  <router-view v-if="publicPage" />
  <AppShell v-else><router-view :key="route.fullPath" /></AppShell>
</template>

<style>
* {
  box-sizing: border-box;
}

html, body {
  width: 100%;
  min-height: 100%;
  overflow-x: hidden;
}

#app {
  width: 100%;
  min-height: 100vh;
}
</style>
