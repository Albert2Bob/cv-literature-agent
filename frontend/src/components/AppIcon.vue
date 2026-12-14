<script setup>
defineProps({ name: String })
const paths = {
 home: 'm3 10 9-7 9 7v10h-6v-7H9v7H3z', chat: 'M4 4h16v13H9l-5 4zM8 8h8M8 12h5',
 paper: 'M6 3h8l4 4v14H6zM14 3v5h4M9 12h6M9 16h6', library: 'M4 4h5v16H4zM10 4h5v16h-5zM16 5l4-1 3 15-4 1z',
 engine: 'm12 3 9 5v8l-9 5-9-5V8zM3 8l9 5 9-5M12 13v8', plus: 'M12 5v14M5 12h14', menu: 'M4 6h16M4 12h16M4 18h16',
 arrow: 'M5 12h14m-6-6 6 6-6 6', close: 'm6 6 12 12M6 18 18 6', search: 'M16 16l5 5M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0', logout: 'M9 4H4v16h5M9 12h12m-5-5 5 5-5 5'
}
</script>
<template><svg class="app-icon-svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path :d="paths[name] || paths.chat" /></svg></template>
