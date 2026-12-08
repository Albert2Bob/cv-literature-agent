<template>
  <div class="auth-container">
    <div class="auth-card">
      <div class="auth-header">
        <div class="logo-area">
          <div class="logo-icon">AI</div>
        </div>
        <h2 class="auth-title">登录</h2>
        <p class="auth-desc">登录 AI 科研问答系统</p>
      </div>

      <form class="auth-form" @submit.prevent="handleLogin">
        <div class="input-group">
          <label class="input-label">账号</label>
          <div class="input-wrapper">
            <span class="input-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><circle cx="12" cy="8" r="3"/><path d="M5.5 19c.8-3.3 3-5 6.5-5s5.7 1.7 6.5 5"/></svg></span>
            <input
              v-model="form.username"
              type="text"
              placeholder="请输入账号"
              class="auth-input"
              autocomplete="username"
            />
          </div>
        </div>

        <div class="input-group">
          <label class="input-label">密码</label>
          <div class="input-wrapper">
            <span class="input-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><rect x="5" y="10" width="14" height="10" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3"/></svg></span>
            <input
              v-model="form.password"
              type="password"
              placeholder="请输入密码"
              class="auth-input"
              autocomplete="current-password"
            />
          </div>
        </div>

        <p v-if="errorMsg" class="error-msg" role="alert">{{ errorMsg }}</p>
        <p v-else-if="route.query.service" class="error-msg" role="alert">登录服务暂时不可用，请检查后端和 Redis 后重试。</p>

        <button type="submit" class="auth-btn" :disabled="loading">
          <span v-if="loading" class="btn-loading">登录中...</span>
          <span v-else>登 录</span>
        </button>

        <div class="auth-divider">或</div>
        <button type="button" class="secondary-button guest-login" :disabled="loading" @click="handleGuest">{{ guestLoading ? '正在进入…' : '访客体验，一键进入' }}</button>
        <p class="guest-hint">无需注册，可体验科研问答与论文精读。访客对话临时保留，登录后不会自动转移。</p>

        <p class="auth-switch">
          还没有账号？
          <router-link to="/register" class="switch-link">立即注册</router-link>
        </p>
      </form>
    </div>

    <div class="cyber-bg">
      <div class="cyber-circle c1"></div>
      <div class="cyber-circle c2"></div>
      <div class="cyber-circle c3"></div>
    </div>
  </div>
</template>

<script setup>
import { ref, reactive } from "vue"
import { useRouter, useRoute } from "vue-router"
import { login, guestLogin } from "../api/index.js"

const router = useRouter()
const route = useRoute()

const form = reactive({
  username: "",
  password: "",
})
const errorMsg = ref("")
const loading = ref(false)
const guestLoading = ref(false)

async function handleGuest() {
  errorMsg.value = ''; loading.value = true; guestLoading.value = true
  try { const res = await guestLogin(); localStorage.setItem('token', res.data.token); localStorage.setItem('user', JSON.stringify(res.data)); await router.push('/') }
  catch (e) { errorMsg.value = e.message || '访客登录失败，请稍后重试' }
  finally { loading.value = false; guestLoading.value = false }
}

async function handleLogin() {
  errorMsg.value = ""

  if (!form.username.trim() || !form.password.trim()) {
    errorMsg.value = "请填写账号和密码"
    return
  }

  loading.value = true
  try {
    const res = await login(form.username.trim(), form.password)
    if (res.code !== 0) {
      errorMsg.value = res.msg || "登录失败"
      return
    }
    localStorage.setItem("token", res.data.token)
    localStorage.setItem("user", JSON.stringify(res.data))
    const redirect = route.query.redirect || "/"
    router.push(redirect)
  } catch (e) {
    errorMsg.value = e.message || "网络错误，请稍后重试"
  } finally {
    loading.value = false
  }
}
</script>
