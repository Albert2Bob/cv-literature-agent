<template>
  <div class="auth-container">
    <div class="auth-card">
      <div class="auth-header">
        <div class="logo-area">
          <div class="logo-icon">AI</div>
        </div>
        <h2 class="auth-title">注册</h2>
        <p class="auth-desc">创建 AI 科研问答系统账号</p>
      </div>

      <form class="auth-form" @submit.prevent="handleRegister">
        <div class="input-group">
          <label class="input-label">账号</label>
          <div class="input-wrapper">
            <span class="input-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><circle cx="12" cy="8" r="3"/><path d="M5.5 19c.8-3.3 3-5 6.5-5s5.7 1.7 6.5 5"/></svg></span>
            <input
              v-model="form.username"
              type="text"
              placeholder="3-50 个字符"
              class="auth-input"
              autocomplete="username"
            />
          </div>
        </div>

        <div class="input-group">
          <label class="input-label">昵称</label>
          <div class="input-wrapper">
            <span class="input-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="m5 19 3.4-.7L18 8.7 15.3 6 5.7 15.6zM13.8 7.5l2.7 2.7"/></svg></span>
            <input
              v-model="form.nickname"
              type="text"
              placeholder="给自己取个好听的名字"
              class="auth-input"
              autocomplete="name"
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
              placeholder="至少 6 位密码"
              class="auth-input"
              autocomplete="new-password"
            />
          </div>
        </div>

        <div class="input-group">
          <label class="input-label">确认密码</label>
          <div class="input-wrapper">
            <span class="input-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><rect x="5" y="10" width="14" height="10" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3"/></svg></span>
            <input
              v-model="form.confirmPassword"
              type="password"
              placeholder="再次输入密码"
              class="auth-input"
              autocomplete="new-password"
            />
          </div>
        </div>

        <p v-if="errorMsg" class="error-msg" role="alert">{{ errorMsg }}</p>

        <button type="submit" class="auth-btn" :disabled="loading">
          <span v-if="loading" class="btn-loading">注册中...</span>
          <span v-else>注 册</span>
        </button>

        <p class="auth-switch">
          已有账号？
          <router-link to="/login" class="switch-link">立即登录</router-link>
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
import { useRouter } from "vue-router"
import { register } from "../api/index.js"

const router = useRouter()

const form = reactive({
  username: "",
  nickname: "",
  password: "",
  confirmPassword: "",
})
const errorMsg = ref("")
const loading = ref(false)

async function handleRegister() {
  errorMsg.value = ""

  if (!form.username.trim() || !form.nickname.trim() || !form.password || !form.confirmPassword) {
    errorMsg.value = "请填写所有字段"
    return
  }
  if (form.password !== form.confirmPassword) {
    errorMsg.value = "两次输入的密码不一致"
    return
  }
  if (form.password.length < 6) {
    errorMsg.value = "密码长度至少 6 位"
    return
  }
  if (form.username.trim().length < 3) {
    errorMsg.value = "账号长度至少 3 个字符"
    return
  }

  loading.value = true
  try {
    const res = await register(form.username.trim(), form.nickname.trim(), form.password)
    if (res.code !== 0) {
      errorMsg.value = res.msg || "注册失败"
      return
    }
    router.push("/login?registered=1")
  } catch (e) {
    errorMsg.value = e.message || "网络错误，请稍后重试"
  } finally {
    loading.value = false
  }
}
</script>
