/**
 * Cloudflare Worker: 中国乘用车时空演变与价格战实证分析平台 (python-data-analytics.yanlong.org)
 *
 * 安全设计（遵循 Cloudflare Workers Best Practices）：
 * - 全站服务端鉴权：除 /login 与 /api/auth/* 外，所有页面、JSON 数据接口、300 DPI 图表与 R2 大数据下载均强制校验 HMAC-SHA256 签名会话 Cookie；
 * - 恒定时间密钥比对：使用 Web Crypto SHA-256 + timingSafeEqual 防止时序侧信道攻击；
 * - 零内存缓冲流式传输：R2 对象通过 obj.body 直接流式返回；
 * - 密钥零硬编码：ACCESS_KEY 与 SESSION_SECRET 均通过 Cloudflare Worker Secrets 注入。
 */

const COOKIE_NAME = "mem_analytics_session";
const SESSION_TTL_SECONDS = 7 * 24 * 3600; // 7 天有效期

const enc = new TextEncoder();

async function timingSafeStringEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string") return false;
  const [ha, hb] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(a)),
    crypto.subtle.digest("SHA-256", enc.encode(b)),
  ]);
  return crypto.subtle.timingSafeEqual(ha, hb);
}

async function importHmacKey(secret) {
  return crypto.subtle.importKey(
    "raw",
    enc.encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign", "verify"],
  );
}

function toBase64Url(bytes) {
  let bin = "";
  const arr = new Uint8Array(bytes);
  for (let i = 0; i < arr.length; i++) bin += String.fromCharCode(arr[i]);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64Url(str) {
  const pad = "=".repeat((4 - (str.length % 4)) % 4);
  const bin = atob(str.replace(/-/g, "+").replace(/_/g, "/") + pad);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function createSessionToken(secret) {
  const exp = Math.floor(Date.now() / 1000) + SESSION_TTL_SECONDS;
  const nonce = toBase64Url(crypto.getRandomValues(new Uint8Array(12)));
  const payload = `${exp}.${nonce}`;
  const key = await importHmacKey(secret);
  const sig = await crypto.subtle.sign("HMAC", key, enc.encode(payload));
  return `${payload}.${toBase64Url(sig)}`;
}

async function verifySessionToken(token, secret) {
  if (!token || !secret) return false;
  const parts = token.split(".");
  if (parts.length !== 3) return false;
  const [expStr, nonce, sigB64] = parts;
  const exp = Number(expStr);
  if (!Number.isFinite(exp) || exp < Math.floor(Date.now() / 1000)) return false;
  try {
    const key = await importHmacKey(secret);
    const sigBytes = fromBase64Url(sigB64);
    return await crypto.subtle.verify("HMAC", key, sigBytes, enc.encode(`${expStr}.${nonce}`));
  } catch {
    return false;
  }
}

function getCookie(request, name) {
  const header = request.headers.get("Cookie") || "";
  for (const part of header.split(";")) {
    const idx = part.indexOf("=");
    if (idx === -1) continue;
    const k = part.slice(0, idx).trim();
    if (k === name) return decodeURIComponent(part.slice(idx + 1).trim());
  }
  return null;
}

function jsonResponse(obj, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      ...extraHeaders,
    },
  });
}

async function streamR2Object(bucket, key, options = {}) {
  const obj = await bucket.get(key);
  if (!obj) {
    return new Response("Not Found", { status: 404 });
  }
  const headers = new Headers();
  obj.writeHttpMetadata(headers);
  if (options.contentType) headers.set("Content-Type", options.contentType);
  if (options.downloadName) {
    headers.set("Content-Disposition", `attachment; filename="${options.downloadName}"`);
  }
  headers.set("Cache-Control", options.cacheControl || "private, max-age=300");
  headers.set("X-Content-Type-Options", "nosniff");
  return new Response(obj.body, { status: 200, headers });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const { pathname } = url;

    // 1. 临时受保护的 R2 资产上传端点（仅当配置了 UPLOAD_TOKEN Secret 时启用，上传完毕后移除 Secret 即永久关闭）
    if (pathname.startsWith("/api/admin/r2/") && request.method === "PUT") {
      if (!env.UPLOAD_TOKEN) {
        return jsonResponse({ error: "Upload endpoint disabled" }, 403);
      }
      const auth = request.headers.get("X-Upload-Token") || "";
      const ok = await timingSafeStringEqual(auth, env.UPLOAD_TOKEN);
      if (!ok) {
        return jsonResponse({ error: "Invalid upload token" }, 401);
      }
      const key = decodeURIComponent(pathname.slice("/api/admin/r2/".length));
      if (!key || key.includes("..")) {
        return jsonResponse({ error: "Invalid R2 key" }, 400);
      }
      const contentType = request.headers.get("Content-Type") || "application/octet-stream";
      await env.DATA_BUCKET.put(key, request.body, { httpMetadata: { contentType } });
      return jsonResponse({ ok: true, key });
    }

    // 2. 登录鉴权接口（公开）
    if (pathname === "/api/auth/login" && request.method === "POST") {
      try {
        const body = await request.json();
        const submitted = String(body?.key || "").trim();
        const valid = await timingSafeStringEqual(submitted, env.ACCESS_KEY || "");
        if (!valid) {
          console.log(JSON.stringify({ event: "auth_failed", path: pathname }));
          return jsonResponse({ ok: false, error: "访问密钥不正确，请核对邮件中的评审密钥。" }, 401);
        }
        const token = await createSessionToken(env.SESSION_SECRET);
        const cookie = `${COOKIE_NAME}=${encodeURIComponent(token)}; Path=/; Max-Age=${SESSION_TTL_SECONDS}; HttpOnly; Secure; SameSite=Lax`;
        console.log(JSON.stringify({ event: "auth_success", path: pathname }));
        return jsonResponse({ ok: true }, 200, { "Set-Cookie": cookie });
      } catch {
        return jsonResponse({ ok: false, error: "请求格式错误" }, 400);
      }
    }

    if (pathname === "/api/auth/logout" && request.method === "POST") {
      const clear = `${COOKIE_NAME}=; Path=/; Max-Age=0; HttpOnly; Secure; SameSite=Lax`;
      return jsonResponse({ ok: true }, 200, { "Set-Cookie": clear });
    }

    // 3. 检查会话 Cookie 有效性
    const sessionToken = getCookie(request, COOKIE_NAME);
    const isAuthenticated = await verifySessionToken(sessionToken, env.SESSION_SECRET);

    // 登录页面（已登录直接跳首页）
    if (pathname === "/login") {
      if (isAuthenticated) {
        return Response.redirect(new URL("/", url).toString(), 302);
      }
      return streamR2Object(env.DATA_BUCKET, "web/login.html", {
        contentType: "text/html; charset=utf-8",
        cacheControl: "no-store",
      });
    }

    // 健康检查（仅返回无敏感信息状态）
    if (pathname === "/healthz") {
      return jsonResponse({ status: "ok", auth_required: true });
    }

    // 4. 服务端强制鉴权拦截：未验证用户绝不允许访问主站、JSON 数据、图表或 R2 数据集！
    if (!isAuthenticated) {
      if (pathname.startsWith("/api/")) {
        return jsonResponse({ error: "Unauthorized: 请先通过访问密钥验证" }, 401);
      }
      return Response.redirect(new URL("/login", url).toString(), 302);
    }

    // 5. 受保护资源路由
    if (pathname === "/" || pathname === "/index.html") {
      return streamR2Object(env.DATA_BUCKET, "web/index.html", {
        contentType: "text/html; charset=utf-8",
        cacheControl: "private, max-age=60",
      });
    }

    if (pathname === "/api/data/dashboard") {
      return streamR2Object(env.DATA_BUCKET, "web/data/dashboard.json", {
        contentType: "application/json; charset=utf-8",
        cacheControl: "private, max-age=300",
      });
    }

    if (pathname === "/api/data/city-top") {
      return streamR2Object(env.DATA_BUCKET, "web/data/city_top.json", {
        contentType: "application/json; charset=utf-8",
        cacheControl: "private, max-age=300",
      });
    }

    if (pathname === "/api/data/series-ts") {
      return streamR2Object(env.DATA_BUCKET, "web/data/series_ts.json", {
        contentType: "application/json; charset=utf-8",
        cacheControl: "private, max-age=300",
      });
    }

    if (pathname.startsWith("/api/figures/")) {
      const fname = decodeURIComponent(pathname.slice("/api/figures/".length));
      if (!/^fig\d{2}_[a-z0-9_]+\.png$/i.test(fname)) {
        return new Response("Invalid figure name", { status: 400 });
      }
      return streamR2Object(env.DATA_BUCKET, `figures/${fname}`, {
        contentType: "image/png",
        cacheControl: "private, max-age=3600",
      });
    }

    if (pathname.startsWith("/api/download/")) {
      const fname = decodeURIComponent(pathname.slice("/api/download/".length));
      if (!/^[a-zA-Z0-9_.-]+$/.test(fname) || fname.includes("..")) {
        return new Response("Invalid file name", { status: 400 });
      }
      return streamR2Object(env.DATA_BUCKET, `datasets/${fname}`, {
        downloadName: fname,
        cacheControl: "private, max-age=300",
      });
    }

    return new Response("Not Found", { status: 404 });
  },
};
