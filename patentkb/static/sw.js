// Service Worker for patent-kb PWA
const CACHE_NAME = 'patentkb-v1';
const STATIC_ASSETS = [
  '/',
  '/manifest.json',
  '/icon-192.png',
  '/icon-512.png',
  '/icon.svg'
];

// 安装阶段：预缓存核心静态外壳
self.addEventListener('install', event => {
  self.skipWaiting();
  event.waitUntil(
    caches.open(CACHE_NAME).then(cache => {
      return cache.addAll(STATIC_ASSETS).catch(err => {
        console.warn('[PWA SW] Pre-cache error:', err);
      });
    })
  );
});

// 激活阶段：清理旧版本缓存
self.addEventListener('activate', event => {
  event.waitUntil(
    caches.keys().then(keys => {
      return Promise.all(
        keys.map(key => {
          if (key !== CACHE_NAME) {
            return caches.delete(key);
          }
        })
      );
    }).then(() => self.clients.claim())
  );
});

// 请求拦截策略
self.addEventListener('fetch', event => {
  const url = new URL(event.request.url);

  // 1. API 接口请求与 SSE 流式分析：始终直连网络，绝不走静态缓存
  if (url.pathname.startsWith('/api')) {
    return;
  }

  // 2. 静态页面与静态资源：Network First 优先从网络获取最新版，网络断开/离线时回退到缓存
  event.respondWith(
    fetch(event.request)
      .then(response => {
        // 请求成功时将静态资源更新到缓存
        if (response && response.status === 200 && event.request.method === 'GET') {
          const respClone = response.clone();
          caches.open(CACHE_NAME).then(cache => cache.put(event.request, respClone));
        }
        return response;
      })
      .catch(async () => {
        // 网络异常或离线时，尝试从缓存返回
        const cached = await caches.match(event.request);
        if (cached) return cached;
        // 如果请求的是页面，返回根页面外壳
        if (event.request.mode === 'navigate') {
          return caches.match('/');
        }
      })
  );
});
