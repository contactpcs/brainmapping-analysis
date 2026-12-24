import http from 'k6/http'; import { check } from 'k6';
export const options = { scenarios: { h: { executor: 'constant-arrival-rate', rate: 5, timeUnit: '1s', duration: __ENV.DUR||'2m', preAllocatedVUs: 5, maxVUs: 50 } }, summaryTrendStats: ['med','p(95)','max','count'] };
export default function () { check(http.get(`${__ENV.BASE}/api/health`, {timeout:'60s'}), { ok: r => r.status === 200 }); }
