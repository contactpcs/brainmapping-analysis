import http from 'k6/http'; import { check } from 'k6';
const F = { empty: open('/tmp/claude-1000/s/053495260609/scratchpad/fx/empty.edf','b'), corrupt: open('/tmp/claude-1000/s/053495260609/scratchpad/fx/corrupt.edf','b') };
export const options = { scenarios: { b: { executor: 'constant-arrival-rate', rate: 5, timeUnit: '1s', duration: '1m', preAllocatedVUs: 10, maxVUs: 100 } }, summaryTrendStats: ['med','p(95)','max','count'] };
export default function () {
  const k = Math.random() < 0.34 ? 'empty' : Math.random() < 0.5 ? 'corrupt' : 'txt';
  const body = k === 'txt' ? http.file('hello', 'x.txt', 'text/plain') : http.file(F[k] || '', 'x.edf', 'application/octet-stream');
  const r = http.post(`${__ENV.BASE}/api/analyze`, { file: body, min_duration: '60' }, { timeout: '120s' });
  check(r, { '4xx expected': x => x.status >= 400 && x.status < 500 });
}
