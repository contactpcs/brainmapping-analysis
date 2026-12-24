import http from 'k6/http'; import { check } from 'k6'; import { Trend } from 'k6/metrics';
const FILES = { m: open('/tmp/claude-1000/s/053495260609/scratchpad/fx/m_300s.edf','b'), xl: open('/tmp/claude-1000/s/053495260609/scratchpad/fx/xl_1800s.edf','b'), l: open('/tmp/claude-1000/s/053495260609/scratchpad/fx/l_900s.edf','b') };
const t = new Trend('analyze_ms', true);
export const options = { scenarios: { s: { executor: 'constant-vus', vus: Number(__ENV.VUS), duration: __ENV.DUR||'2m', gracefulStop: '120s' } }, summaryTrendStats: ['min','med','p(95)','max','count'] };
export default function () {
  const r = http.post(`${__ENV.BASE}/api/analyze`, { file: http.file(FILES[__ENV.FILE||'m'], 'rec.edf', 'application/octet-stream'), min_duration: '60', artifact_repair: __ENV.REPAIR||'none' }, { timeout: '600s' });
  t.add(r.timings.duration); check(r, { ok: x => x.status === 200 });
}
