import http from 'k6/http';
import { check } from 'k6';
import { Trend, Counter } from 'k6/metrics';
const FILES = { m: open('/tmp/claude-1000/s/053495260609/scratchpad/fx/m_300s.edf','b'), s: open('/tmp/claude-1000/s/053495260609/scratchpad/fx/real_182s.edf','b'),
  l: open('/tmp/claude-1000/s/053495260609/scratchpad/fx/l_900s.edf','b'), xl: open('/tmp/claude-1000/s/053495260609/scratchpad/fx/xl_1800s.edf','b') };
const analyzeMs = new Trend('analyze_ms', true), serverMs = new Trend('server_elapsed_ms', true), bad = new Counter('analysis_not_done');
const stages = JSON.parse(__ENV.STAGES);   // [{"target":N,"duration":"2m"}]
export const options = {
  scenarios: { load: { executor: 'ramping-arrival-rate', startRate: Number(__ENV.START||1), timeUnit: '1m',
    preAllocatedVUs: 20, maxVUs: Number(__ENV.MAXVUS||300), stages } },
  summaryTrendStats: ['min','med','p(90)','p(95)','max','count'],
};
export default function () {
  const res = http.post(`${__ENV.BASE}/api/analyze`, { file: http.file(FILES[__ENV.FILE||'m'], 'rec.edf', 'application/octet-stream'),
    min_duration: '60', condition: 'EC', visit: 'baseline', artifact_repair: __ENV.REPAIR||'none' }, { timeout: '600s' });
  analyzeMs.add(res.timings.duration);
  const ok = check(res, { 'status 200': r => r.status === 200 });
  if (ok) { serverMs.add(res.json('elapsed_ms')); if (res.json('result.status') !== 'done') bad.add(1); }
}
