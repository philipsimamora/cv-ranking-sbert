import http from 'k6/http';
import { check, sleep } from 'k6';
import { Trend, Rate } from 'k6/metrics';

const BASE_URL = __ENV.API_URL || 'http://cv-api:8080';
const API_KEY = __ENV.API_KEY || 'cvrank-staging-apikey-9f4e2a7c8b1d3e5f6a0c2d4e6f8a1b3c';
const VUS = Number(__ENV.VUS || 5);
const DURATION = __ENV.DURATION || '60s';
const SUMMARY_OUT = __ENV.SUMMARY_OUT || '';

const rankDurationSec = new Trend('cv_k6_rank_duration_seconds');
const rankSuccessRate = new Rate('cv_k6_rank_success_rate');

export const options = {
  vus: VUS,
  duration: DURATION,
  thresholds: {
    http_req_failed: ['rate<0.05'],
    cv_k6_rank_success_rate: ['rate>0.95'],
  },
};

const SAMPLE_CVS = [
  `Senior Software Engineer with over seven years of experience building scalable web applications, REST APIs, and relational databases. Proficient in JavaScript, TypeScript, HTML, CSS, SQL, Python, FastAPI, Docker, and cloud network infrastructure. Designed automated CI/CD pipelines, led backend microservices migrations, mentored junior developers, optimized PostgreSQL queries for high throughput analytics, authored technical architecture documents, conducted code reviews, and collaborated closely with product managers to deliver secure customer-facing platforms reliably on schedule.`,
  `Human Resources Specialist experienced in full-cycle recruitment, employee onboarding, payroll administration, compensation benefits management, and employee relations across mid-size technology organizations. Developed structured interview scorecards, organized leadership training programs, maintained HRIS compliance records, resolved workplace grievances fairly, audited labor policy documentation, coordinated annual performance reviews, reduced average time-to-hire across engineering departments, and partnered with department heads to improve retention and long-term workforce planning metrics.`,
  `Certified Public Accountant specializing in monthly financial statements, general ledger reconciliations, corporate tax preparation, statutory audit support, accounts payable workflows, and advanced Excel financial modeling. Managed year-end close processes, implemented internal controls aligned with accounting standards, coordinated with external auditors, streamlined multi-entity consolidation schedules, automated recurring journal entries, reviewed quarterly budget variances, and prepared executive financial analysis reports for senior finance leadership.`,
  `Results-driven Sales Executive with a strong track record in B2B customer acquisition, enterprise account management, contract negotiation, CRM pipeline forecasting, and consistently exceeding quarterly revenue targets. Built long-term client partnerships across regional territories, conducted tailored product demonstrations, collaborated with marketing teams on outbound lead generation campaigns, analyzed conversion funnel metrics, resolved key account escalations promptly, and trained newly hired sales representatives.`,
  `Executive Chef experienced in high-volume kitchen operations, seasonal menu development, food safety HACCP compliance, supplier inventory control, and corporate catering events. Supervised diverse culinary teams across banquets and fine dining venues, reduced food waste through accurate portion and cost accounting, designed allergen-aware dining menus, negotiated wholesale produce contracts, trained line cooks on culinary techniques, maintained spotless sanitation inspection scores, and collaborated with hospitality managers to elevate guest satisfaction.`,
];

export function setup() {
  const loginRes = http.post(
    `${BASE_URL}/auth/login`,
    JSON.stringify({ username: 'recruiter', password: 'recruiter123!' }),
    { headers: { 'Content-Type': 'application/json', 'X-API-Key': API_KEY } }
  );
  if (loginRes.status !== 200) {
    throw new Error(`k6 setup login failed (${loginRes.status}): ${loginRes.body}`);
  }
  const token = loginRes.json('access_token');

  const jobsRes = http.get(`${BASE_URL}/jobs`, {
    headers: { 'X-API-Key': API_KEY, Authorization: `Bearer ${token}` },
  });
  if (jobsRes.status !== 200 || !jobsRes.json().length) {
    throw new Error(`k6 setup failed to load jobs (${jobsRes.status}): ${jobsRes.body}`);
  }
  const jobs = jobsRes.json();
  return { token, jobIds: jobs.map((j) => j.id) };
}

export default function (data) {
  const cvText = SAMPLE_CVS[(__VU + __ITER) % SAMPLE_CVS.length];
  const jobId = data.jobIds[(__VU + __ITER) % data.jobIds.length];

  const payload = {
    job_id: String(jobId),
    files: http.file(cvText, `candidate_${__VU}_${__ITER}.txt`, 'text/plain'),
  };

  const res = http.post(`${BASE_URL}/resumes/rank`, payload, {
    headers: {
      'X-API-Key': API_KEY,
      Authorization: `Bearer ${data.token}`,
    },
    timeout: '30s',
  });

  const ok = check(res, {
    'status is 200': (r) => r.status === 200,
    'processed_count == 1': (r) => {
      try {
        return r.json('processed_count') === 1;
      } catch (e) {
        return false;
      }
    },
  });

  rankDurationSec.add(res.timings.duration / 1000.0);
  rankSuccessRate.add(ok);
  sleep(0.2);
}

export function handleSummary(data) {
  const out = {};
  if (SUMMARY_OUT) {
    out[SUMMARY_OUT] = JSON.stringify(data, null, 2);
  }
  return out;
}
