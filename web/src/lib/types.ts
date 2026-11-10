export type Posting = {
  job_id: string;
  title: string;
  company: string;
  location: string;
  work_type: string;
  salary: string;
  description: string;
  url: string | null;
};
export type Finding = {
  criterion: string;
  status: string;
  resume_quotes: string[];
  job_quotes: string[];
};
export type Match = Posting & {
  rank: number;
  explanation: string;
  strengths: string[];
  gaps: string[];
  review_status: string;
  findings: Finding[];
};
export type Catalog = {
  count: number;
  example: boolean;
  mode: "demo" | "live";
  jobs: Posting[];
  retention_minutes: number;
};
export type Scan = {
  id: string;
  status: "queued" | "running" | "completed" | "failed";
  stage?: string;
  error?: string;
  mode?: "demo" | "live";
  example_catalog?: boolean;
  pipeline?: string;
  job_count?: number;
  matches?: Match[];
};
