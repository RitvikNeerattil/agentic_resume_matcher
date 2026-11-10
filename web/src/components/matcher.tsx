"use client";

import { useEffect, useRef, useState } from "react";
import {
  ArrowDownToLine,
  ArrowRight,
  ArrowUpRight,
  BriefcaseBusiness,
  Check,
  CheckCheck,
  ChevronDown,
  CircleHelp,
  FileCheck2,
  FileText,
  GitCompareArrows,
  Layers3,
  Leaf,
  LoaderCircle,
  MapPin,
  Plus,
  ScanLine,
  ShieldCheck,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import { pollDelay } from "@/lib/polling";
import type { Catalog, Match, Posting, Scan } from "@/lib/types";

async function jsonRequest<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, { ...options, cache: "no-store" });
  const data = await response.json();
  if (!response.ok)
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : "Something went wrong. Please try again.",
    );
  return data;
}

function download(value: unknown, name: string) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(value, null, 2)], { type: "application/json" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function Matcher() {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [connectionError, setConnectionError] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [jobsFile, setJobsFile] = useState<File | null>(null);
  const [customCount, setCustomCount] = useState(0);
  const [source, setSource] = useState("collection");
  const [pipeline, setPipeline] = useState("orchestrated");
  const [workType, setWorkType] = useState("Any");
  const [location, setLocation] = useState("");
  const [priorities, setPriorities] = useState("");
  const [scan, setScan] = useState<Scan | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [pollError, setPollError] = useState("");
  const [dragging, setDragging] = useState(false);
  const [dialog, setDialog] = useState<"catalog" | "about" | "compare" | null>(
    null,
  );
  const [detail, setDetail] = useState<Posting | null>(null);
  const [selected, setSelected] = useState<string[]>([]);
  const fileInput = useRef<HTMLInputElement>(null);
  const resultRef = useRef<HTMLElement>(null);
  const pollClock = useRef<{ id: string; started: number } | null>(null);
  const busy =
    submitting || scan?.status === "queued" || scan?.status === "running";
  const results = scan?.status === "completed" ? scan.matches || [] : [];

  async function loadCatalog() {
    setConnectionError("");
    try {
      setCatalog(await jsonRequest<Catalog>("/api/catalog"));
    } catch (err) {
      setConnectionError((err as Error).message);
    }
  }
  useEffect(() => {
    void loadCatalog();
    const id = sessionStorage.getItem("shortlist_scan");
    if (id)
      setScan({
        id,
        status: "queued",
        stage: "Reconnecting to your comparison",
      });
  }, []);

  useEffect(() => {
    if (!scan || !["queued", "running"].includes(scan.status)) return;
    if (pollClock.current?.id !== scan.id)
      pollClock.current = { id: scan.id, started: Date.now() };
    let stopped = false;
    let inFlight = false;
    let consecutiveErrors = 0;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let request: AbortController | undefined;
    async function poll() {
      if (stopped || inFlight || document.hidden) return;
      inFlight = true;
      request = new AbortController();
      try {
        const next = await jsonRequest<Scan>(`/api/matches/${scan!.id}`, {
          signal: request.signal,
        });
        if (stopped) return;
        consecutiveErrors = 0;
        setPollError("");
        setScan(next);
        if (["completed", "failed"].includes(next.status)) return;
      } catch (err) {
        if (stopped) return;
        consecutiveErrors += 1;
        setPollError((err as Error).message);
        if ((err as Error).message.includes("expired")) {
          setError((err as Error).message);
          setScan(null);
          sessionStorage.removeItem("shortlist_scan");
          return;
        }
      } finally {
        inFlight = false;
      }
      if (!stopped && !document.hidden) {
        timer = setTimeout(
          poll,
          pollDelay(Date.now() - pollClock.current!.started, consecutiveErrors),
        );
      }
    }
    function visibilityChanged() {
      clearTimeout(timer);
      if (!document.hidden) void poll();
    }
    document.addEventListener("visibilitychange", visibilityChanged);
    void poll();
    return () => {
      stopped = true;
      clearTimeout(timer);
      request?.abort();
      document.removeEventListener("visibilitychange", visibilityChanged);
    };
  }, [scan?.id, scan?.status]); // Poll in the browser; model work stays in the worker.

  function chooseResume(value: File | undefined) {
    if (!value) return;
    if (
      !/\.(pdf|docx|txt)$/i.test(value.name) ||
      value.size > 3 * 1024 * 1024 ||
      !value.size
    ) {
      setFile(null);
      setError("Choose a PDF, DOCX or TXT file smaller than 3 MB.");
      return;
    }
    setFile(value);
    setError("");
  }
  async function chooseJobs(value: File | undefined) {
    if (!value) return;
    try {
      if (value.size > 512 * 1024)
        throw new Error("The jobs JSON file must be smaller than 512 KB.");
      const jobs = JSON.parse(await value.text());
      if (
        !Array.isArray(jobs) ||
        jobs.length < 5 ||
        jobs.length > 30 ||
        jobs.some((j) => !j.job_id || !j.title || !j.description)
      ) {
        throw new Error(
          "Use a JSON array of 5–30 jobs with job_id, title and description. Download the template for an example.",
        );
      }
      setJobsFile(value);
      setCustomCount(jobs.length);
      setError("");
    } catch (err) {
      setJobsFile(null);
      setCustomCount(0);
      setError((err as Error).message);
    }
  }
  async function sample() {
    try {
      const response = await fetch("/sample-resume.txt");
      if (!response.ok)
        throw new Error("The sample resume could not be loaded.");
      chooseResume(
        new File([await response.text()], "alex-morgan-sample.txt", {
          type: "text/plain",
        }),
      );
    } catch (err) {
      setError((err as Error).message);
    }
  }
  async function submit(event: React.FormEvent) {
    event.preventDefault();
    if (!file || busy) return;
    setSubmitting(true);
    setError("");
    setPollError("");
    setSelected([]);
    try {
      const data = new FormData();
      data.append("resume", file);
      data.append(
        "preferences",
        JSON.stringify({ priorities, location, work_type: workType, pipeline }),
      );
      if (source === "custom" && jobsFile) data.append("jobs_file", jobsFile);
      const next = await jsonRequest<Scan>("/api/matches", {
        method: "POST",
        body: data,
      });
      sessionStorage.setItem("shortlist_scan", next.id);
      setScan(next);
      resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setSubmitting(false);
    }
  }
  async function clearResults() {
    if (!scan) return;
    try {
      const response = await fetch(`/api/matches/${scan.id}`, {
        method: "DELETE",
      });
      if (!response.ok && response.status !== 404)
        throw new Error("Results could not be deleted. Please try again.");
      setScan(null);
      setSelected([]);
      sessionStorage.removeItem("shortlist_scan");
    } catch (err) {
      setError((err as Error).message);
    }
  }

  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[216px_1fr]">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:z-50 focus:bg-white focus:p-3"
      >
        Skip to content
      </a>
      <aside className="border-r border-border bg-[#f1f3ec] px-5 py-7 lg:fixed lg:inset-y-0 lg:w-[216px] lg:flex lg:flex-col">
        <a
          href="/"
          className="flex items-center gap-2.5 px-2 text-xl font-semibold tracking-tight"
          aria-label="Shortlist home"
        >
          <span className="flex size-8 items-center justify-center rounded-lg bg-primary text-white">
            <Layers3 className="size-[19px]" />
          </span>
          shortlist<span className="text-primary">.</span>
        </a>
        <div className="mt-11 hidden lg:block">
          <p className="eyebrow px-3 text-muted-foreground">Your workspace</p>
          <nav className="mt-4 space-y-1.5" aria-label="Main navigation">
            <a
              href="#main"
              aria-current="page"
              className="flex items-center gap-3 rounded-lg bg-[#e1e9d9] px-3 py-3 text-sm font-medium text-[#2e533b]"
            >
              <ScanLine className="size-4" />
              Find your fit
              <span className="ml-auto size-1.5 rounded-full bg-primary" />
            </a>
            <button
              onClick={() => setDialog("catalog")}
              className="flex w-full items-center gap-3 rounded-lg px-3 py-3 text-sm text-muted-foreground hover:bg-white/60"
            >
              <BriefcaseBusiness className="size-4" />
              Job collection
              <span className="ml-auto text-xs">{catalog?.count ?? "—"}</span>
            </button>
          </nav>
        </div>
        <div className="mt-auto hidden lg:block">
          <div className="rounded-xl border border-[#dce3d2] bg-[#e9eedf] p-4">
            <Leaf className="size-5 text-primary" />
            <p className="mt-3 text-sm font-medium">
              A little more clarity.
              <br />A better next step.
            </p>
            <p className="mt-2 text-xs leading-5 text-muted-foreground">
              Find opportunities that make sense for your experience.
            </p>
          </div>
          <button
            onClick={() => setDialog("about")}
            className="mt-6 flex items-center gap-2 px-2 text-xs text-muted-foreground"
          >
            <CircleHelp className="size-4" />
            How matching works
            <ArrowUpRight className="size-3" />
          </button>
        </div>
      </aside>

      <div className="min-w-0 lg:col-start-2">
        <header className="flex h-16 items-center justify-between border-b border-border bg-white/70 px-5 md:px-10">
          <p className="text-xs text-muted-foreground">
            Workspace <span className="mx-3 text-border">/</span>
            <span className="text-foreground">Resume matcher</span>
          </p>
          <button
            onClick={() => setDialog("about")}
            className="flex items-center gap-2 text-xs text-muted-foreground"
          >
            <span
              className={cn(
                "size-1.5 rounded-full",
                catalog ? "bg-[#72985b]" : "bg-amber-500",
              )}
            />
            {catalog?.mode === "live" ? "Live matching" : "Demo workspace"}
            <CircleHelp className="size-3.5" />
          </button>
        </header>
        <main
          id="main"
          className="mx-auto max-w-[1510px] px-5 pb-12 pt-9 md:px-10 md:pt-11"
        >
          <div className="mb-8 flex flex-wrap items-end justify-between gap-5">
            <div>
              <p className="eyebrow mb-3 flex items-center gap-2 text-primary">
                <span className="h-px w-5 bg-primary" />
                Less searching. More direction.
              </p>
              <h1 className="display text-[38px] leading-[1.12] md:text-[48px]">
                Your experience.
                <br />
                <span className="text-primary">Your next chapter.</span>
              </h1>
              <p className="mt-4 max-w-xl text-sm leading-6 text-muted-foreground">
                Turn your resume into a focused shortlist of opportunities,
                <br className="hidden xl:block" /> with clear reasons behind
                every recommendation.
              </p>
            </div>
            <Button
              variant="outline"
              className="mb-1 bg-white"
              onClick={() => setDialog("catalog")}
            >
              <BriefcaseBusiness />
              Explore job collection
              <ArrowUpRight />
            </Button>
          </div>

          {connectionError && (
            <div
              role="alert"
              className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900"
            >
              <span>{connectionError}</span>
              <Button variant="outline" size="sm" onClick={loadCatalog}>
                Reconnect
              </Button>
            </div>
          )}
          {catalog?.mode === "demo" && (
            <div className="mb-7 flex items-start gap-3 rounded-lg border border-[#e0e6d4] bg-[#eef2e5] px-4 py-3 text-xs leading-5 text-[#526247]">
              <Sparkles className="mt-0.5 size-4 shrink-0" />
              <p>
                <strong className="font-semibold">You’re in demo mode.</strong>{" "}
                Try the full experience with text overlap ranking. AI reviewers
                are available when live matching is configured.{" "}
                {catalog.example &&
                  "The collection contains fictional example jobs."}
              </p>
            </div>
          )}

          <div className="grid items-start gap-7 xl:grid-cols-[365px_minmax(0,1fr)] 2xl:grid-cols-[390px_minmax(0,1fr)]">
            <div className="space-y-4">
              <Card className="overflow-hidden border-border shadow-none">
                <div className="flex items-center gap-3 border-b border-border px-6 py-5">
                  <span className="flex size-7 items-center justify-center rounded-full bg-[#edf1e7] text-xs text-primary">
                    01
                  </span>
                  <div>
                    <h2 className="text-sm font-semibold">
                      Start with your story
                    </h2>
                    <p className="mt-0.5 text-xs text-muted-foreground">
                      Your experience is the starting point.
                    </p>
                  </div>
                </div>
                <CardContent className="p-6">
                  <form onSubmit={submit} className="space-y-5">
                    <fieldset
                      disabled={!!busy}
                      className="min-w-0 space-y-5 disabled:opacity-65"
                    >
                      <div>
                        <Label htmlFor="resume" className="mb-2 block text-xs">
                          Your resume
                        </Label>
                        <input
                          id="resume"
                          ref={fileInput}
                          type="file"
                          accept=".pdf,.docx,.txt"
                          className="sr-only"
                          onChange={(e) => chooseResume(e.target.files?.[0])}
                          tabIndex={-1}
                        />
                        <button
                          type="button"
                          disabled={!!busy}
                          onClick={() => fileInput.current?.click()}
                          onDragOver={(e) => {
                            e.preventDefault();
                            setDragging(true);
                          }}
                          onDragLeave={() => setDragging(false)}
                          onDrop={(e) => {
                            e.preventDefault();
                            setDragging(false);
                            chooseResume(e.dataTransfer.files[0]);
                          }}
                          className={cn(
                            "flex min-h-[160px] w-full flex-col items-center justify-center rounded-xl border border-dashed px-3 py-5 transition-colors",
                            dragging
                              ? "border-primary bg-accent"
                              : file
                                ? "border-[#9bb693] bg-[#f4f7f0]"
                                : "border-[#cdd5c6] bg-[#fafbf7] hover:border-primary hover:bg-accent/40",
                          )}
                          aria-label={
                            file
                              ? `Change resume: ${file.name}`
                              : "Upload resume"
                          }
                        >
                          <span className="mb-3 flex size-10 items-center justify-center rounded-xl border border-border bg-white shadow-sm">
                            {file ? (
                              <FileCheck2 className="size-5 text-primary" />
                            ) : (
                              <Upload className="size-5 text-primary" />
                            )}
                          </span>
                          <span className="max-w-full truncate text-sm font-medium">
                            {file ? file.name : "Drop your resume here"}
                          </span>
                          <span className="mt-1 text-xs text-muted-foreground">
                            {file
                              ? `${(file.size / 1024).toFixed(1)} KB · Click to replace`
                              : "or click to browse files"}
                          </span>
                          <span className="mt-3 text-[10px] tracking-wide text-muted-foreground">
                            PDF, DOCX, TXT · UP TO 3 MB
                          </span>
                        </button>
                        <div className="mt-2 flex justify-between">
                          <button
                            type="button"
                            className="text-[11px] text-primary underline decoration-primary/30 underline-offset-4"
                            onClick={sample}
                          >
                            Use a sample resume
                          </button>
                          {file && (
                            <button
                              type="button"
                              className="text-[11px] text-muted-foreground"
                              onClick={() => {
                                setFile(null);
                                if (fileInput.current)
                                  fileInput.current.value = "";
                              }}
                            >
                              Remove
                            </button>
                          )}
                        </div>
                      </div>

                      <div className="border-t border-border pt-5">
                        <div className="mb-3 flex items-center justify-between">
                          <h3 className="text-xs font-semibold">
                            Make it yours
                          </h3>
                          <span className="text-[10px] text-muted-foreground">
                            OPTIONAL
                          </span>
                        </div>
                        <div className="grid grid-cols-2 gap-3">
                          <div>
                            <Label
                              htmlFor="location"
                              className="text-[11px] text-muted-foreground"
                            >
                              Preferred location
                            </Label>
                            <Input
                              id="location"
                              value={location}
                              onChange={(e) => setLocation(e.target.value)}
                              maxLength={120}
                              placeholder="e.g. New York"
                              className="mt-1.5 text-xs shadow-none"
                            />
                          </div>
                          <div>
                            <Label
                              htmlFor="work-type"
                              className="text-[11px] text-muted-foreground"
                            >
                              Work style
                            </Label>
                            <Select
                              value={workType}
                              onValueChange={setWorkType}
                            >
                              <SelectTrigger
                                id="work-type"
                                className="mt-1.5 text-xs shadow-none"
                              >
                                <SelectValue />
                              </SelectTrigger>
                              <SelectContent>
                                {["Any", "Remote", "Hybrid", "On-site"].map(
                                  (v) => (
                                    <SelectItem key={v} value={v}>
                                      {v === "Any" ? "Open to any" : v}
                                    </SelectItem>
                                  ),
                                )}
                              </SelectContent>
                            </Select>
                          </div>
                        </div>
                        <Label
                          htmlFor="priorities"
                          className="mt-4 block text-[11px] text-muted-foreground"
                        >
                          What matters in your next role?
                        </Label>
                        <Textarea
                          id="priorities"
                          value={priorities}
                          onChange={(e) => setPriorities(e.target.value)}
                          maxLength={1000}
                          placeholder="A new challenge, room to grow, a team that values…"
                          className="mt-1.5 min-h-[70px] resize-y text-xs shadow-none"
                        />
                        <p className="mt-1.5 text-[10px] leading-4 text-muted-foreground">
                          Preferences guide live reviews; they are not hard
                          filters. Demo mode compares wording only.
                        </p>
                      </div>

                      <div>
                        <Label className="mb-2 block text-xs">
                          Jobs to compare
                        </Label>
                        <Tabs value={source} onValueChange={setSource}>
                          <TabsList className="grid w-full grid-cols-2">
                            <TabsTrigger value="collection" className="text-xs">
                              {catalog?.example
                                ? "Example collection"
                                : "Job collection"}
                            </TabsTrigger>
                            <TabsTrigger value="custom" className="text-xs">
                              Your own jobs
                            </TabsTrigger>
                          </TabsList>
                          <TabsContent value="collection">
                            <p className="text-[11px] leading-5 text-muted-foreground">
                              Compare against{" "}
                              {catalog?.count ?? "the available"}{" "}
                              {catalog?.example
                                ? "fictional example roles"
                                : "configured roles"}
                              .{" "}
                              <button
                                type="button"
                                onClick={() => setDialog("catalog")}
                                className="text-primary underline underline-offset-2"
                              >
                                View collection
                              </button>
                            </p>
                          </TabsContent>
                          <TabsContent value="custom">
                            <Input
                              aria-label="Upload jobs JSON"
                              type="file"
                              accept=".json,application/json"
                              onChange={(e) => {
                                void chooseJobs(e.target.files?.[0]);
                              }}
                              className="text-xs"
                            />
                            <p className="mt-2 text-[11px] leading-5 text-muted-foreground">
                              Upload 5–30 job descriptions as JSON.{" "}
                              {customCount > 0 &&
                                `${customCount} jobs loaded. `}
                              <button
                                type="button"
                                onClick={() =>
                                  catalog &&
                                  download(catalog.jobs, "jobs-template.json")
                                }
                                className="text-primary underline underline-offset-2"
                              >
                                Download template
                              </button>
                            </p>
                          </TabsContent>
                        </Tabs>
                      </div>
                      <div>
                        <Label
                          htmlFor="pipeline"
                          className="mb-2 block text-xs"
                        >
                          Review approach
                        </Label>
                        <Select value={pipeline} onValueChange={setPipeline}>
                          <SelectTrigger
                            id="pipeline"
                            className="text-xs shadow-none"
                          >
                            <SelectValue />
                          </SelectTrigger>
                          <SelectContent>
                            <SelectItem value="orchestrated">
                              Specialist review team
                            </SelectItem>
                            <SelectItem value="single">
                              Single reviewer
                            </SelectItem>
                          </SelectContent>
                        </Select>
                        <p className="mt-2 text-[10px] leading-4 text-muted-foreground">
                          {pipeline === "orchestrated"
                            ? "Skills, requirements and evidence reviewers assess independently."
                            : "One overall reviewer assesses each job."}{" "}
                          {catalog?.mode === "demo"
                            ? "Both use text overlap in demo mode."
                            : "Live reviews may take several minutes."}
                        </p>
                      </div>
                    </fieldset>
                    {error && (
                      <p
                        role="alert"
                        className="rounded-lg bg-red-50 p-3 text-xs leading-5 text-destructive"
                      >
                        {error}
                      </p>
                    )}
                    <Button
                      type="submit"
                      className="h-11 w-full text-sm"
                      disabled={
                        !file ||
                        !!busy ||
                        !catalog ||
                        (source === "custom" && !jobsFile)
                      }
                    >
                      {busy ? (
                        <>
                          <LoaderCircle className="animate-spin" />
                          Building your shortlist
                        </>
                      ) : (
                        <>
                          Find my matches
                          <ArrowRight className="ml-auto" />
                        </>
                      )}
                    </Button>
                    <p className="flex items-start justify-center gap-1.5 text-center text-[10px] leading-4 text-muted-foreground">
                      <ShieldCheck className="mt-px size-3 shrink-0" />
                      Files are processed in memory. Temporary text and results
                      expire automatically.
                    </p>
                  </form>
                </CardContent>
              </Card>
            </div>

            <section
              ref={resultRef}
              aria-label="Job matches"
              className="min-w-0 scroll-mt-6"
            >
              <div className="mb-5 flex items-center justify-between gap-3">
                <div className="flex items-center gap-2.5">
                  <span className="flex size-7 items-center justify-center rounded-full border border-border bg-white text-xs text-muted-foreground">
                    02
                  </span>
                  <h2 className="text-sm font-semibold">Your shortlist</h2>
                  {results.length > 0 && (
                    <Badge variant="secondary" className="font-normal">
                      5 matches
                    </Badge>
                  )}
                </div>
                {results.length > 0 ? (
                  <button
                    onClick={() => download(scan, "my-shortlist.json")}
                    className="flex items-center gap-1.5 text-xs text-muted-foreground hover:text-primary"
                  >
                    <ArrowDownToLine className="size-3.5" />
                    Export
                  </button>
                ) : (
                  <span className="eyebrow text-[9px] text-muted-foreground">
                    A clearer way forward
                  </span>
                )}
              </div>

              {busy ? (
                <div
                  role="status"
                  className="rounded-xl border border-border bg-white px-6 py-20 text-center"
                >
                  <div className="relative mx-auto flex size-20 items-center justify-center">
                    <span className="absolute inset-0 animate-pulse rounded-full bg-[#edf2e4]" />
                    <LoaderCircle className="relative size-8 animate-spin text-primary" />
                  </div>
                  <h3 className="display mt-7 text-3xl">
                    Finding the connections.
                  </h3>
                  <p className="mt-3 text-sm text-muted-foreground">
                    {submitting
                      ? "Reading your resume"
                      : scan?.stage || "Preparing your comparison"}
                  </p>
                  <p className="mx-auto mt-6 max-w-sm text-xs leading-5 text-muted-foreground">
                    {catalog?.mode === "live"
                      ? "Every job gets a review. This may take several minutes; you can refresh this tab and reconnect."
                      : "Comparing your experience with the collection."}
                  </p>
                  {pollError && (
                    <p className="mt-4 text-xs text-amber-800">
                      {pollError} Reconnecting automatically…
                    </p>
                  )}
                </div>
              ) : scan?.status === "failed" ? (
                <div
                  role="alert"
                  className="rounded-xl border border-border bg-white p-10 text-center"
                >
                  <CircleHelp className="mx-auto size-8 text-muted-foreground" />
                  <h3 className="mt-4 text-lg font-medium">
                    We couldn’t finish this comparison.
                  </h3>
                  <p className="mt-3 text-sm text-muted-foreground">
                    {scan.error}
                  </p>
                  <Button
                    variant="outline"
                    onClick={clearResults}
                    className="mt-5"
                  >
                    Start again
                  </Button>
                </div>
              ) : results.length > 0 ? (
                <div className="enter">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-border pb-4">
                    <div>
                      <p className="text-xs text-muted-foreground">
                        Top 5 of {scan?.job_count} roles ·{" "}
                        {scan?.mode === "demo"
                          ? "Demo text overlap"
                          : scan?.pipeline === "single"
                            ? "Single reviewer"
                            : "Specialist review team"}
                      </p>
                      {scan?.example_catalog && (
                        <p className="mt-1 text-[10px] text-muted-foreground">
                          Fictional roles for demonstration. These are not live
                          vacancies.
                        </p>
                      )}
                    </div>
                    <Button
                      variant="outline"
                      size="sm"
                      disabled={selected.length < 2}
                      onClick={() => setDialog("compare")}
                      className="bg-white text-xs"
                    >
                      <GitCompareArrows />
                      Compare{selected.length > 0 && ` (${selected.length})`}
                    </Button>
                  </div>
                  <div className="space-y-4">
                    {results.map((match) => (
                      <MatchCard
                        key={match.job_id}
                        match={match}
                        demo={scan?.mode === "demo"}
                        selected={selected.includes(match.job_id)}
                        disabled={
                          selected.length >= 3 &&
                          !selected.includes(match.job_id)
                        }
                        onSelect={() =>
                          setSelected((prev) =>
                            prev.includes(match.job_id)
                              ? prev.filter((id) => id !== match.job_id)
                              : [...prev, match.job_id],
                          )
                        }
                        onDetail={() => setDetail(match)}
                      />
                    ))}
                  </div>
                  <div className="mt-5 flex flex-wrap items-center justify-between gap-3 text-[10px] text-muted-foreground">
                    <p>
                      Rank reflects relative relevance, not a hiring
                      probability.
                    </p>
                    <button
                      onClick={clearResults}
                      className="underline underline-offset-2"
                    >
                      Delete this comparison
                    </button>
                  </div>
                </div>
              ) : (
                <EmptyResults onSample={sample} />
              )}

              <div className="mt-7 grid gap-5 border-t border-border pt-6 sm:grid-cols-3">
                {[
                  {
                    icon: FileText,
                    title: "Your experience first",
                    text: "Your resume grounds the comparison.",
                  },
                  {
                    icon: Layers3,
                    title: "A considered shortlist",
                    text: "Every role in your collection is compared.",
                  },
                  {
                    icon: CheckCheck,
                    title: "Reasons you can review",
                    text: "See connections and what needs a closer look.",
                  },
                ].map(({ icon: Icon, title, text }) => (
                  <div key={title}>
                    <Icon className="mb-3 size-4 text-[#6d8463]" />
                    <h3 className="text-xs font-medium">{title}</h3>
                    <p className="mt-1.5 text-[11px] leading-5 text-muted-foreground">
                      {text}
                    </p>
                  </div>
                ))}
              </div>
            </section>
          </div>
          <footer className="mt-10 flex flex-wrap items-center justify-between gap-3 border-t border-border pt-5 text-[10px] text-muted-foreground">
            <p>Built for thoughtful career decisions.</p>
            <button
              onClick={() => setDialog("about")}
              className="flex items-center gap-1.5"
            >
              About matching & privacy
              <ArrowUpRight className="size-3" />
            </button>
          </footer>
        </main>
      </div>

      <Dialog
        open={dialog !== null}
        onOpenChange={(open) => {
          if (!open) setDialog(null);
        }}
      >
        <DialogContent
          className={cn(
            "max-h-[85dvh] overflow-y-auto",
            dialog === "compare" ? "sm:max-w-5xl" : "sm:max-w-2xl",
          )}
        >
          <DialogHeader>
            <DialogTitle>
              {dialog === "catalog"
                ? "The job collection"
                : dialog === "compare"
                  ? "Compare your options"
                  : "A closer look at matching"}
            </DialogTitle>
            <DialogDescription>
              {dialog === "catalog"
                ? catalog?.example
                  ? "Fictional example roles. Upload your own postings to compare real opportunities."
                  : "Your configured job collection. Availability depends on the source postings."
                : dialog === "compare"
                  ? "Review the tradeoffs across up to three roles. Preferences guide reviews; check the actual requirements."
                  : "A useful starting point for your next step."}
            </DialogDescription>
          </DialogHeader>
          {dialog === "catalog" && (
            <div className="divide-y divide-border">
              {catalog?.jobs.map((job) => (
                <button
                  key={job.job_id}
                  onClick={() => setDetail(job)}
                  className="flex w-full items-center justify-between gap-3 py-4 text-left"
                >
                  <div>
                    <p className="text-sm font-medium">{job.title}</p>
                    <p className="mt-1 text-xs text-muted-foreground">
                      {job.company} · {job.location} · {job.work_type}
                    </p>
                  </div>
                  <ArrowUpRight className="size-4 shrink-0 text-muted-foreground" />
                </button>
              ))}
              {!catalog && (
                <p className="py-5 text-sm text-muted-foreground">
                  Connect the matching service to load your collection.
                </p>
              )}
            </div>
          )}
          {dialog === "about" && (
            <div className="space-y-5 py-2 text-sm leading-6 text-muted-foreground">
              <p>
                <strong className="text-foreground">
                  Start with the right collection.
                </strong>{" "}
                Shortlist compares your resume with the provided jobs. It does
                not search job boards. The included jobs and sample resume are
                fictional; upload a JSON collection for your own opportunities.
              </p>
              <p>
                <strong className="text-foreground">Two ways to review.</strong>{" "}
                In live mode, a shared relevance model compares every role.
                Choose one overall reviewer, or independent skills, requirements
                and evidence reviewers. Source-grounded findings explain
                connections and missing information. More reviewers do not
                guarantee better results.
              </p>
              <p>
                <strong className="text-foreground">Demo mode.</strong>{" "}
                Demonstrates the workflow with deterministic text overlap. It
                does not call AI models, evaluate preferences, or verify
                qualifications.
              </p>
              <p>
                <strong className="text-foreground">Your data.</strong> Original
                files are parsed in memory, not saved. Extracted text stays
                temporarily in the private queue and is removed after matching;
                pending requests expire within an hour. Results, including
                supporting resume quotes, expire an hour after completion. You
                can delete completed results sooner. Live mode sends text to the
                model provider configured by the operator.
              </p>
              <p>
                <strong className="text-foreground">
                  Make the final call.
                </strong>{" "}
                Rankings are relative to your collection, not hiring
                probabilities. Unknown evidence is not a confirmed skill gap.
                Review the full posting, requirements and employer before
                applying.
              </p>
            </div>
          )}
          {dialog === "compare" && (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[540px] border-collapse text-left text-xs">
                <caption className="sr-only">
                  Comparison of selected job recommendations
                </caption>
                <thead>
                  <tr>
                    <th className="w-24 border-b p-3 font-medium">Role</th>
                    {results
                      .filter((m) => selected.includes(m.job_id))
                      .map((m) => (
                        <th
                          key={m.job_id}
                          className="min-w-44 border-b p-3 font-medium"
                        >
                          <span className="text-primary">#{m.rank}</span>{" "}
                          {m.title}
                          <span className="mt-1 block font-normal text-muted-foreground">
                            {m.company}
                          </span>
                        </th>
                      ))}
                  </tr>
                </thead>
                <tbody>
                  {[
                    "Location",
                    "Work style",
                    "Listed salary",
                    "Connections",
                    "To investigate",
                    "Review",
                  ].map((label, idx) => (
                    <tr key={label}>
                      <th className="border-b p-3 align-top font-medium">
                        {label}
                      </th>
                      {results
                        .filter((m) => selected.includes(m.job_id))
                        .map((m) => (
                          <td
                            key={m.job_id}
                            className="border-b p-3 align-top leading-5 text-muted-foreground"
                          >
                            {
                              [
                                m.location,
                                m.work_type,
                                m.salary || "Not listed",
                                m.strengths.join("; ") ||
                                  "No supported findings",
                                m.gaps.join("; ") ||
                                  "Review the full description",
                                m.review_status,
                              ][idx]
                            }
                          </td>
                        ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </DialogContent>
      </Dialog>
      <Dialog
        open={!!detail}
        onOpenChange={(open) => {
          if (!open) setDetail(null);
        }}
      >
        <DialogContent className="max-h-[85dvh] overflow-y-auto sm:max-w-2xl">
          <DialogHeader>
            <DialogTitle>{detail?.title}</DialogTitle>
            <DialogDescription>
              {detail?.company} · {detail?.location}
            </DialogDescription>
          </DialogHeader>
          <div className="flex flex-wrap gap-2">
            <Badge variant="secondary">{detail?.work_type}</Badge>
            {detail?.salary && <Badge variant="outline">{detail.salary}</Badge>}
          </div>
          <p className="whitespace-pre-wrap text-sm leading-7 text-muted-foreground">
            {detail?.description}
          </p>
          {detail?.url ? (
            <Button asChild>
              <a href={detail.url} target="_blank" rel="noopener noreferrer">
                Open original posting
                <ArrowUpRight />
              </a>
            </Button>
          ) : (
            <p className="text-xs text-muted-foreground">
              No original posting link was provided.
            </p>
          )}
        </DialogContent>
      </Dialog>
    </div>
  );
}

function EmptyResults({ onSample }: { onSample: () => void }) {
  return (
    <div className="overflow-hidden rounded-xl border border-border bg-white">
      <div className="dot-grid relative flex h-[210px] items-center justify-center border-b border-border bg-[#f5f7ef]">
        <div className="absolute h-40 w-40 rounded-full border border-[#dce4d2]" />
        <div className="absolute h-56 w-56 rounded-full border border-[#e3e9dc]" />
        <div className="relative w-[206px] rotate-[-7deg] rounded-xl border border-[#d8dfd0] bg-white px-5 py-4 shadow-[0_8px_30px_#465b3010]">
          <div className="flex items-center justify-between">
            <span className="flex size-8 items-center justify-center rounded-lg bg-[#edf2e5]">
              <BriefcaseBusiness className="size-4 text-primary" />
            </span>
            <span className="text-[9px] tracking-widest text-muted-foreground">
              YOUR NEXT ROLE
            </span>
          </div>
          <div className="mt-4 h-2 w-32 rounded-full bg-[#dfe7d5]" />
          <div className="mt-2 h-1.5 w-24 rounded-full bg-[#edf0e9]" />
          <div className="mt-5 flex gap-1.5">
            <span className="rounded-full bg-[#eef2e6] px-2 py-1 text-[8px] text-primary">
              Your skills
            </span>
            <span className="rounded-full bg-[#f2f3ef] px-2 py-1 text-[8px] text-muted-foreground">
              New possibilities
            </span>
          </div>
        </div>
        <span className="absolute bottom-9 left-[calc(50%+64px)] flex size-11 rotate-12 items-center justify-center rounded-xl border-[4px] border-[#f5f7ef] bg-primary text-white">
          <Check className="size-5" />
        </span>
      </div>
      <div className="px-7 py-10 text-center">
        <span className="eyebrow text-[9px] text-[#809170]">
          Good things start with a connection
        </span>
        <h3 className="display mt-3 text-[31px] leading-tight">
          A role that fits your story.
        </h3>
        <p className="mx-auto mt-3 max-w-[330px] text-xs leading-6 text-muted-foreground">
          Add your resume, tell us what matters, and we’ll bring your five
          strongest matches into focus.
        </p>
        <Button
          variant="outline"
          size="sm"
          onClick={onSample}
          className="mt-6 text-xs"
        >
          <Plus />
          Try a sample resume
          <ArrowRight />
        </Button>
        <p className="mt-4 text-[10px] text-muted-foreground">
          No account needed. Just a place to begin.
        </p>
      </div>
    </div>
  );
}

function MatchCard({
  match,
  demo,
  selected,
  disabled,
  onSelect,
  onDetail,
}: {
  match: Match;
  demo: boolean;
  selected: boolean;
  disabled: boolean;
  onSelect: () => void;
  onDetail: () => void;
}) {
  const [expanded, setExpanded] = useState(false);
  return (
    <Card
      className={cn(
        "overflow-hidden shadow-none",
        match.rank === 1 && "border-[#a9bc9c]",
      )}
    >
      <CardContent className="p-5 sm:p-6">
        <div className="flex items-start gap-3">
          <span
            className={cn(
              "mt-0.5 flex size-9 shrink-0 items-center justify-center rounded-lg text-xs font-medium",
              match.rank === 1
                ? "bg-primary text-white"
                : "bg-[#f0f3ea] text-primary",
            )}
          >
            {String(match.rank).padStart(2, "0")}
          </span>
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-base font-semibold tracking-tight">
                {match.title}
              </h3>
              {match.rank === 1 && (
                <Badge
                  variant="secondary"
                  className="border-0 bg-[#edf2e3] text-[9px] font-normal text-[#526747]"
                >
                  Top in this collection
                </Badge>
              )}
            </div>
            <p className="mt-1 text-xs text-muted-foreground">
              {match.company}
            </p>
          </div>
          <label
            className={cn(
              "flex items-center gap-1.5 pt-1 text-[10px] text-muted-foreground",
              disabled && "opacity-40",
            )}
          >
            <input
              type="checkbox"
              checked={selected}
              disabled={disabled}
              onChange={onSelect}
              className="size-3.5 accent-[#205e4c]"
              aria-label={`Compare ${match.title}`}
            />
            <span className="hidden sm:inline">Compare</span>
          </label>
        </div>
        <div className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-2 text-[11px] text-muted-foreground">
          <span className="flex items-center gap-1">
            <MapPin className="size-3" />
            {match.location}
          </span>
          <span className="rounded bg-[#f2f4ee] px-2 py-0.5">
            {match.work_type}
          </span>
          {match.salary && <span>{match.salary}</span>}
        </div>
        <p className="mt-4 text-xs leading-6 text-muted-foreground">
          {match.explanation}
        </p>
        {match.strengths.length > 0 && (
          <div className="mt-3 flex flex-wrap gap-1.5">
            {match.strengths.map((skill, i) => (
              <span
                key={i}
                className="flex items-center gap-1 rounded border border-[#e0e7d6] bg-[#f6f8f0] px-2 py-1 text-[10px] text-[#526849]"
              >
                <Check className="size-2.5" />
                {skill}
              </span>
            ))}
          </div>
        )}
        <div className="mt-5 flex items-center justify-between gap-3 border-t border-border pt-3">
          <button
            onClick={() => setExpanded((v) => !v)}
            aria-expanded={expanded}
            className="flex items-center gap-1.5 text-[11px] text-primary"
          >
            Review the reasoning
            <ChevronDown
              className={cn(
                "size-3 transition-transform",
                expanded && "rotate-180",
              )}
            />
          </button>
          <button
            onClick={onDetail}
            className="flex items-center gap-1 text-[11px] font-medium"
          >
            View role
            <ArrowUpRight className="size-3" />
          </button>
        </div>
        {expanded && (
          <div className="mt-4 space-y-3 rounded-lg bg-[#f7f8f4] p-4 text-xs leading-5">
            <p className="font-medium">{match.review_status}</p>
            {match.findings.length ? (
              match.findings.map((f, i) => (
                <div key={i} className="border-t border-border pt-3">
                  <p className="font-medium">
                    {f.criterion}
                    <span className="ml-2 font-normal text-muted-foreground">
                      {f.status === "supported"
                        ? "Supported"
                        : f.status === "contradicted"
                          ? "Conflicting evidence"
                          : "Not established"}
                    </span>
                  </p>
                  {f.resume_quotes.map((q, n) => (
                    <p key={n} className="mt-1 text-muted-foreground">
                      Resume: “{q}”
                    </p>
                  ))}
                  {f.job_quotes.map((q, n) => (
                    <p key={n} className="mt-1 text-muted-foreground">
                      Posting: “{q}”
                    </p>
                  ))}
                </div>
              ))
            ) : (
              <p className="text-muted-foreground">
                {demo
                  ? "Demo mode finds shared wording. It does not verify skills or requirements. Read the full role before deciding."
                  : "No source-grounded findings are available for this role. Review the full posting and your experience before deciding."}
              </p>
            )}
            <p className="border-t border-border pt-3 text-[10px] text-muted-foreground">
              Missing evidence is a reason to investigate, not a confirmed lack
              of ability.
            </p>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
