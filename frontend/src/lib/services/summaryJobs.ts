/**
 * Background summary jobs (docs/design/summary-long-request-timeout.md, variant C).
 *
 * `POST /api/summary/jobs` returns at once; the chain of LLM calls runs on the
 * server and the page polls for status and result. Nothing is persisted on the
 * server (owner's decision 2026-11-29): the job lives in process memory, so a
 * container restart loses it (404 on the next poll) and the only pointer to a
 * running job is the record in localStorage (see `rememberActiveSummaryJob`).
 */
import { fetchApi } from "$lib/services/api";
import { JobPoller, isTerminal } from "$lib/services/jobs";
import type { SummaryLayout } from "$lib/services/summaryLayout";

export interface SummaryJobStatus {
	id: string;
	status: "queued" | "running" | "completed" | "failed" | "cancelled";
	/** The DELETE arrived; the job ends after the current LLM call. */
	cancel_requested: boolean;
	stage: string;
	progress: number;
	chunks_done: number;
	chunks_total: number;
	result: { summary_markdown: string } | null;
	error: { code: string; message: string } | null;
	created_at: string;
	started_at: string | null;
	finished_at: string | null;
}

export interface SummaryJobInput {
	text: string;
	model?: string;
	template_key?: string;
}

/** Poll every 2 s; a hidden tab and failed polls back off (see JobPoller). */
const POLL_INTERVAL_MS = 2000;
/** Mirrors SUMMARY_JOB_TTL_S: after this the server has forgotten the job anyway. */
const ACTIVE_JOB_MAX_AGE_MS = 2 * 60 * 60 * 1000;

const ACTIVE_KEY = "ds.summary.activeJobId";

export function createSummaryJob(input: SummaryJobInput): Promise<SummaryJobStatus> {
	return fetchApi<SummaryJobStatus>("POST", "/api/summary/jobs", {
		body: JSON.stringify(input),
		headers: { "Content-Type": "application/json" },
	});
}

export function cancelSummaryJob(jobId: string): Promise<SummaryJobStatus> {
	return fetchApi<SummaryJobStatus>("DELETE", `/api/summary/jobs/${jobId}`);
}

/** Human-readable progress for the button while the job runs (null = the job is being created). */
export function summaryJobLabel(job: SummaryJobStatus | null): string {
	if (!job) return "Пересказ: подготовка…";
	if (job.cancel_requested && job.status !== "cancelled") return "Отмена после текущего вызова…";
	if (job.status === "queued") return "Пересказ: в очереди";
	if (job.status === "running") {
		if (job.stage === "reduce") return "Пересказ: объединение частей…";
		if (job.chunks_total > 0) {
			return `Пересказ: часть ${Math.min(job.chunks_done + 1, job.chunks_total)} из ${job.chunks_total}…`;
		}
		return "Пересказ: подготовка…";
	}
	return "Пересказ";
}

export const CANCELLED_MESSAGE = "Пересказ отменён";
const NOT_FOUND_MESSAGE = "Задание не найдено — запустите пересказ заново";

export function summaryJobFailure(job: SummaryJobStatus): string {
	if (job.status === "cancelled") return CANCELLED_MESSAGE;
	return job.error?.message ?? "Пересказ завершился с ошибкой";
}

/** What the page asked for when it started the job ("all" = summary, then mindmap and insights). */
export type SummaryJobMode = "summary" | "all";

export interface ActiveSummaryJob {
	id: string;
	/** Fingerprint of the transcript the job was started for (null for records written before fingerprints). */
	fingerprint: string | null;
	mode: SummaryJobMode;
	/** Presentation chosen for the summary input (absent on records written before layouts). */
	layout?: SummaryLayout;
	createdAt: number;
}

function parseActive(): ActiveSummaryJob | null {
	let raw: string | null = null;
	try {
		raw = localStorage.getItem(ACTIVE_KEY);
	} catch {
		return null;
	}
	if (!raw) return null;
	try {
		const parsed = JSON.parse(raw) as Partial<ActiveSummaryJob>;
		if (!parsed || typeof parsed.id !== "string") throw new Error("no id");
		return {
			id: parsed.id,
			fingerprint: typeof parsed.fingerprint === "string" ? parsed.fingerprint : null,
			mode: parsed.mode === "all" ? "all" : "summary",
			layout:
				parsed.layout === "plain" || parsed.layout === "timestamps" || parsed.layout === "diarization"
					? parsed.layout
					: undefined,
			createdAt: typeof parsed.createdAt === "number" ? parsed.createdAt : Date.now(),
		};
	} catch {
		// Written by an earlier build: a bare job id.
		return { id: raw, fingerprint: null, mode: "summary", createdAt: Date.now() };
	}
}

/** Remember a running job so a reloaded page can pick it up again. */
export function rememberActiveSummaryJob(
	jobId: string,
	fingerprint: string,
	mode: SummaryJobMode = "summary",
	layout?: SummaryLayout,
): void {
	try {
		const record: ActiveSummaryJob = { id: jobId, fingerprint, mode, createdAt: Date.now() };
		if (layout) record.layout = layout;
		localStorage.setItem(ACTIVE_KEY, JSON.stringify(record));
	} catch {
		// Storage unavailable (private mode): the job still runs, only re-attaching after a reload is lost.
	}
}

/** Forget a finished job — unless a newer job replaced it in the meantime. */
export function forgetActiveSummaryJob(jobId: string): void {
	try {
		const active = parseActive();
		if (!active || active.id === jobId) localStorage.removeItem(ACTIVE_KEY);
	} catch {
		// ignore
	}
}

/** The job a reload should re-attach to, or null (none, or older than the server keeps it). */
export function activeSummaryJob(): ActiveSummaryJob | null {
	const active = parseActive();
	if (!active) return null;
	if (Date.now() - active.createdAt > ACTIVE_JOB_MAX_AGE_MS) {
		forgetActiveSummaryJob(active.id);
		return null;
	}
	return active;
}

export interface SummaryJobWatch {
	/** Resolves with the summary markdown; rejects with `Error` on failure. */
	promise: Promise<string>;
	stop(): void;
}

/**
 * Poll a job until it ends.
 *
 * Network errors never end the watch: the job keeps running on the server for
 * tens of minutes, so the poller backs off and retries and the remembered job
 * id stays in place for a later reload. Only a terminal status (result or
 * failure) or a 404 (server restarted — jobs are in memory) ends it.
 */
export function watchSummaryJob(
	jobId: string,
	onUpdate?: (job: SummaryJobStatus) => void,
	onPollError?: (err: unknown) => void,
	intervalMs: number = POLL_INTERVAL_MS,
): SummaryJobWatch {
	let resolveFn!: (markdown: string) => void;
	let rejectFn!: (err: Error) => void;
	const promise = new Promise<string>((resolve, reject) => {
		resolveFn = resolve;
		rejectFn = reject;
	});

	const finish = (err: Error | null, markdown = "") => {
		forgetActiveSummaryJob(jobId);
		poller.stop();
		if (err) rejectFn(err);
		else resolveFn(markdown);
	};

	const poller = new JobPoller<SummaryJobStatus>(jobId, {
		path: `/api/summary/jobs/${jobId}`,
		intervalMs,
		onUpdate: (job) => {
			onUpdate?.(job);
			if (job.status === "completed" && job.result) finish(null, job.result.summary_markdown);
			else if (isTerminal(job)) finish(new Error(summaryJobFailure(job)));
		},
		onError: (err) => {
			onPollError?.(err);
			if (err instanceof Error && /API error 404/.test(err.message)) {
				finish(new Error(NOT_FOUND_MESSAGE));
			}
			// Anything else (network, 5xx): keep polling with backoff.
		},
	});
	poller.start();

	return { promise, stop: () => poller.stop() };
}
