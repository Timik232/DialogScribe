import { fetchApi } from "$lib/services/api";
import { JobPoller, isTerminal } from "$lib/services/jobs";

/**
 * Background summary job (docs/design/summary-long-request-timeout.md).
 *
 * A summary of a long transcript is a chain of dozens of LLM calls; run
 * inside one HTTP request it is cut by the reverse proxy after 600 s and the
 * result is lost. The job is created in one short request, the chain runs on
 * the server detached from this page, and the result is picked up by polling.
 * Nothing is saved: the markdown arrives through the poll only.
 */

export interface SummaryJobStatus {
	id: string;
	status: "queued" | "running" | "completed" | "failed" | "cancelled";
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

/** Polls every 2 s; a hidden tab backs off (see JobPoller). */
const POLL_INTERVAL_MS = 2000;
/** Consecutive failed polls (network, server down) before we give up. */
const MAX_POLL_FAILURES = 10;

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

/** Button text while the job runs: «Пересказ: часть 12 из 39…». */
export function summaryJobLabel(job: SummaryJobStatus | null): string {
	if (!job) return "Пересказ…";
	if (job.status === "queued") return "Пересказ в очереди…";
	if (job.stage === "map" && job.chunks_total > 0) {
		return `Пересказ: часть ${job.chunks_done} из ${job.chunks_total}…`;
	}
	if (job.stage === "reduce") return "Объединение частей…";
	return "Пересказ…";
}

/** Message shown when the user cancelled a job (the page does not treat it as an error). */
export const CANCELLED_MESSAGE = "Пересказ отменён";

/** Message shown when a job ends without a result. */
export function summaryJobFailure(job: SummaryJobStatus): Error {
	if (job.status === "cancelled") return new Error(CANCELLED_MESSAGE);
	return new Error(job.error?.message ?? "Ошибка генерации саммари");
}

/**
 * Remembers the running job so a reloaded page can re-attach to it: the job
 * itself does not depend on this page, only the display does.
 */
export function rememberActiveSummaryJob(jobId: string | null): void {
	try {
		if (jobId) localStorage.setItem(ACTIVE_KEY, jobId);
		else localStorage.removeItem(ACTIVE_KEY);
	} catch {
		// storage unavailable (private mode) — the job still runs server-side
	}
}

export function activeSummaryJobId(): string | null {
	try {
		return localStorage.getItem(ACTIVE_KEY);
	} catch {
		return null;
	}
}

export interface SummaryJobWatch {
	/** Resolves with the summary markdown; rejects with an Error otherwise. */
	promise: Promise<string>;
	/** Stops polling only — the server-side job keeps running. */
	stop(): void;
}

/**
 * Poll a summary job to its terminal state.
 *
 * Failure handling: a vanished job (404 — the server was restarted, jobs are
 * in memory) or {@link MAX_POLL_FAILURES} consecutive failed polls rejects the
 * promise; single network errors are ignored.
 */
export function watchSummaryJob(
	jobId: string,
	onUpdate?: (job: SummaryJobStatus) => void,
	intervalMs = POLL_INTERVAL_MS
): SummaryJobWatch {
	let failures = 0;
	let resolveFn!: (markdown: string) => void;
	let rejectFn!: (err: Error) => void;
	const promise = new Promise<string>((resolve, reject) => {
		resolveFn = resolve;
		rejectFn = reject;
	});

	const finish = (err: Error | null, markdown = ""): void => {
		rememberActiveSummaryJob(null);
		poller.stop();
		if (err) rejectFn(err);
		else resolveFn(markdown);
	};

	const poller = new JobPoller<SummaryJobStatus>(jobId, {
		path: `/api/summary/jobs/${jobId}`,
		intervalMs,
		onUpdate: (job) => {
			failures = 0;
			onUpdate?.(job);
			if (job.status === "completed") {
				finish(null, job.result?.summary_markdown ?? "");
			} else if (isTerminal(job)) {
				finish(summaryJobFailure(job));
			}
		},
		onError: (err) => {
			failures += 1;
			const message = err instanceof Error ? err.message : String(err);
			if (message.startsWith("API error 404")) {
				finish(new Error("Задание не найдено — возможно, сервер перезапускался. Запустите пересказ заново."));
			} else if (failures >= MAX_POLL_FAILURES) {
				finish(new Error("Нет связи с сервером — пересказ продолжается в фоне, обновите страницу позже."));
			}
		},
	});

	rememberActiveSummaryJob(jobId);
	poller.start();

	return {
		promise,
		stop: () => poller.stop(),
	};
}
