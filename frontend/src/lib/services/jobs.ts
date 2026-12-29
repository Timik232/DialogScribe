import { fetchApi } from "$lib/services/api";

export interface JobSegment {
	text: string;
	start: number;
	end: number;
	speaker?: string;
	confidence?: number;
}

export interface JobStatus {
	id: string;
	status: "queued" | "processing" | "completed" | "failed" | "cancelled";
	stage: string;
	progress: number;
	filename?: string | null;
	created_at?: string | null;
	finished_at?: string | null;
	error?: string | null;
	parts_done?: number | null;
	parts_total?: number | null;
	speaker_count?: number | null;
	effective_mode?: "none" | "segments" | "hybrid" | "pyannote";
	warning?: string | null;
	retryable?: boolean;
	saved_transcription_id?: string | null;
	result?: {
		text: string;
		segments: JobSegment[];
		duration: number;
		language: string;
		synthetic_whole_file?: boolean;
	} | null;
}

/** A polling payload only needs a status; transcription jobs add their own fields. */
export interface PollableJob {
	status: "queued" | "processing" | "running" | "completed" | "failed" | "cancelled" | string;
}

export type JobEventHandler<T extends PollableJob = JobStatus> = (job: T) => void;

export interface PollerOptions<T extends PollableJob = JobStatus> {
	/** Endpoint polled for the job; defaults to the transcription job route. */
	path?: string;
	/** Milliseconds between polls while active; backs off when hidden or after failed polls. */
	intervalMs?: number;
	/** Hard cap for the backoff interval (hidden tab, failed polls). */
	maxIntervalMs?: number;
	onUpdate: JobEventHandler<T>;
	onError?: (err: unknown) => void;
}

/**
 * Polls a background job until it reaches a terminal state.
 *
 * Design notes (docs/design/background-jobs.md): short polling requests
 * survive every proxy idle timeout and page reloads, unlike long-lived
 * HTTP responses or WebSockets on mobile. When the tab becomes hidden the
 * interval backs off (mobile OSes throttle background timers anyway);
 * returning to the tab triggers an immediate poll so the user sees the
 * result the moment they come back.
 */
export class JobPoller<T extends PollableJob = JobStatus> {
	private timer: ReturnType<typeof setTimeout> | null = null;
	private cancelled = false;
	private inFlight = false;
	private failures = 0;
	private readonly path: string;
	private readonly intervalMs: number;
	private readonly maxIntervalMs: number;
	private readonly onUpdate: JobEventHandler<T>;
	private readonly onError?: (err: unknown) => void;

	constructor(private readonly jobId: string, opts: PollerOptions<T>) {
		this.path = opts.path ?? `/api/jobs/${this.jobId}`;
		this.intervalMs = opts.intervalMs ?? 2500;
		this.maxIntervalMs = opts.maxIntervalMs ?? 15000;
		this.onUpdate = opts.onUpdate;
		this.onError = opts.onError;
	}

	start(): void {
		this.cancelled = false;
		document.addEventListener("visibilitychange", this.onVisibility);
		this.poll();
	}

	stop(): void {
		this.cancelled = true;
		document.removeEventListener("visibilitychange", this.onVisibility);
		if (this.cancelled) {
			if (this.timer) clearTimeout(this.timer);
			this.timer = null;
		}
	}

	private onVisibility = (): void => {
		if (!this.cancelled && document.visibilityState === "visible") {
			if (this.timer) clearTimeout(this.timer);
			this.poll();
		}
	};

	/**
	 * Current poll interval: backs off in a hidden tab and after failed polls
	 * (network drop, server restart); a successful poll resets it.
	 */
	private currentInterval(): number {
		const hidden = document.visibilityState === "hidden";
		const factor = 3 ** Math.max(this.failures, hidden ? 1 : 0);
		return Math.min(this.intervalMs * factor, this.maxIntervalMs);
	}

	private async poll(): Promise<void> {
		// visibilitychange while a request is in flight must not stack a second
		// one: two parallel 401s would race the token refresh.
		if (this.cancelled || this.inFlight) return;
		this.inFlight = true;
		let job: T | null = null;
		let timer: ReturnType<typeof setTimeout> | undefined;
		try {
			// A request that never settles would otherwise stall the loop forever.
			job = await Promise.race([
				fetchApi<T>("GET", this.path),
				new Promise<null>((resolve) => {
					timer = setTimeout(() => resolve(null), REQUEST_TIMEOUT_MS);
				}),
			]);
		} catch (err) {
			this.failures += 1;
			this.onError?.(err);
		} finally {
			clearTimeout(timer);
			this.inFlight = false;
		}
		if (this.cancelled) return;
		if (job) {
			this.failures = 0;
			this.onUpdate(job);
			if (isTerminal(job)) return;
		} else if (!this.cancelled) {
			// Timed out: count it like a failed poll and keep going with backoff.
			this.failures += 1;
		}
		this.timer = setTimeout(() => void this.poll(), this.currentInterval());
	}
}

export function isTerminal(job: PollableJob): boolean {
	return job.status === "completed" || job.status === "failed" || job.status === "cancelled";
}

/** A single poll request longer than this counts as a failed poll (backoff), it must not stall the loop. */
const REQUEST_TIMEOUT_MS = 30_000;

export const STAGE_LABELS: Record<string, string> = {
	upload: "Загрузка файла",
	queued: "В очереди",
	preparing: "Подготовка",
	diarizing: "Разделение спикеров",
	transcribing: "Транскрибация",
	retrying: "Повторная обработка",
	saving: "Сохранение результата",
	done: "Готово",
	error: "Ошибка",
	asr_error: "Ошибка распознавания",
	cancelled: "Отменено",
};

export function stageLabel(stage: string): string {
	return STAGE_LABELS[stage] ?? stage;
}
