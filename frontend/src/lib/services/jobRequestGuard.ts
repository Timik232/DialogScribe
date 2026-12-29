export function createJobRequestGuard() {
	let active = false;
	let disposed = false;

	return {
		start() {
			if (active || disposed) return null;
			active = true;
			let finished = false;
			return {
				current: () => !disposed && !finished,
				finish: () => {
					finished = true;
					active = false;
				}
			};
		},
		dispose() {
			disposed = true;
		}
	};
}
