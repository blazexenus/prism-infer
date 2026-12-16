import { spawn } from "node:child_process";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HOST = "127.0.0.1";
const PORT = 5174;
const POLL_INTERVAL_MS = 200;
const TIMEOUT_MS = 20_000;
const PROBE_TIMEOUT_MS = 180;

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const USE_SHELL = process.platform === "win32";

function probeTcp(host, port) {
	return new Promise((resolve) => {
		const socket = new net.Socket();
		let settled = false;
		const finish = (ok) => {
			if (settled) return;
			settled = true;
			socket.destroy();
			resolve(ok);
		};
		socket.setTimeout(PROBE_TIMEOUT_MS);
		socket.once("connect", () => finish(true));
		socket.once("timeout", () => finish(false));
		socket.once("error", () => finish(false));
		socket.connect(port, host);
	});
}

function sleep(ms) {
	return new Promise((resolve) => setTimeout(resolve, ms));
}

function terminateChild(child, signal = "SIGTERM") {
	if (!child || child.exitCode !== null || child.signalCode !== null) {
		return;
	}
	try {
		child.kill(signal);
	} catch {
		// Process may have already exited.
	}
}

async function main() {
	let viteChild = null;
	let cargoChild = null;
	let shuttingDown = false;

	const cleanup = (signal) => {
		if (shuttingDown) return;
		shuttingDown = true;
		terminateChild(cargoChild, signal);
		terminateChild(viteChild, signal);
	};

	const onSigInt = () => cleanup("SIGINT");
	const onSigTerm = () => cleanup("SIGTERM");
	process.on("SIGINT", onSigInt);
	process.on("SIGTERM", onSigTerm);

	try {
		const alreadyListening = await probeTcp(HOST, PORT);
		if (!alreadyListening) {
			let viteExitInfo = null;
			viteChild = spawn("pnpm", ["--filter", "@prism-infer/web", "dev"], {
				cwd: ROOT_DIR,
				stdio: "inherit",
				shell: USE_SHELL,
			});
			viteChild.once("exit", (code, signal) => {
				viteExitInfo = { code, signal };
			});
			viteChild.once("error", (err) => {
				viteExitInfo = { code: 1, signal: null, err };
			});

			const deadline = Date.now() + TIMEOUT_MS;
			while (!shuttingDown) {
				if (await probeTcp(HOST, PORT)) {
					break;
				}
				if (viteExitInfo) {
					const detail = viteExitInfo.err
						? viteExitInfo.err.message
						: `code=${viteExitInfo.code ?? "null"} signal=${viteExitInfo.signal ?? "none"}`;
					console.error(
						`[dev-desktop] Vite dev server exited before ${HOST}:${PORT} became ready (${detail})`,
					);
					process.exitCode =
						viteExitInfo.code && viteExitInfo.code !== 0 ? viteExitInfo.code : 1;
					return;
				}
				if (Date.now() >= deadline) {
					console.error(
						`[dev-desktop] Timed out after ${TIMEOUT_MS}ms waiting for ${HOST}:${PORT}`,
					);
					terminateChild(viteChild, "SIGTERM");
					process.exitCode = 1;
					return;
				}
				await sleep(POLL_INTERVAL_MS);
			}
		}

		if (shuttingDown) {
			process.exitCode = 130;
			return;
		}

		cargoChild = spawn(
			"cargo",
			["run", "-p", "prism-desktop", "--features", "desktop-shell"],
			{
				cwd: ROOT_DIR,
				stdio: "inherit",
				shell: USE_SHELL,
			},
		);

		const exitCode = await new Promise((resolve) => {
			cargoChild.once("error", (err) => {
				console.error(`[dev-desktop] Failed to start cargo: ${err.message}`);
				resolve(1);
			});
			cargoChild.once("exit", (code, signal) => {
				if (signal) {
					resolve(128 + (signal === "SIGINT" ? 2 : 15));
				} else {
					resolve(code ?? 1);
				}
			});
		});

		process.exitCode = exitCode;
	} finally {
		process.off("SIGINT", onSigInt);
		process.off("SIGTERM", onSigTerm);
		terminateChild(viteChild, "SIGTERM");
	}
}

await main();
