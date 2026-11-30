/** What the demo's recorder and its server script share. */

/** Playwright runs this file under Node, which this project does not type. */
declare const process: { env: Record<string, string | undefined> };

/** The recording server's port (`STUDIO_DEMO_PORT` moves it); its setup
 * server uses the next one. */
export const DEMO_PORT = Number(process.env.STUDIO_DEMO_PORT ?? 1435);
export const DEMO_TOKEN = "demo-token-0123456789abcdefghij";
