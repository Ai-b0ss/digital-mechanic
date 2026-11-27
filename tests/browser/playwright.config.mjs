import { defineConfig } from "@playwright/test";

const baseURL = process.env.DM_BROWSER_BASE_URL;
if (!/^http:\/\/127\.0\.0\.1:\d+$/.test(baseURL ?? "")) {
  throw new Error("Start the fixture stack with python -m scripts.browser_e2e.");
}

export default defineConfig({
  testDir: ".",
  reporter: process.env.DM_BROWSER_REPORT
    ? [["list"], ["json", { outputFile: process.env.DM_BROWSER_REPORT }]]
    : "list",
  use: {
    baseURL,
    browserName: "chromium",
    launchOptions: { executablePath: process.env.DM_CHROMIUM_PATH },
  },
});
