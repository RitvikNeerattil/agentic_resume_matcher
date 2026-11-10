import { expect, test } from "@playwright/test";
import path from "node:path";

test("upload, rank, review, compare, reconnect and delete", async ({
  page,
}, testInfo) => {
  const errors: string[] = [];
  page.on("pageerror", (err) => errors.push(err.message));
  await page.goto("/");
  await expect(
    page.getByRole("heading", { level: 1, name: /Your experience/ }),
  ).toBeVisible();
  await expect(page.getByText("You’re in demo mode.")).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBeTruthy();
  await page.screenshot({
    path: testInfo.outputPath("empty.png"),
    fullPage: true,
  });
  await expect(
    page.getByRole("button", { name: "Find my matches" }),
  ).toBeDisabled();
  await page
    .locator("#resume")
    .setInputFiles(path.resolve("public/sample-resume.txt"));
  await page.getByRole("button", { name: "Find my matches" }).click();
  await expect(
    page.getByRole("heading", { name: "Full Stack Engineer", exact: true }),
  ).toBeVisible({ timeout: 40_000 });
  await expect(
    page.getByText("Top 5 of 12 roles", { exact: false }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "View role", exact: true }),
  ).toHaveCount(5);
  await page
    .getByRole("button", { name: "Review the reasoning" })
    .first()
    .click();
  await expect(
    page.getByText("Text overlap only", { exact: true }),
  ).toBeVisible();
  await page
    .getByRole("checkbox", { name: "Compare Full Stack Engineer" })
    .check();
  await page
    .getByRole("checkbox", { name: "Compare Backend Engineer" })
    .check();
  await page.getByRole("button", { name: "Compare (2)", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Compare your options" }),
  ).toBeVisible();
  await expect(page.getByRole("table")).toContainText("Full Stack Engineer");
  await page.getByRole("button", { name: "Close", exact: true }).click();
  await page
    .getByRole("button", { name: "View role", exact: true })
    .first()
    .click();
  await expect(page.getByRole("dialog")).toContainText("PostgreSQL");
  await page.getByRole("button", { name: "Close", exact: true }).click();
  await page.screenshot({
    path: testInfo.outputPath("results.png"),
    fullPage: true,
  });
  await page.reload();
  await expect(
    page.getByRole("heading", { name: "Full Stack Engineer", exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Delete this comparison" }).click();
  await expect(
    page.getByRole("heading", { name: "A role that fits your story." }),
  ).toBeVisible();
  expect(errors).toEqual([]);
});

test("sample flow, job template and unsupported upload", async ({ page }) => {
  await page.goto("/");
  await page
    .getByRole("button", { name: "Use a sample resume", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: /Change resume: alex-morgan-sample.txt/ }),
  ).toBeVisible();
  await page.locator("#resume").setInputFiles({
    name: "resume.exe",
    mimeType: "application/octet-stream",
    buffer: Buffer.from("Invalid resume"),
  });
  await expect(page.getByRole("main").getByRole("alert")).toContainText(
    "Choose a PDF, DOCX or TXT",
  );
  await page.getByRole("tab", { name: "Your own jobs" }).click();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download template" }).click();
  expect((await download).suggestedFilename()).toBe("jobs-template.json");
  await page.getByRole("button", { name: "Explore job collection" }).click();
  await expect(
    page.getByRole("heading", { name: "The job collection" }),
  ).toBeVisible();
  await expect(page.getByRole("dialog")).toContainText(
    "Fictional example roles",
  );
});

test("backend errors are actionable", async ({ page }) => {
  await page.route("**/api/catalog", (route) =>
    route.fulfill({
      status: 503,
      json: { detail: "The matching service is unavailable." },
    }),
  );
  await page.goto("/");
  await expect(page.getByRole("main").getByRole("alert")).toContainText(
    "matching service is unavailable",
  );
  await expect(page.getByRole("button", { name: "Reconnect" })).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Find my matches" }),
  ).toBeDisabled();
});

test("a hidden tab pauses status calls and reconnects when visible", async ({
  page,
}) => {
  await page.clock.install();
  const id = "a".repeat(48);
  let polls = 0;
  await page.route("**/api/matches", (route) =>
    route.fulfill({ status: 202, json: { id, status: "queued" } }),
  );
  await page.route(`**/api/matches/${id}`, (route) => {
    polls++;
    return route.fulfill({
      json: { id, status: "queued", stage: "Waiting for reviewers" },
    });
  });
  await page.goto("/");
  await page
    .locator("#resume")
    .setInputFiles(path.resolve("public/sample-resume.txt"));
  await page.getByRole("button", { name: "Find my matches" }).click();
  await expect(
    page.getByText("Waiting for reviewers", { exact: true }),
  ).toBeVisible();
  await page.evaluate(() => {
    Object.defineProperty(document, "hidden", {
      configurable: true,
      value: true,
    });
    document.dispatchEvent(new Event("visibilitychange"));
  });
  const before = polls;
  await page.clock.fastForward(120_000);
  expect(polls).toBe(before);
  await page.evaluate(() => {
    Object.defineProperty(document, "hidden", {
      configurable: true,
      value: false,
    });
    document.dispatchEvent(new Event("visibilitychange"));
  });
  await expect.poll(() => polls).toBeGreaterThan(before);
});
