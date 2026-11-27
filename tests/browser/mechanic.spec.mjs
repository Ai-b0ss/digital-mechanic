import { expect, test } from "@playwright/test";

const c1 = JSON.parse(process.env.DM_BROWSER_C1);
const c3 = JSON.parse(process.env.DM_BROWSER_C3);

function waitForApi(page, method, suffix) {
  return page.waitForResponse(
    (res) => res.request().method() === method && new URL(res.url()).pathname.endsWith(suffix),
  );
}

async function selectRecording(page, [vehicle, session]) {
  await page.goto("/");
  const vehicleSelect = page.getByLabel("Транспортное средство");
  const sessionSelect = page.getByLabel("Акустическая запись");
  const diagnose = page.getByRole("button", { name: "Проверить запись" });
  await expect(diagnose).toBeEnabled();
  if (await vehicleSelect.inputValue() !== vehicle) {
    await vehicleSelect.selectOption(vehicle);
    await expect(diagnose).toBeEnabled();
  }
  if (await sessionSelect.inputValue() !== session) {
    const selected = waitForApi(page, "POST", "/select");
    await sessionSelect.selectOption(session);
    expect((await selected).status()).toBe(200);
  }
  await expect(vehicleSelect).toHaveValue(vehicle);
  await expect(sessionSelect).toHaveValue(session);
}

async function diagnose(page, expectedState, pair) {
  const response = waitForApi(page, "POST", "/diagnose");
  await page.getByRole("button", { name: "Проверить запись" }).click();
  const result = await response;
  expect(result.status()).toBe(200);
  const data = await result.json();
  expect(data.state).toBe(expectedState);
  if (expectedState !== "RECORDING_FAILURE") {
    expect(data.diagnosis).toMatchObject({ vehicle_id: pair[0], session_id: pair[1] });
  }
}

test("C1 and source viewer: confirm a fixture ticket through the browser", async ({ page }) => {
  await selectRecording(page, c1);
  await diagnose(page, "DIAGNOSED_ANOMALY", c1);
  await page.getByRole("button", { name: "Черновик заявки", exact: true }).click();
  const ticket = page.getByRole("dialog", { name: "Заявка на дефектовку в ТОиР" });
  const draftResponse = waitForApi(page, "POST", "/ticket-drafts");
  await ticket.getByRole("button", { name: "Подготовить черновик" }).click();
  expect((await draftResponse).status()).toBe(200);

  const citation = ticket.locator("button[data-document-id][data-pdf-page]").first();
  const documentId = await citation.getAttribute("data-document-id");
  const pdfPage = await citation.getAttribute("data-pdf-page");
  const sourceResponse = waitForApi(page, "GET", `/manuals/${documentId}/pages/${pdfPage}`);
  await citation.click();
  expect((await sourceResponse).status()).toBe(200);
  const source = page.getByRole("dialog", { name: "Источник руководства" });
  await expect(source.getByText(`Стр. ${pdfPage}`, { exact: true })).toBeVisible();
  await expect(source.getByRole("heading", { name: "Текст страницы" })).toBeVisible();
  await source.getByRole("button", { name: "Закрыть источник" }).click();

  await page.getByRole("button", { name: "Черновик заявки", exact: true }).click();
  const confirmation = ticket.getByRole("button", { name: "Подтвердить и отправить заявку" });
  const ack = ticket.getByRole("checkbox", { name: /подтверждаю осмотр/ });
  if (await ack.isVisible()) {
    await expect(ack).not.toBeChecked();
    await expect(confirmation).toBeDisabled();
    await ack.check();
  }
  const submitted = waitForApi(page, "POST", "/confirm");
  await confirmation.click();
  const result = await submitted;
  expect(result.status()).toBe(201);
  const body = await result.json();
  expect(body.ticket_id).toMatch(/^TKT-\d+$/);
  await expect(ticket.getByRole("status")).toContainText(body.ticket_id);
  await expect(confirmation).toBeDisabled();
});

test("C2: submit a follow-up question as text and render the answer", async ({ page }) => {
  await selectRecording(page, c1);
  await diagnose(page, "DIAGNOSED_ANOMALY", c1);
  const question = "Можно ли своим ходом перегнать машину на базу?";
  const input = page.locator("#chat-input");
  await input.fill(question);
  const message = waitForApi(page, "POST", "/messages");
  await input.press("Enter");
  const result = await message;
  expect(result.status()).toBe(200);
  const { content } = await result.json();
  expect(content).toBeTruthy();
  const timeline = page.getByRole("log");
  await expect(timeline).toContainText(question);
  await expect(timeline).toContainText(content, { timeout: 5000 });
});

test("C3 on mobile: a bad recording cannot create a ticket", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await selectRecording(page, c3);
  await diagnose(page, "RECORDING_FAILURE", c3);
  await expect(page.getByRole("button", { name: "Черновик заявки", exact: true })).toBeDisabled();
  await expect(page.locator("#verdict-card")).toContainText("Сбой записи");
  await expect(page.locator("#verdict-card")).toContainText(/повтор/i);
});
