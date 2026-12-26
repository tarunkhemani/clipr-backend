const assert = require("node:assert/strict");
const { chromium } = require(process.env.CLIPR_PLAYWRIGHT_MODULE);

async function main() {
  const [origin, password, setup] = process.argv.slice(2);
  const browser = await chromium.launch({
    channel: "chrome",
    headless: true,
    args: ["--no-proxy-server", "--host-resolver-rules=MAP www.facebook.com ~NOTFOUND"],
  });
  try {
    const page = await browser.newPage({
      httpCredentials: { username: "owner", password, origin },
      ignoreHTTPSErrors: true,
      viewport: { width: 360, height: 650 },
    });
    page.setDefaultTimeout(8000);
    const posts = [];
    const diagnostics = [];
    page.on("request", request => {
      if (request.method() === "POST") posts.push(new URL(request.url()).pathname);
    });
    page.on("response", response => diagnostics.push(`${response.status()} ${new URL(response.url()).pathname}`));
    page.on("console", message => { if (message.type() === "error") diagnostics.push(message.text()); });
    let login;
    try {
      await page.goto(origin + setup);
      [login] = await Promise.all([
        page.waitForRequest(request => request.url().startsWith("https://www.facebook.com/dialog/oauth?")),
        page.getByRole("button", { name: "Continue to Meta" }).click(),
      ]);
    } catch (error) {
      console.error(diagnostics);
      throw error;
    }
    assert.deepEqual(posts, ["/api/v1/publishing/session", "/api/v1/publishing/instagram/connect"]);
    assert.equal(login.method(), "GET");
    assert.ok(login.isNavigationRequest());
    assert.ok(new URL(login.url()).searchParams.get("state"));
    const cookies = await page.context().cookies(origin);
    assert.ok(cookies.some(cookie => cookie.name === "__Host-clipr-publishing" && cookie.secure && cookie.httpOnly));
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
