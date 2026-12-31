const path = require('node:path');
const { chromium } = require('playwright');

async function buildReport(sourceDir, pdfFileName) {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    await page.goto('file://' + path.join(sourceDir, 'report.html'));
    await page.pdf({
      path: path.join(sourceDir, '..', pdfFileName),
      format: 'A4',
      printBackground: true,
      preferCSSPageSize: true,
    });
  } finally {
    await browser.close();
  }
}

module.exports = function runReportBuild(sourceDir, pdfFileName) {
  buildReport(sourceDir, pdfFileName).catch((error) => {
    console.error('Failed to build report:', error);
    process.exitCode = 1;
  });
};
