import { test, expect } from '@playwright/test';

// End-to-End smoke test covering Landing -> Login -> Dashboard -> Fraud Scoring -> Investigations
test.describe('FinGuard AI E2E Flow', () => {
  test('landing page loads and admin can sign in and inspect dashboard', async ({ page }) => {
    await page.goto('http://localhost:5173/');
    await expect(page.getByText('FinGuard AI')).toBeVisible();

    await page.getByRole('link', { name: /Sign In/i }).first().click();
    await page.getByRole('button', { name: 'Admin' }).click();
    await page.getByRole('button', { name: /^Sign In$/i }).click();

    await expect(page.getByText('Security Command Center')).toBeVisible({ timeout: 10_000 });
    await page.getByRole('link', { name: 'Fraud Detection' }).click();
    await expect(page.getByText('Interactive Transaction Risk Scorer')).toBeVisible();

    await page.getByRole('button', { name: /Predict Fraud Risk/i }).click();
    await expect(page.getByText('Fraud Probability')).toBeVisible({ timeout: 10_000 });

    await page.getByRole('link', { name: 'Investigations' }).click();
    await expect(page.getByText(/Auto-Blocked:/i)).toBeVisible();
  });
});
