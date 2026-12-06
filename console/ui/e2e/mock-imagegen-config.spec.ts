import { test, expect } from './fixtures/base.fixture';

// ================================================================
// ImageGen — model auto-config (steps + guidance scale)
// Model selection auto-configures parameters
// ================================================================

test.describe('ImageGen — model auto-config', () => {
  test('selecting a model updates steps and guidance scale', async ({ page }) => {
    // Mock the models list endpoint with two models
    await page.route('**/v1/images/models', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          models: [
            {
              id: 'lcm-default',
              repo_id: 'test/lcm-default',
              presets: {
                fast: { steps: 2, guidance_scale: 1.0 },
                balanced: { steps: 4, guidance_scale: 1.0 },
                quality: { steps: 8, guidance_scale: 1.5 },
              },
            },
            {
              id: 'sdxl-turbo',
              repo_id: 'test/sdxl-turbo',
              presets: {
                fast: { steps: 3, guidance_scale: 2.5 },
                balanced: { steps: 6, guidance_scale: 2.5 },
                quality: { steps: 8, guidance_scale: 2.5 },
              },
            },
          ],
        }),
      });
    });

    await page.goto('/image-generate');
    await expect(page.locator('main').getByRole('heading', { name: 'Image Generation' })).toBeVisible();

    // Wait for models to load in the dropdown
    await expect(page.locator('select').first()).toContainText('lcm-default');

    // Show advanced settings to see Steps and Guidance Scale
    await page.getByText('Show Advanced Settings').click();

    // Default model steps should be 4
    await expect(page.getByText('Steps (4)')).toBeVisible();

    // Select second model: its balanced preset is 6 steps
    await page.locator('select').first().selectOption('sdxl-turbo');
    await expect(page.getByText('Steps (6)')).toBeVisible();

    // Choose the quality preset: the model's 8 steps
    await page.locator('select').nth(1).selectOption('high');
    await expect(page.getByText('Steps (8)')).toBeVisible();
  });

  test('the request sends quality alone until a slider is moved', async ({ page }) => {
    await page.route('**/v1/images/models', (route) => route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ models: [{ id: 'default', repo_id: 'test/lcm', presets: {
        fast: { steps: 2, guidance_scale: 1.0 }, balanced: { steps: 4, guidance_scale: 1.0 }, quality: { steps: 8, guidance_scale: 1.5 },
      } }] }),
    }));
    const bodies: Record<string, unknown>[] = [];
    await page.route('**/v1/images/generate', async (route) => {
      bodies.push(route.request().postDataJSON());
      await route.fulfill({ status: 500, contentType: 'application/json', body: '{"error":{"message":"mocked"}}' });
    });

    await page.goto('/image-generate');
    await page.locator('textarea').first().fill('a red bicycle');
    await page.locator('select').nth(1).selectOption('high');
    await page.getByRole('button', { name: 'Generate Image' }).click();
    await expect.poll(() => bodies.length).toBe(1);
    expect(bodies[0].quality).toBe('high');
    expect(bodies[0]).not.toHaveProperty('steps');
    expect(bodies[0]).not.toHaveProperty('guidance_scale');

    // Moving the steps slider overrides the preset; choosing a quality again goes back to it.
    await page.getByText('Show Advanced Settings').click();
    await page.locator('input[type="range"]').first().fill('3');
    await page.getByRole('button', { name: 'Generate Image' }).click();
    await expect.poll(() => bodies.length).toBe(2);
    expect(bodies[1].steps).toBe(3);
    expect(bodies[1]).not.toHaveProperty('guidance_scale');

    await page.locator('select').nth(1).selectOption('low');
    await expect(page.getByText('Steps (2)')).toBeVisible();
  });
});
