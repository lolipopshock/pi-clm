import assert from "node:assert/strict";
import { describe, test } from "node:test";

import {
	applyOverrides,
	CLM_SETTINGS,
	defaultClmSettings,
	sanitizeOverrides,
	settingDescriptor,
} from "../settings.ts";

describe("CLM settings", () => {
	test("every panel choice, once applied, shows as a listed choice (so cycling moves on)", () => {
		const base = defaultClmSettings({});
		for (const descriptor of CLM_SETTINGS) {
			for (const choice of descriptor.choices ?? []) {
				const applied = applyOverrides(base, descriptor.parse(choice, "/bundled/house-brief.md"));
				assert.ok(
					descriptor.choices!.includes(descriptor.format(applied, {})),
					`${descriptor.label}: "${choice}" shows as "${descriptor.format(applied, {})}"`,
				);
			}
		}
	});

	test("stored overrides keep well-formed values and drop the rest", () => {
		assert.deepEqual(
			sanitizeOverrides({
				budget: 200_000,
				reserve: 0,
				reminders: [0.5, 0.9],
				guard: "off",
				cap: null,
				steering: "brief.md",
				oneTool: true,
			}),
			// The retired overflow guard (#39) is dropped from sessions that saved it, without a warning.
			{ overrides: { budget: 200_000, reserve: 0, reminders: [0.5, 0.9], cap: null, steering: "brief.md", oneTool: true }, ignored: [] },
		);
		assert.deepEqual(
			sanitizeOverrides({ reminders: "50/75", budget: -1, cap: 50, compaction: "sometimes", trailer: "yes", compactTarget: 0.5, capHead: 1 }),
			{ overrides: { capHead: 1 }, ignored: ["reminders", "budget", "cap", "compaction", "trailer", "compactTarget"] },
		);
		assert.deepEqual(sanitizeOverrides(null), { overrides: {}, ignored: [] });
		assert.deepEqual(sanitizeOverrides(["budget"]), { overrides: {}, ignored: ["overrides"] });
		// A percentage budget is a well-formed stored override; nonsense values drop.
		assert.deepEqual(sanitizeOverrides({ budgetPercent: 80 }), { overrides: { budgetPercent: 80 }, ignored: [] });
		assert.deepEqual(sanitizeOverrides({ budgetPercent: 0 }), { overrides: {}, ignored: ["budgetPercent"] });
		assert.deepEqual(sanitizeOverrides({ budgetPercent: 100.5 }), { overrides: {}, ignored: ["budgetPercent"] });
	});

	test("reminders: an explicit % suffix is always a percentage, even 1%", () => {
		const descriptor = settingDescriptor("reminders")!;
		assert.deepEqual(descriptor.parse("1%", ""), { reminders: [0.01] });
		assert.deepEqual(descriptor.parse("0.5%", ""), { reminders: [0.005] });
		assert.deepEqual(descriptor.parse("50/75/90%", ""), { reminders: [0.5, 0.75, 0.9] });
		assert.deepEqual(descriptor.parse("50/75/90", ""), { reminders: [0.5, 0.75, 0.9] });
		assert.deepEqual(descriptor.parse("0.01", ""), { reminders: [0.01] });
		assert.deepEqual(descriptor.parse("off", ""), { reminders: [] });
		assert.throws(() => descriptor.parse("100%", ""), /between 0 and 100/);
		assert.throws(() => descriptor.parse("0%", ""), /between 0 and 100/);
	});

	test("budget parses tokens, percentages, and unsetting; one kind clears the other", () => {
		const descriptor = settingDescriptor("budget")!;
		const base = defaultClmSettings({});
		const tokens = applyOverrides(base, descriptor.parse("200k", ""));
		assert.equal(tokens.budget, 200_000);
		assert.equal(tokens.budgetPercent, undefined);
		assert.equal(descriptor.format(tokens, { modelWindow: 272_000 }), "200k");

		const percent = applyOverrides(base, descriptor.parse("80%", ""));
		assert.equal(percent.budget, undefined);
		assert.equal(percent.budgetPercent, 80);
		assert.equal(descriptor.format(percent, { modelWindow: 100_000 }), "80% of window (80k)");

		// A bare number stays tokens (backwards compatible); only a trailing % means percent.
		const bare = applyOverrides(base, descriptor.parse("80", ""));
		assert.equal(bare.budget, 80);
		assert.equal(bare.budgetPercent, undefined);

		// "window" unsets both, reverting to the model window.
		const window_ = applyOverrides(percent, descriptor.parse("window", ""));
		assert.equal(window_.budget, undefined);
		assert.equal(window_.budgetPercent, undefined);
		assert.equal(descriptor.format(window_, { modelWindow: 272_000 }), "model window (272k)");

		assert.throws(() => descriptor.parse("0%", ""), /\(0, 100\]/);
		assert.throws(() => descriptor.parse("150%", ""), /\(0, 100\]/);
	});

	test("env percentage becomes the default budget setting", () => {
		const settings = defaultClmSettings({ budget: { contextBudgetPercent: 80 } });
		assert.equal(settings.budgetPercent, 80);
		assert.equal(settings.budget, undefined);
	});
	test("a saved budget of one form wins over a default of the other, as in sessions saved before percentages", () => {
		const percentDefault = defaultClmSettings({ budget: { contextBudgetPercent: 80 } });
		const oldSaved = applyOverrides(percentDefault, sanitizeOverrides({ budget: 200_000 }).overrides);
		assert.equal(oldSaved.budget, 200_000);
		assert.equal(oldSaved.budgetPercent, undefined);
		const tokenDefault = defaultClmSettings({ budget: { contextBudget: 100_000 } });
		const percentSaved = applyOverrides(tokenDefault, sanitizeOverrides({ budgetPercent: 50 }).overrides);
		assert.equal(percentSaved.budget, undefined);
		assert.equal(percentSaved.budgetPercent, 50);
		// A key that is present but undefined does not keep the other form.
		const explicit = applyOverrides(percentDefault, { budget: 200_000, budgetPercent: undefined });
		assert.deepEqual([explicit.budget, explicit.budgetPercent], [200_000, undefined]);
	});
});
