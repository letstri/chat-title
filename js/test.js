import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { title, scores } from "./index.js";

const cases = JSON.parse(readFileSync(new URL("../model/fixtures.json", import.meta.url)));

test("matches the int8 model in PyTorch", () => {
  for (const c of cases) {
    assert.equal(title(c.text, c.images), c.title, c.text);
    const s = scores(c.text, c.images);
    assert.equal(s.length, c.scores.length, c.text);
    s.forEach((s, i) => assert.ok(Math.abs(s - c.scores[i]) < 2e-3, `${c.text} word ${i}: ${s} vs ${c.scores[i]}`));
  }
});
