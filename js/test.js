import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { title, scores } from "./index.js";

const cases = JSON.parse(readFileSync(new URL("../model/fixtures.json", import.meta.url)));

test("matches the int8 model in PyTorch", () => {
  for (const c of cases) {
    assert.equal(title(c.text), c.title, c.text);
    scores(c.text).forEach((s, i) => assert.ok(Math.abs(s - c.scores[i]) < 2e-3, `${c.text} word ${i}: ${s} vs ${c.scores[i]}`));
  }
});
