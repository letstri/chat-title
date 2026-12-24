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

test("keeps to a max and a min length", () => {
  for (const c of cases) {
    for (const { max_length: maxLength, min_length: minLength, title: want } of c.settings) {
      const got = title(c.text, c.images, { maxLength, minLength });
      assert.equal(got, want, `${c.text} in ${minLength}..${maxLength}`);
      assert.ok(Array.from(got).length <= (maxLength ?? Infinity));
    }
    for (const none of [undefined, null, {}, { maxLength: undefined }, { maxLength: null }, { maxLength: Infinity }, { maxLength: 1000 }, { minLength: null }, { minLength: 0 }]) {
      assert.equal(title(c.text, c.images, none), c.title);
    }
    if (!c.images.length) assert.equal(title(c.text, { maxLength: 12 }), title(c.text, [], { maxLength: 12 }));
  }
});

test("takes a lone image or none with settings", () => {
  const image = "Billing\nPayment failed\nYour card was declined.";
  assert.equal(title("[Image #1]", image, { maxLength: 12 }), title("[Image #1]", [image], { maxLength: 12 }));
  assert.equal(title("fix the build", null, { maxLength: 6 }), "Build");
  assert.equal(title("fix the build", undefined, { maxLength: 6.9 }), "Build");
});

test("a min length no title reaches gives the longest one", () => {
  assert.equal(title("fix the build", { minLength: 100 }), "Fix the build");
  assert.equal(title("fix the build", { minLength: Infinity }), "Fix the build");
  assert.equal(title("fix the build", { minLength: 100, maxLength: 9 }), "The build");
  assert.equal(title("  ...  ", { minLength: 5 }), "");
});

test("refuses a length that is not one", () => {
  assert.throws(() => title("fix the build", { minLength: -1 }), /minLength must be 0 or more/);
  assert.throws(() => title("fix the build", { minLength: "5" }), TypeError);
  for (const maxLength of [NaN, -1, -Infinity]) assert.throws(() => title("fix the build", [], { maxLength }), RangeError);
  for (const maxLength of ["24", true, [24], {}, 24n]) assert.throws(() => title("fix the build", [], { maxLength }), TypeError);
  assert.throws(() => title("fix the build", [], 24), TypeError);
  assert.throws(() => title("fix the build", [], new Map()), TypeError);
});

test("refuses settings it does not know or cannot place", () => {
  assert.throws(() => title("fix the build", { maxLenght: 3 }), /unknown setting "maxLenght"/);
  assert.throws(() => title("fix the build", [], { max_length: 3 }), TypeError);
  assert.throws(() => title("[Image #1]", { maxLength: 6 }, ["Payment failed"]), TypeError);
  assert.throws(() => title("fix the build", { maxLength: 3 }, { maxLength: 6 }), TypeError);
  assert.equal(title("fix the build", Object.assign(Object.create(null), { maxLength: 6 })), "Build");
  assert.throws(() => title("  ...  ", [], { maxLength: NaN }), RangeError);
});
