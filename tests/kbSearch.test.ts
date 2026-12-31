import { describe, expect, it } from "vitest";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { KbSearchRow, lastLine, stateOf, type KbSearchState } from "../web/src/KbSearch";
import type { Project } from "../web/src/data";

const projects: Project[] = [{ id: "kai", name: "kai" }, { id: "big", name: "Big" }, { id: "ui-ux-hall", name: "UI/UX Hall", builtIn: true }];
const draw = (chosen: string | undefined, state: KbSearchState | null) =>
  renderToStaticMarkup(createElement(KbSearchRow, { chosen, state, projects, onPick: () => undefined }));
const ready: KbSearchState = { ollama: "ready", few: 100, records: { kai: 6, big: 240 } };

describe("Settings, Knowledge base search", () => {
  it("starts on the original and names every choice by how it works", () => {
    const html = draw(undefined, ready);
    expect(html).toContain('data-set-kb="nomic"');
    for (const w of ["Original: nomic, fixed cut-off 0.73", "nomic + BM25, scored per question", "uibk + BM25, scored per question"]) expect(html).toContain(w);
    expect(html).not.toContain("data-kb-few");
    expect(html).not.toContain("Today");
  });
  it("names the projects with too few records once a per question search is chosen", () => {
    const html = draw("nomic-bm25", ready);
    expect(html).toContain("kai (6)");
    expect(html).toContain("Your choice is still used.");
    expect(html).not.toContain("Big (240)");
    expect(html).not.toContain("UI/UX Hall");
  });
  it("says how to start: Ollama off, no model, downloading, failed", () => {
    expect(draw("nomic", { ollama: "off" })).toContain("ollama.com/download");
    expect(draw("nomic", { ollama: "no model" })).toContain("Download it (274 MB, once)");
    expect(draw("nomic", { ollama: "no model", error: "The download failed: no network" })).toContain("The download failed: no network");
    expect(stateOf("nomic-bm25", { ollama: "downloading", percent: 40 }).words).toBe("downloading the model, 40%");
    expect(stateOf("nomic", null).words).toBe("not checked yet");
    expect(stateOf("uibk-bm25", ready).ok).toBe(false);
  });
  it("says the search used last", () => {
    expect(lastLine({ last: { project: "kai", choice: "nomic-bm25", how: "meaning+words", at: "" } }, projects)).toBe("Used last: Original, in project kai");
    expect(lastLine({ last: { project: "big", choice: "nomic-bm25", how: "nomic + BM25", at: "" } }, projects)).toBe("Used last: nomic + BM25, in project Big");
    expect(lastLine(null, projects)).toBe("");
  });
});
