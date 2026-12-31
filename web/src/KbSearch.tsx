// Settings, group "Projects and jobs": which search picks the knowledge base records a run gets (bridge kbsearch.py).
// One choice for every project, saved on the bridge (settings/projects.kbSearch). What a choice needs is downloaded the
// first time it is chosen and kept. settings/kbSearch, written by the bridge, says what is ready and what was used last.
import { useEffect, useState } from "react";
import { doc, onSnapshot } from "./fs";
import { db } from "./firebase";
import { useActive } from "./pageReads";
import type { Project } from "./data";

export type KbSearchState = {
  ollama?: "off" | "no model" | "downloading" | "ready"; percent?: number; error?: string;
  uibk?: { state: "not installed" | "installing" | "failed" | "reading" | "ready"; step?: string; percent?: number; error?: string };
  few?: number; records?: Record<string, number>;
  last?: { project: string; choice: string; how: string; at: string };
};
export const KB_SEARCHES = [
  { id: "nomic", name: "Original: nomic, fixed cut-off 0.73", what: "Finds records by meaning and gives those over one fixed line. Works with any number of records.", memory: "about 0.4 GB while in use" },
  { id: "nomic-bm25", name: "nomic + BM25, scored per question", what: "Also weighs the exact words, and gives the records that stand out for each question. Finds more of the right records for short questions, but few for long messages.", memory: "about 0.4 GB while in use" },
  { id: "uibk-bm25", name: "uibk + BM25, scored per question", what: "A larger model that compares word by word. Best in the test, for short questions. English only. Does not need Ollama.", memory: "about 1.3 GB while in use" },
] as const;

// a choice's state in words; ok: it can be used now
export function stateOf(id: string, s: KbSearchState | null | undefined): { ok: boolean; words: string } {
  if (id === "uibk-bm25") {
    const u = s?.uibk;
    if (!u?.state) return { ok: false, words: "not checked yet" };
    if (u.state === "not installed") return { ok: false, words: "not on this machine yet: choosing it installs it once, 2.1 GB of disk" };
    if (u.state === "installing") return { ok: false, words: `downloading ${u.step}${u.percent ? `, ${u.percent}%` : ""}: words only until it is ready` };
    if (u.state === "reading") return { ok: false, words: `reading ${u.step} for the first time, ${u.percent ?? 0}%: words only until it is ready` };
    if (u.state === "failed") return { ok: false, words: "did not start: words only" };
    return { ok: true, words: "ready" };
  }
  if (!s?.ollama) return { ok: false, words: "not checked yet" };
  if (s.ollama === "off") return { ok: false, words: "Ollama is off: words only" };
  if (s.ollama === "no model") return { ok: false, words: "model not downloaded: words only" };
  if (s.ollama === "downloading") return { ok: false, words: `downloading the model, ${s.percent ?? 0}%` };
  return { ok: true, words: "ready" };
}

// The search used last
export function lastLine(s: KbSearchState | null | undefined, projects: readonly Project[]): string {
  const l = s?.last;
  if (!l) return "";
  const at = projects.find((p) => p.id === l.project)?.name ?? l.project;
  const how = l.how.endsWith("+ BM25") ? l.how : l.how.startsWith("words only") ? `words only, ${l.how.includes("uibk") ? "uibk" : "Ollama"} did not answer` : "Original";
  return `Used last: ${how}, in project ${at}`;
}

export function useKbSearchState(): KbSearchState | null | undefined {
  const [got, setGot] = useState<KbSearchState | null | undefined>(undefined);
  const active = useActive();
  useEffect(() => {
    if (!active) return;
    return onSnapshot(doc(db, "settings", "kbSearch"), (s) => setGot((s.data() as KbSearchState) ?? null));
  }, [active]);
  return got;
}

export function KbSearchRow({ chosen, state, projects, onPick }: {
  chosen?: string; state?: KbSearchState | null; projects: readonly Project[]; onPick: (id: string, name: string) => void;
}) {
  const now = KB_SEARCHES.find((x) => x.id === chosen) ?? KB_SEARCHES[0];
  const line = state?.few ?? 100;
  const few = now.id === "nomic" ? [] : projects.filter((p) => !p.builtIn && !p.archivedAt && (state?.records?.[p.id] ?? 0) < line);
  const last = lastLine(state, projects);
  return (
    <div className="set-row kbs" data-set-kb={now.id}>
      <div className="set-what">
        <b>Knowledge base search</b>
        <span className="small muted guide">Picks the records each message gets, in every project. A change counts from the next message.</span>
      </div>
      <div className="set-ctl kbs-list" role="radiogroup" aria-label="Knowledge base search">
        {KB_SEARCHES.map((x) => {
          const st = stateOf(x.id, state);
          return (
            <label key={x.id} className="kbs-one" data-kb={x.id}>
              <input type="radio" name="kb-search" aria-label={x.name} checked={x.id === now.id} onChange={() => onPick(x.id, x.name)} />
              <span>
                <b>{x.name}</b>
                <span className="small muted">{x.what}</span>
                <span className="small">{x.memory} · <span className={st.ok ? "" : "wait-fg"}>{st.words}</span></span>
              </span>
            </label>
          );
        })}
        {now.id === "uibk-bm25" && state?.uibk?.state === "failed" && (
          <p className="small wait-fg" data-kb-uibk>uibk did not start: {state.uibk.error} <button className="chip primary" onClick={() => onPick(now.id, now.name)}>Try again</button></p>
        )}
        {now.id !== "uibk-bm25" && state?.ollama === "off" && (
          <p className="small wait-fg" data-kb-help>Ollama is not running. Start it with <code>ollama serve</code>, or install it once from <a href="https://ollama.com/download" target="_blank" rel="noreferrer">ollama.com/download</a>. Until then records are found by words only.</p>
        )}
        {now.id !== "uibk-bm25" && state?.ollama === "no model" && (
          <p className="small wait-fg" data-kb-help>The model is not on this machine yet. <button className="chip primary" onClick={() => onPick(now.id, now.name)}>Download it (274 MB, once)</button>{state.error ? ` ${state.error}` : ""}</p>
        )}
        {few.length > 0 && state?.records && (
          <p className="small wait-fg" data-kb-few>Few records: {few.map((p) => `${p.name} (${state.records?.[p.id] ?? 0})`).join(", ")}. This search finds little or nothing in a project with under about {line} records; Original finds more there. Your choice is still used.</p>
        )}
        {last && <p className="small muted" data-kb-last>{last}</p>}
      </div>
    </div>
  );
}
