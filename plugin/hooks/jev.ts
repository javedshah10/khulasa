// Jev compaction hooks; optional features are gated by configured roots.
import type { Hook, On, PluginOptions, Register } from 'claude-code';
import { LEVELS } from './levels';

// Thin adapter: all compaction logic lives in the Python module `jev_compaction.hook`.
// Any problem at all means `next(e)`, the built-in summary. Compaction must never break a session.

function optionString(options: PluginOptions, key: string, fallback: string): string {
  const value = options[key];
  return typeof value === 'string' && value.length > 0 ? value : fallback;
}

function optionNumber(options: PluginOptions, key: string, fallback: number): number {
  const value = options[key];
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function optionBoolean(options: PluginOptions, key: string, fallback: boolean): boolean {
  const value = options[key];
  return typeof value === 'boolean' ? value : fallback;
}

function normalisePath(p: string): string {
  return p.trim().replace(/\\/g, '/').toLowerCase().replace(/\/+$/, '');
}

const DEFAULT_ONLY_UNDER = LEVELS.featuresUnder;
const DEFAULT_FEATURES_UNDER = LEVELS.featuresUnder;

// Roots separated by `;`. Empty configuration means the feature is off.
export function rootsFrom(options: PluginOptions, key: 'onlyUnder' | 'featuresUnder'): string[] {
  const raw = options[key];
  const fallback = key === 'onlyUnder' ? DEFAULT_ONLY_UNDER : DEFAULT_FEATURES_UNDER;
  const text = typeof raw === 'string' ? raw : fallback;
  return text.split(';').map(normalisePath).filter((r) => r.length > 0);
}

export function isUnder(cwd: string, roots: string[]): boolean {
  if (roots.length === 0) return false;
  const here = normalisePath(cwd);
  return roots.some((r) => here === r || here.startsWith(`${r}/`));
}

export function warningAction(
  warned: boolean,
  tokens: number,
  threshold: number,
  warnAtPercent: number,
): 'rearm' | 'wait' | 'warn' {
  const rearmAtPercent = Math.max(0, warnAtPercent - 10);
  if (tokens < (rearmAtPercent / 100) * threshold) return 'rearm';
  if (warned || tokens < (warnAtPercent / 100) * threshold) return 'wait';
  return 'warn';
}

export function autoCompactAction(
  tokens: number,
  threshold: number,
  atPercent: number,
  alreadyRan: boolean,
): 'off' | 'rearm' | 'wait' | 'compact' {
  if (atPercent <= 0) return 'off';
  if (tokens < (atPercent / 100) * threshold) return 'rearm';
  return alreadyRan ? 'wait' : 'compact';
}

// The host's `$` (engine calls), typed from a hook's first parameter.
type Dollar = Parameters<Hook<'session.compact'>>[0];

const STORY_MARKER = '<<STORY>>';
const STORY_HEADING = '## Story so far (Haiku, may be imprecise)';

function storyPrompt(messages: unknown): string {
  // Text AND tool-call descriptions: a session busy testing writes little text, so text alone made
  // the story describe an older task. Newest entries come last.
  const lines: string[] = [];
  for (const message of Array.isArray(messages) ? messages : []) {
    if (message === null || typeof message !== 'object') continue;
    const { role, text, toolUses } = message as { role?: unknown; text?: unknown; toolUses?: unknown };
    if ((role === 'user' || role === 'assistant') && typeof text === 'string' && text.trim()) {
      lines.push(`${role}: ${text}`);
    }
    for (const use of Array.isArray(toolUses) ? toolUses : []) {
      const input = (use as { input?: { description?: unknown } })?.input;
      if (typeof input?.description === 'string' && input.description.trim()) {
        lines.push(`action: ${input.description.trim()}`);
      }
    }
  }
  const recent = lines.slice(-60).join('\n\n');
  const prefix = '≤100 words: what was being worked on and why; NO numbers, ids, shas or counts; say nothing you are unsure of. Plain prose, no heading. Describe only what the conversation shows; do not guess what names refer to. The LAST entries show the current task: lead with it. Output only the story.\n\nRecent conversation (oldest first; "action:" lines are tool calls):\n';
  return `${prefix}${recent.slice(-Math.max(0, 30_000 - prefix.length))}`;
}

function boundedStory(text: string): string | undefined {
  if (/\p{N}/u.test(text)) return undefined;
  const lines = text.split(/\r?\n/);
  while (lines.length > 0 && (!lines[0].trim() || lines[0].trimStart().startsWith('#'))) lines.shift();
  const words = lines.join(' ').trim().split(/\s+/).filter(Boolean).slice(0, 100);
  if (words.length === 0) return undefined;
  const capped = words.join(' ');
  const lastSentenceEnd = Math.max(capped.lastIndexOf('.'), capped.lastIndexOf('!'), capped.lastIndexOf('?'));
  return lastSentenceEnd >= 0 ? capped.slice(0, lastSentenceEnd + 1) : `${capped}…`;
}

export async function replaceStoryMarker(
  $: Dollar,
  card: string,
  messages: unknown,
  enabled: boolean,
): Promise<string> {
  const lines = card.split(/\r?\n/);
  if (!lines.some((line) => line.includes(STORY_MARKER))) return card;

  let story: string | undefined;
  if (enabled) {
    try {
      const reply = await $.model.complete({
        model: 'haiku',
        prompt: storyPrompt(messages),
        maxTokens: 220,
        timeoutMs: 20_000,
      });
      if (reply.isAnswered) story = boundedStory(reply.text);
    } catch {
      // The card remains useful without the optional story.
    }
  }

  if (story === undefined) {
    return lines
      .filter(
        (line, index) =>
          !line.includes(STORY_MARKER) &&
          !(
            line.trim().length === 0 &&
            (lines[index - 1]?.includes(STORY_MARKER) || lines[index + 1]?.includes(STORY_MARKER))
          ),
      )
      .join('\n');
  }
  return lines.map((line) => (line.includes(STORY_MARKER) ? `${STORY_HEADING}\n${story}` : line)).join('\n');
}

// A session message we append after a compaction, in `$.session.messages()`'s shape.
type ReminderMessage = { role: 'user'; text: string; toolUses: never[] };

type MapRule = { under?: unknown; prefix?: unknown; file?: unknown };

// Reminder file for a session's cwd, from reminders/map.json. `under`: the root itself or below it
// (root + "/"); `prefix`: any path starting with it (sibling worktrees). First matching rule wins.
function pickReminderFile(map: unknown, cwd: string): string | undefined {
  if (map === null || typeof map !== 'object') return undefined;
  const here = normalisePath(cwd);
  const rules = (map as { rules?: unknown }).rules;
  if (Array.isArray(rules)) {
    for (const rule of rules as MapRule[]) {
      if (rule === null || typeof rule !== 'object' || typeof rule.file !== 'string') continue;
      if (typeof rule.under === 'string') {
        const root = normalisePath(rule.under);
        if (here === root || here.startsWith(`${root}/`)) return rule.file;
      }
      if (typeof rule.prefix === 'string' && here.startsWith(normalisePath(rule.prefix))) return rule.file;
    }
  }
  const fallback = (map as { default?: unknown }).default;
  return typeof fallback === 'string' ? fallback : undefined;
}

type HookOutput = {
  fallback?: unknown;
  messages?: unknown;
  stats?: { chars_before?: unknown; chars_after?: unknown };
};

// Session state the compaction handler shares with the warning hooks.
type Guard = { active: boolean; cwd: string };

// Settings, and per-module-load state (threshold, warned flag, reminder files).
// `$` is only ever passed to the top-level function declarations below (the host scan follows it).
type Cfg = {
  python: string;
  projectDir: string;
  roots: string[];
  featureRoots: string[];
  warnAtPercent: number;
  autoCompactAtPercent: number;
  autoResume: boolean;
  haikuStory: boolean;
};
type State = {
  thresholdLoaded: boolean;
  threshold: number | undefined;
  warned: boolean;
  autoCompactInFlight: boolean;
  autoCompactRan: boolean;
  autoCompactCount: number;
  files: Map<string, string>;
};

// Off switch and trial guard, shared by the compaction handler and the warning hooks.
// Returns the session cwd when the plugin may act, else undefined.
async function guard($: Dollar, cfg: Cfg): Promise<string | undefined> {
  // USERPROFILE on Windows, HOME on Linux and macOS.
  const home = (await $.env.get('USERPROFILE')) || (await $.env.get('HOME'));
  if (home && (await $.fs.exists(`${home}/.claude/jev-compaction.off`))) return undefined;
  const cwd = await $.session.cwd();
  if (!isUnder(cwd, cfg.roots)) return undefined;
  return cwd;
}

// A file under <projectDir>/reminders, read once and cached. Undefined when unreadable or empty.
async function readReminder($: Dollar, cfg: Cfg, st: State, name: string): Promise<string | undefined> {
  const path = `${cfg.projectDir}/reminders/${name}`;
  const hit = st.files.get(path);
  if (hit !== undefined) return hit;
  const text = await $.fs.read(path);
  if (typeof text !== 'string' || text.trim().length === 0) return undefined;
  st.files.set(path, text);
  return text;
}

// The text of the reminder for this cwd, per reminders/map.json.
async function reminderText($: Dollar, cfg: Cfg, st: State, cwd: string): Promise<string | undefined> {
  const rawMap = await readReminder($, cfg, st, 'map.json');
  if (rawMap === undefined) return undefined;
  const file = pickReminderFile(JSON.parse(rawMap), cwd);
  return file === undefined ? undefined : readReminder($, cfg, st, file);
}

// Prefer a compact, transcript-aware resume card. If generation fails, use the mapped file.
async function resumeCardOrReminder(
  $: Dollar,
  cfg: Cfg,
  st: State,
  cwd: string,
  messages: unknown,
): Promise<string | undefined> {
  let card: string | undefined;
  try {
    const python = cfg.python;
    let sid = '';
    try {
      sid = String(await $.session.id() ?? '');
    } catch {
      // Session id is optional; card generation must continue either way.
    }
    const argv = [python, '-m', 'jev_compaction.card', '--cwd', cwd];
    if (sid) argv.push('--session-id', sid);
    const run = await $.process.run(argv, {
      cwd: cfg.projectDir,
      stdin: JSON.stringify({ messages }),
      timeoutMs: 20_000,
    });
    if (run.exitCode === 0 && typeof run.stdout === 'string' && run.stdout.trim().length > 0) {
      card = run.stdout;
    }
  } catch {
    // The static reminder remains the recovery path for process errors and timeouts.
  }
  if (card !== undefined) return replaceStoryMarker($, card, messages, cfg.haikuStory);
  return reminderText($, cfg, st, cwd);
}

// The warning and automatic compaction use the same host-reported threshold, cached per module load.
async function autoCompactThreshold($: Dollar, st: State): Promise<number | undefined> {
  if (!st.thresholdLoaded) {
    const summary = await $.session.usage({ breakdown: 'summary' });
    const t = summary.context.breakdown?.autoCompactThreshold;
    st.threshold = typeof t === 'number' && Number.isFinite(t) && t > 0 ? t : undefined;
    st.thresholdLoaded = true;
  }
  return st.threshold;
}

// A. The checkpoint warning. Returns the text to attach, or undefined. Never throws.
async function warningText($: Dollar, cfg: Cfg, st: State): Promise<string | undefined> {
  try {
    // Cheapest check first: outside the feature folders, do no other work at all.
    const cwd = await guard($, cfg);
    if (cwd === undefined || !isUnder(cwd, cfg.featureRoots)) return undefined;
    const threshold = await autoCompactThreshold($, st);
    if (threshold === undefined) return undefined; // no threshold, no guess
    const tokens = (await $.session.usage()).context.tokens;
    if (typeof tokens !== 'number') return undefined; // right after a compaction
    const action = warningAction(st.warned, tokens, threshold, cfg.warnAtPercent);
    if (action === 'wait') return undefined;
    if (action === 'rearm') {
      st.warned = false;
      return undefined;
    }
    const template = await readReminder($, cfg, st, 'warning.md');
    if (template === undefined) return undefined;
    st.warned = true;
    const text = template.split('{percent}').join(String(Math.round((tokens / threshold) * 100)));
    // A second agent in an owned folder saves elsewhere; the card module knows where.
    let target = '';
    try {
      const sid = String((await $.session.id()) ?? '');
      if (sid) {
        const run = await $.process.run(
          [cfg.python, '-m', 'jev_compaction.card', '--cwd', cwd, '--session-id', sid, '--save-target'],
          { cwd: cfg.projectDir, timeoutMs: 5_000 },
        );
        if (run.exitCode === 0 && typeof run.stdout === 'string') target = run.stdout.trim();
      }
    } catch {
      // The plain warning still goes out.
    }
    return target ? `${text}\n${target}` : text;
  } catch {
    return undefined;
  }
}

const AUTO_RESUME_PROMPT = 'Compaction finished. Follow the re-orientation reminder above, then continue the task you were doing.';

// Compact once per threshold crossing. Set the guard before calling the host so a resume turn cannot loop.
// Plugin-triggered compactions allowed per module load (i.e. per session).
export const MAX_AUTO_COMPACTIONS = 2;

async function autoCompactAfterTurn(
  $: Dollar,
  cfg: Cfg,
  st: State,
  e: { agentId?: string; isAborted: boolean },
): Promise<void> {
  try {
    if (cfg.autoCompactAtPercent <= 0 || e.agentId || e.isAborted || st.autoCompactInFlight) return;
    if (st.autoCompactCount >= MAX_AUTO_COMPACTIONS) return; // hard cap: never a compaction loop
    const cwd = await guard($, cfg);
    if (cwd === undefined || !isUnder(cwd, cfg.featureRoots)) return;
    const threshold = await autoCompactThreshold($, st);
    if (threshold === undefined) return;
    const tokens = (await $.session.usage()).context.tokens;
    if (typeof tokens !== 'number') return;

    const action = autoCompactAction(tokens, threshold, cfg.autoCompactAtPercent, st.autoCompactRan);
    if (action === 'rearm') {
      st.autoCompactRan = false;
      return;
    }
    if (action !== 'compact') return;

    st.autoCompactRan = true;
    st.autoCompactCount += 1;
    st.autoCompactInFlight = true;
    let result;
    let compactFailed = false;
    try {
      result = await $.session.compact();
    } catch {
      compactFailed = true;
    } finally {
      st.autoCompactInFlight = false;
    }
    if (compactFailed) {
      $.command.run({ command: 'compact' }).catch(() => {});
      if (cfg.autoResume) $.prompt.submit({ text: AUTO_RESUME_PROMPT }).catch(() => {});
      return;
    }
    if (cfg.autoResume && result !== undefined && !('skip' in result && result.skip !== undefined)) {
      await $.prompt.submit({ text: AUTO_RESUME_PROMPT });
    }
  } catch {
    // Fail closed: usage, compaction, and resume failures never interrupt the turn.
  }
}

// B. After a compaction that stands, append one reminder message and re-arm the warning.
async function withReminder<R>(
  $: Dollar,
  cfg: Cfg,
  st: State,
  e: { trigger: string; agentId?: string; messages?: unknown },
  result: R,
  g: Guard,
): Promise<R> {
  try {
    if (!g.active || e.agentId || e.trigger === 'precompute') return result;
    const messages = (result as { messages?: unknown } | null)?.messages;
    if (!Array.isArray(messages)) return result;
    if (!isUnder(g.cwd, cfg.featureRoots)) return result;
    st.warned = false;
    const text = await resumeCardOrReminder($, cfg, st, g.cwd, e.messages);
    if (text === undefined) return result;
    const last = messages[messages.length - 1] as { text?: unknown } | undefined;
    if (last !== undefined && last.text === text) return result;
    const added: ReminderMessage = { role: 'user', text, toolUses: [] };
    return { ...(result as object), messages: [...messages, added] } as R;
  } catch {
    return result;
  }
}

export const register: Register = (on: On, options: PluginOptions) => {
  const python = optionString(options, 'python', 'python');
  const minReductionRatio = optionNumber(options, 'minReductionRatio', LEVELS.minReductionRatio);
  const timeoutMs = optionNumber(options, 'timeoutMs', 120000);
  const cfg: Cfg = {
    python,
    projectDir: optionString(options, 'projectDir', 'C:/projects/khulasa'),
    roots: rootsFrom(options, 'onlyUnder'),
    featureRoots: rootsFrom(options, 'featuresUnder'),
    warnAtPercent: optionNumber(options, 'warnAtPercent', LEVELS.warnAtPercent),
    autoCompactAtPercent: optionNumber(options, 'autoCompactAtPercent', LEVELS.autoCompactAtPercent),
    autoResume: optionBoolean(options, 'autoResume', true),
    haikuStory: optionBoolean(options, 'haikuStory', true),
  };
  const st: State = {
    thresholdLoaded: false,
    threshold: undefined,
    warned: false,
    autoCompactInFlight: false,
    autoCompactRan: false,
    autoCompactCount: 0,
    files: new Map(),
  };

  on('tool.call', async ($, e, next) => {
    const r = await next(e);
    try {
      if (e.agentId) return r;
      if ('deny' in r && typeof r.deny === 'string') return r;
      const text = await warningText($, cfg, st);
      if (text === undefined) return r;
      return { ...r, context: [...(r.context ?? []), text] } as typeof r;
    } catch {
      return r;
    }
  });

  // No tools in a turn: attach on the way down, since context put after next(e) is not attached.
  on('prompt.submit', async ($, e, next) => {
    let out = e;
    try {
      const text = await warningText($, cfg, st);
      if (text !== undefined) out = { ...e, context: [...(e.context ?? []), text] };
    } catch {
      out = e;
    }
    return next(out);
  });

  on('turn.complete', async ($, e, next) => {
    await autoCompactAfterTurn($, cfg, st, e);
    return next(e);
  });

  on('session.compact', async ($, e, next) => {
    const g: Guard = { active: false, cwd: '' };
    const attempt = async () => {
      try {
        // a. Off switch and a2. trial guard: act only on allowed sessions.
        const cwd = await guard($, cfg);
        if (cwd === undefined) return next(e);
        g.active = true;
        g.cwd = cwd;

        // b. A precompute only warms a result that is never installed; leave it to the engine.
        if (e.trigger === 'precompute') return next(e);

        // c. Run the Python module: event JSON in, result JSON out.
        const run = await $.process.run([cfg.python, '-m', 'jev_compaction.hook'], {
          cwd: cfg.projectDir,
          env: { PYTHONIOENCODING: 'utf-8', PYTHONUTF8: '1' },
          stdin: JSON.stringify({
            trigger: e.trigger,
            cwd,
            // Budget (clear-style) compaction runs only in the feature-test folders until promotion.
            mode: isUnder(cwd, cfg.featureRoots) ? 'budget' : 'classic',
            agentId: e.agentId,
            instructions: e.instructions,
            messages: e.messages,
          }),
          timeoutMs,
        });
        if (run.exitCode !== 0) return next(e);

        const out = JSON.parse(run.stdout) as HookOutput;
        if (out === null || typeof out !== 'object') return next(e);
        if (out.fallback !== undefined) return next(e);
        if (!Array.isArray(out.messages) || out.messages.length === 0) return next(e);

        const before = out.stats?.chars_before;
        const after = out.stats?.chars_after;
        if (typeof before !== 'number' || typeof after !== 'number' || before <= 0) return next(e);
        if ((before - after) / before < minReductionRatio) return next(e);

        // d. Replace the transcript. Unchanged messages kept their handles in the Python step.
        return { messages: out.messages };
      } catch {
        return next(e);
      }
    };
    const result = await attempt();
    return withReminder($, cfg, st, e, result, g);
  });
};
