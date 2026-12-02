import { expect, mock, test } from 'claude-code/testing';
import { autoCompactAction, isUnder, replaceStoryMarker, rootsFrom, warningAction } from './jev';
import { LEVELS } from './levels';

// Runs the real hooks/jev.ts under `claude plugin test`. The engine is stood in for beneath the plugin:
// the bottom `session.compact` hook is "the built-in summary" and answers { skip: BUILT_IN }, so a
// result equal to it means the plugin called next(e). fs and process are answered by the test.

const BUILT_IN = 'built-in';
const INSIDE = 'C:/projects/your-project/sub';
const TEST_FOLDER = 'C:/projects/your-project/calibration/test';
const THRESHOLD = 1000;
// Whether the new features (warning, auto-compaction, resume card, budget mode) apply at `cwd`,
// computed from the same LEVELS.featuresUnder default the hook falls back to.
const featuresOn = (cwd: string) => isUnder(cwd, rootsFrom({ featuresUnder: LEVELS.featuresUnder }, 'featuresUnder'));
let WARN_AT = 0;
let WARN_BELOW = -1;
let AUTO_AT = 0;
let AUTO_BELOW = -1;
let WARN_REARM_BELOW = 0;
let WARN_REARMS = false;
let REDUCTION_BELOW = 0;
const warningText = (tokens: number) => 'WARN ' + Math.round((tokens / THRESHOLD) * 100) + '% now';
const MESSAGES = [
  { role: 'user' as const, text: 'hello', toolUses: [], handle: 'h1' },
  { role: 'assistant' as const, text: 'hi', toolUses: [], handle: 'h2' },
];
const compactInput = (trigger: 'manual' | 'auto' | 'precompute') => ({ trigger, messages: MESSAGES });
const good = (before: number, after: number) => ({
  exitCode: 0,
  stdout: JSON.stringify({
    messages: [{ role: 'user', text: 'kept', toolUses: [] }],
    stats: { chars_before: before, chars_after: after },
  }),
  stderr: '',
});

type Fake = {
  cwd?: string;
  exists?: boolean;
  env?: Record<string, string>;
  run?: () => { exitCode: number; stdout: string; stderr: string };
  cardRun?: (argv: readonly string[]) => { exitCode: number; stdout: string; stderr: string };
  modelResult?: unknown;
  // files under <projectDir>/reminders by name; a name not listed makes fs.read throw
  reads?: Record<string, string>;
  // what the engine's own session.usage answers: threshold from the breakdown, tokens from the plain call
  threshold?: number | undefined;
  tokens?: () => number | undefined;
  usageThrows?: boolean;
  compactThrows?: boolean;
  commandThrows?: boolean;
  sessionId?: string;
  sessionIdThrows?: boolean;
  // what the bottom session.compact answers instead of { skip }
  builtIn?: readonly { role: 'user' | 'assistant'; text: string; toolUses: never[] }[];
  // context the bottom tool.call / prompt.submit hooks already carry
  toolContext?: readonly string[];
};

function world($: unknown, on: Parameters<typeof mock.env>[0], fake: Fake) {
  const seen = {
    exists: [] as string[],
    runs: [] as { argv: readonly string[]; init?: any }[],
    cardRuns: [] as { argv: readonly string[]; init?: any }[],
    modelCalls: [] as any[],
    reads: [] as string[],
    usageCalls: [] as any[],
    promptContexts: [] as (readonly string[] | undefined)[],
    promptTexts: [] as string[],
    compactTriggers: [] as string[],
    commandCalls: [] as string[],
    events: [] as string[],
  };
  mock.env(on, fake.env ?? { USERPROFILE: 'C:/Users/test' });
  on('fs.exists', async (_$, e) => {
    seen.exists.push(e.path);
    return { value: fake.exists ?? false };
  });
  on('process.run', async (_$, e) => {
    if (e.argv[2] === 'jev_compaction.card') {
      seen.cardRuns.push({ argv: e.argv, init: e.init });
      seen.events.push('card:process');
      return { value: fake.cardRun?.(e.argv) ?? { exitCode: 1, stdout: '', stderr: 'card failed' } };
    }
    seen.runs.push({ argv: e.argv, init: e.init });
    seen.events.push('compact:process');
    if (!fake.run) throw new Error('process.run should not have been called');
    return { value: fake.run() };
  });
  on('model.complete', async (_$, e) => {
    seen.modelCalls.push(e);
    seen.events.push('model:complete');
    return {
      value: fake.modelResult ?? {
        isAnswered: true,
        text: 'The user was clarifying the design because they wanted a reliable next step.',
        usage: { input_tokens: 0, output_tokens: 0 },
      },
    } as any;
  });
  on('session.cwd', async () => ({ value: fake.cwd ?? INSIDE }));
  on('session.id', async () => {
    if (fake.sessionIdThrows) throw new Error('session id unavailable');
    return { value: fake.sessionId ?? '' };
  });
  on('session.compact', async (_$, e) => {
    seen.compactTriggers.push(e.trigger);
    if (fake.compactThrows) throw new Error('compact failed');
    return fake.builtIn ? { messages: fake.builtIn } : { skip: BUILT_IN };
  });
  on('command.run', async (_$, e) => {
    seen.commandCalls.push(e.command);
    seen.events.push(`command:${e.command}`);
    if (fake.commandThrows) throw new Error('command failed');
    return { value: undefined };
  });
  on('fs.read', async (_$, e) => {
    seen.reads.push(e.path);
    const name = e.path.replace(/\\/g, '/').split('/').pop() as string;
    seen.events.push(`read:${name}`);
    const body = fake.reads?.[name];
    if (body === undefined) throw new Error(`no such file ${name}`);
    return { value: body };
  });
  on('session.usage', async (_$, e) => {
    seen.usageCalls.push(e);
    if (fake.usageThrows) throw new Error('usage failed');
    const breakdown = (e as { breakdown?: unknown }).breakdown;
    const context: any = { window: 1_000_000 };
    if (breakdown) context.breakdown = { autoCompactThreshold: fake.threshold };
    else context.tokens = fake.tokens?.();
    return { value: { startedAt: 0, context, rateLimits: [] } };
  });
  on('tool.call', async () => ({ result: 'tool-out', text: 'tool-out', context: fake.toolContext }));
  on('prompt.submit', async (_$, e) => {
    seen.promptContexts.push(e.context);
    seen.promptTexts.push(e.text);
    seen.events.push(`prompt:${e.text}`);
    return { text: e.text, context: e.context };
  });
  on('turn.complete', async (_$, e) => ({ text: e.answer }));
  return seen;
}

const completedTurn = (extra: { agentId?: string; isAborted?: boolean } = {}) => ({
  answer: 'done',
  durationMs: 1,
  isAborted: extra.isAborted ?? false,
  turnId: 'turn-1',
  reason: extra.isAborted ? 'aborted' as const : 'answer' as const,
  ...(extra.agentId ? { agentId: extra.agentId } : {}),
});

test('off-switch on Linux: HOME is used when USERPROFILE is absent', async ($, on) => {
  const seen = world($, on, { exists: true, env: { HOME: '/home/test' } });
  const out = await $.session.compact(compactInput('manual'));
  expect(out).toEqual({ skip: BUILT_IN });
  // On a Windows test host the engine may prefix a drive letter: compare the tail.
  expect(seen.exists.map((p) => p.replace(/\\/g, '/').replace(/^[A-Za-z]:/, ''))).toEqual(['/home/test/.claude/jev-compaction.off']);
  expect(seen.runs.length).toBe(0);
});

test('off-switch file present -> next(e), Python never run', async ($, on) => {
  const seen = world($, on, { exists: true });
  const out = await $.session.compact(compactInput('manual'));
  expect(out).toEqual({ skip: BUILT_IN });
  // the engine may normalise separators, so compare with them unified
  expect(seen.exists.map((p) => p.replace(/\\/g, '/'))).toEqual([
    'C:/Users/test/.claude/jev-compaction.off',
  ]);
  expect(seen.runs.length).toBe(0);
});

test('precompute -> next(e), Python never run', async ($, on) => {
  const seen = world($, on, {});
  const out = await $.session.compact(compactInput('precompute'));
  expect(out).toEqual({ skip: BUILT_IN });
  expect(seen.runs.length).toBe(0);
});

test('process exit 1 -> next(e)', async ($, on) => {
  world($, on, { run: () => ({ exitCode: 1, stdout: '', stderr: 'boom' }) });
  expect(await $.session.compact(compactInput('manual'))).toEqual({ skip: BUILT_IN });
});

test('stdout not JSON -> next(e)', async ($, on) => {
  world($, on, { run: () => ({ exitCode: 0, stdout: 'not json', stderr: '' }) });
  expect(await $.session.compact(compactInput('auto'))).toEqual({ skip: BUILT_IN });
});

test('{fallback} -> next(e)', async ($, on) => {
  world($, on, {
    run: () => ({ exitCode: 0, stdout: JSON.stringify({ fallback: 'CompactionFailed: x' }), stderr: '' }),
  });
  expect(await $.session.compact(compactInput('manual'))).toEqual({ skip: BUILT_IN });
});

test('reduction below the ratio -> next(e)', async ($, on) => {
  world($, on, { run: () => good(1000, 1000 - REDUCTION_BELOW) });
  expect(await $.session.compact(compactInput('manual'))).toEqual({ skip: BUILT_IN });
});

test('good result -> returns { messages } unchanged', async ($, on) => {
  const seen = world($, on, { run: () => good(1000, 500) });
  const out = await $.session.compact(compactInput('manual'));
  expect(out).toEqual({ messages: [{ role: 'user', text: 'kept', toolUses: [] }] });
  expect(seen.runs.length).toBe(1);
  expect(seen.runs[0].argv).toEqual(['python', '-m', 'jev_compaction.hook']);
  expect(seen.runs[0].init.cwd).toBe('C:/projects/khulasa');
  const sent = JSON.parse(seen.runs[0].init.stdin);
  expect(sent.trigger).toBe('manual');
  expect(sent.cwd).toBe(INSIDE);
  expect(sent.mode).toBe(featuresOn(INSIDE) ? 'budget' : 'classic');
  expect(sent.messages).toEqual(MESSAGES);
});

test('inside the feature-test folder the compaction runs in budget mode', async ($, on) => {
  const seen = world($, on, { cwd: TEST_FOLDER, reads: READS, run: () => good(1000, 500) });
  await $.session.compact(compactInput('manual'));
  expect(JSON.parse(seen.runs[0].init.stdin).mode).toBe('budget');
});

test('process.run throws -> next(e)', async ($, on) => {
  world($, on, {
    run: () => {
      throw new Error('spawn failed');
    },
  });
  expect(await $.session.compact(compactInput('manual'))).toEqual({ skip: BUILT_IN });
});

test('cwd outside the allowed root -> next(e), Python never run', async ($, on) => {
  const seen = world($, on, { cwd: 'C:/projects/example-project-team', run: () => good(1000, 500) });
  expect(await $.session.compact(compactInput('manual'))).toEqual({ skip: BUILT_IN });
  expect(seen.runs.length).toBe(0);
});

test('cwd inside the root (other case, backslashes) -> runs', async ($, on) => {
  const seen = world($, on, { cwd: 'C:/projects/your-project\\Plugin\\', run: () => good(1000, 500) });
  const out = await $.session.compact(compactInput('manual'));
  expect(out).toEqual({ messages: [{ role: 'user', text: 'kept', toolUses: [] }] });
  expect(seen.runs.length).toBe(1);
});

test('sibling prefix of the root is NOT allowed -> next(e), Python never run', async ($, on) => {
  const seen = world($, on, { cwd: 'C:/projects/your-project-other', run: () => good(1000, 500) });
  expect(await $.session.compact(compactInput('manual'))).toEqual({ skip: BUILT_IN });
  expect(seen.runs.length).toBe(0);
});

// ---------- A. checkpoint warning and its configurable threshold ----------

const MAP = JSON.stringify({
  rules: [
    { under: 'C:/projects/owned-example', file: 'default.md' },
    { prefix: 'C:/projects/your-project/session-', file: 'prefix.md' },
  ],
  default: 'default.md',
});
const READS = {
  'map.json': MAP,
  'default.md': 'DEFAULT-REMINDER',
  'prefix.md': 'PREFIX-REMINDER',
  'warning.md': 'WARN {percent}% now',
};
const readTool = { tool: 'Read' as const, file_path: 'a.md' };

test('setup: discover loaded warn, re-arm, and reduction boundaries', async ($, on) => {
  let tokens = 0;
  let reduction = 500;
  world($, on, {
    cwd: TEST_FOLDER,
    reads: READS,
    threshold: THRESHOLD,
    tokens: () => tokens,
    run: () => good(1000, 1000 - reduction),
  });

  let low = 0;
  let high = THRESHOLD + 1;
  while (low < high) {
    const candidate = Math.floor((low + high) / 2);
    tokens = candidate;
    const result: any = await $.tool.call(readTool);
    if ((result.context ?? []).includes(warningText(candidate))) high = candidate;
    else low = candidate + 1;
    await $.session.compact(compactInput('manual'));
  }
  WARN_AT = low;
  WARN_BELOW = WARN_AT - 1;

  if (WARN_AT === 0) {
    WARN_REARM_BELOW = 0;
    WARN_REARMS = false;
    return;
  }
  tokens = WARN_AT;
  await $.tool.call(readTool);
  low = 0;
  high = WARN_AT;
  while (low < high) {
    const candidate = Math.floor((low + high) / 2);
    tokens = candidate;
    await $.tool.call(readTool);
    tokens = WARN_AT;
    const result: any = await $.tool.call(readTool);
    if ((result.context ?? []).includes(warningText(WARN_AT))) low = candidate + 1;
    else high = candidate;
  }
  WARN_REARM_BELOW = Math.max(0, high - 1);
  WARN_REARMS = high > 0;

  low = 0;
  high = 1001;
  while (low < high) {
    const candidate = Math.floor((low + high) / 2);
    reduction = candidate;
    const result: any = await $.session.compact(compactInput('manual'));
    if (Array.isArray(result?.messages)) high = candidate;
    else low = candidate + 1;
  }
  REDUCTION_BELOW = low > 0 ? low - 1 : -1;
});

let autoSearchLow = 0;
let autoSearchHigh = THRESHOLD + 1;
for (let step = 0; step < 10; step++) {
  const currentStep = step;
  test('setup: discover auto level boundary ' + (currentStep + 1), async ($, on) => {
    const candidate = Math.floor((autoSearchLow + autoSearchHigh) / 2);
    const seen = world($, on, {
      cwd: TEST_FOLDER,
      threshold: THRESHOLD,
      tokens: () => candidate,
      run: () => good(1000, 500),
    });
    await $.turn.complete(completedTurn());
    if (seen.runs.length > 0) autoSearchHigh = candidate;
    else autoSearchLow = candidate + 1;
    if (currentStep === 9) {
      AUTO_AT = autoSearchLow;
      AUTO_BELOW = AUTO_AT - 1;
    }
  });
}

test('loaded warn level is below auto level', () => {
  expect(WARN_AT).toBeLessThan(AUTO_AT);
});

// The discovered boundaries must be the documented levels: a wrongly wired option fails here.
test('loaded levels equal LEVELS (levels.ts, which must equal plugin.json)', () => {
  expect(WARN_AT).toBe(Math.ceil((LEVELS.warnAtPercent / 100) * THRESHOLD));
  expect(AUTO_AT).toBe(Math.ceil((LEVELS.autoCompactAtPercent / 100) * THRESHOLD));
});

test('warning: fires at the warn level inside the desktop test folder', async ($, on) => {
  world($, on, { cwd: TEST_FOLDER, reads: READS, threshold: THRESHOLD, tokens: () => WARN_AT });
  const first: any = await $.tool.call(readTool);
  expect(first.result).toBe('tool-out');
  expect(first.context).toEqual([warningText(WARN_AT)]);
  const second: any = await $.tool.call(readTool);
  expect(second.context ?? []).toEqual([]);
});

test('warning: not below the warn level', async ($, on) => {
  world($, on, { cwd: TEST_FOLDER, reads: READS, threshold: THRESHOLD, tokens: () => WARN_BELOW });
  const r: any = await $.tool.call(readTool);
  expect(r.result).toBe('tool-out');
  expect(r.context ?? []).toEqual([]);
});

for (const [label, cwd] of [
  ['JEV root', INSIDE],
  ['example project folder', 'C:/projects/owned-example'],
] as const) {
  test(`warning: follows featuresUnder, ${label}`, async ($, on) => {
    world($, on, { cwd, reads: READS, threshold: THRESHOLD, tokens: () => WARN_AT });
    const r: any = await $.tool.call(readTool);
    expect(r.context ?? []).toEqual(featuresOn(cwd) ? [warningText(WARN_AT)] : []);
  });
}

test('warning: configured 90% threshold keeps the old fire and re-arm rules', async ($, on) => {
  const customWarn = 90;
  const customWarnAt = Math.ceil((customWarn / 100) * THRESHOLD);
  const customWarnBelow = customWarnAt - 1;
  const customRearmPercent = Math.max(0, customWarn - 10);
  const customRearmAt = Math.ceil((customRearmPercent / 100) * THRESHOLD);
  const customRearmBelow = Math.max(0, customRearmAt - 1);
  let warned = false;
  expect(warningAction(warned, customWarnBelow, THRESHOLD, customWarn)).toBe('wait');
  expect(warningAction(warned, customWarnAt, THRESHOLD, customWarn)).toBe('warn');
  warned = true;
  expect(warningAction(warned, customRearmAt + Math.ceil((5 / 100) * THRESHOLD), THRESHOLD, customWarn)).toBe('wait');
  expect(warningAction(warned, customRearmAt, THRESHOLD, customWarn)).toBe('wait');
  expect(warningAction(warned, customRearmBelow, THRESHOLD, customWarn)).toBe('rearm');
  warned = false;
  expect(warningAction(warned, customRearmBelow, THRESHOLD, customWarn)).toBe('rearm');
  expect(warningAction(warned, customWarnAt + Math.ceil((3 / 100) * THRESHOLD), THRESHOLD, customWarn)).toBe('warn');
});

test('warning: re-arms below max(0, warn level - 10)', async ($, on) => {
  let tokens = WARN_AT;
  world($, on, { cwd: TEST_FOLDER, reads: READS, threshold: THRESHOLD, tokens: () => tokens });
  expect(((await $.tool.call(readTool)) as any).context).toEqual([warningText(WARN_AT)]);
  tokens = WARN_REARM_BELOW;
  expect(((await $.tool.call(readTool)) as any).context ?? []).toEqual([]);
  tokens = WARN_AT;
  if (WARN_REARMS) {
    expect(((await $.tool.call(readTool)) as any).context).toEqual([warningText(WARN_AT)]);
  } else {
    expect(((await $.tool.call(readTool)) as any).context ?? []).toEqual([]);
  }
});

test('warning: not for a subagent', async ($, on) => {
  world($, on, { cwd: TEST_FOLDER, reads: READS, threshold: THRESHOLD, tokens: () => WARN_AT });
  const r: any = await $.tool.call({ ...readTool, agentId: 'sub-1' } as any);
  expect(r.context ?? []).toEqual([]);
});

test('warning: not outside onlyUnder', async ($, on) => {
  world($, on, { cwd: 'C:/projects/Elsewhere/proj', reads: READS, threshold: THRESHOLD, tokens: () => WARN_AT });
  const r: any = await $.tool.call(readTool);
  expect(r.context ?? []).toEqual([]);
});

test('warning: not with the off switch', async ($, on) => {
  world($, on, { cwd: TEST_FOLDER, exists: true, reads: READS, threshold: THRESHOLD, tokens: () => WARN_AT });
  const r: any = await $.tool.call(readTool);
  expect(r.result).toBe('tool-out');
  expect(r.context ?? []).toEqual([]);
});

test('warning: a usage() throw leaves the tool result unchanged', async ($, on) => {
  world($, on, { cwd: TEST_FOLDER, reads: READS, threshold: THRESHOLD, tokens: () => WARN_AT, usageThrows: true });
  const r: any = await $.tool.call(readTool);
  expect(r.result).toBe('tool-out');
  expect(r.text).toBe('tool-out');
  expect(r.context ?? []).toEqual([]);
});

test('warning: missing threshold -> no warning (no guess)', async ($, on) => {
  world($, on, { cwd: TEST_FOLDER, reads: READS, threshold: undefined, tokens: () => WARN_AT });
  const r: any = await $.tool.call(readTool);
  expect(r.context ?? []).toEqual([]);
});

test('warning: tokens absent (just compacted) -> no action', async ($, on) => {
  world($, on, { cwd: TEST_FOLDER, reads: READS, threshold: THRESHOLD, tokens: () => undefined });
  const r: any = await $.tool.call(readTool);
  expect(r.context ?? []).toEqual([]);
});

test('warning: existing r.context is preserved', async ($, on) => {
  world($, on, { cwd: TEST_FOLDER, reads: READS, threshold: THRESHOLD, tokens: () => WARN_AT, toolContext: ['already here'] });
  const r: any = await $.tool.call(readTool);
  expect(r.context).toEqual(['already here', warningText(WARN_AT)]);
});

test('warning: threshold is read once per module load', async ($, on) => {
  const seen = world($, on, { cwd: TEST_FOLDER, reads: READS, threshold: THRESHOLD, tokens: () => 100 });
  await $.tool.call(readTool);
  await $.tool.call(readTool);
  await $.tool.call(readTool);
  expect(seen.usageCalls.filter((c) => c?.breakdown).length).toBe(1);
});

test('warning: warning.md unreadable -> result unchanged', async ($, on) => {
  const { 'warning.md': _drop, ...rest } = READS;
  world($, on, { cwd: TEST_FOLDER, reads: rest, threshold: THRESHOLD, tokens: () => WARN_AT });
  const r: any = await $.tool.call(readTool);
  expect(r.result).toBe('tool-out');
  expect(r.context ?? []).toEqual([]);
});

test('warning: prompt.submit path attaches the warning once, keeping existing context', async ($, on) => {
  const seen = world($, on, { cwd: TEST_FOLDER, reads: READS, threshold: THRESHOLD, tokens: () => WARN_AT });
  const a: any = await $.prompt.submit({ text: 'hi', wait: false, origin: 'user' } as any);
  expect(a.text).toBe('hi');
  expect(seen.promptContexts[0]).toEqual([warningText(WARN_AT)]);
  await $.prompt.submit({ text: 'again', wait: false, origin: 'user' } as any);
  expect(seen.promptContexts[1] ?? []).toEqual([]);
});

test('warning: a prompt.submit usage() throw still lets the prompt through', async ($, on) => {
  const seen = world($, on, { cwd: TEST_FOLDER, reads: READS, threshold: THRESHOLD, tokens: () => WARN_AT, usageThrows: true });
  const a: any = await $.prompt.submit({ text: 'hi', wait: false, origin: 'user' } as any);
  expect(a.text).toBe('hi');
  expect(seen.promptContexts[0] ?? []).toEqual([]);
});

test('warning: re-armed by a compaction', async ($, on) => {
  world($, on, { cwd: TEST_FOLDER, reads: READS, threshold: THRESHOLD, tokens: () => WARN_AT, run: () => good(1000, 500) });
  expect(((await $.tool.call(readTool)) as any).context).toEqual([warningText(WARN_AT)]);
  expect(((await $.tool.call(readTool)) as any).context ?? []).toEqual([]);
  await $.session.compact(compactInput('manual'));
  expect(((await $.tool.call(readTool)) as any).context).toEqual([warningText(WARN_AT)]);
});

// ---------- B. reminder after every compaction ----------

const KEPT = { role: 'user' as const, text: 'kept', toolUses: [] };
const reminderMsg = (text: string) => ({ role: 'user', text, toolUses: [] });
const NO_JEV = () => ({ exitCode: 1, stdout: '', stderr: 'x' });

test('reminder: appended on the hook path ({messages})', async ($, on) => {
  world($, on, { cwd: TEST_FOLDER, reads: READS, run: () => good(1000, 500) });
  const out = await $.session.compact(compactInput('manual'));
  expect(out).toEqual({ messages: [KEPT, reminderMsg('DEFAULT-REMINDER')] });
});

test('reminder: passes session id to the resume card when available', async ($, on) => {
  const seen = world($, on, {
    cwd: TEST_FOLDER,
    sessionId: 'abc-123',
    run: () => good(1000, 500),
    cardRun: () => ({ exitCode: 0, stdout: '## Resume\nok', stderr: '' }),
  });
  await $.session.compact(compactInput('manual'));
  expect(seen.cardRuns[0].argv).toEqual([
    'python',
    '-m',
    'jev_compaction.card',
    '--cwd',
    TEST_FOLDER,
    '--session-id',
    'abc-123',
  ]);
});

test('reminder: resume card still runs when session id is unavailable', async ($, on) => {
  const seen = world($, on, {
    cwd: TEST_FOLDER,
    sessionIdThrows: true,
    run: () => good(1000, 500),
    cardRun: () => ({ exitCode: 0, stdout: '## Resume\nok', stderr: '' }),
  });
  await $.session.compact(compactInput('manual'));
  expect(seen.cardRuns[0].argv).toEqual(['python', '-m', 'jev_compaction.card', '--cwd', TEST_FOLDER]);
});

test('reminder: appends the generated resume card', async ($, on) => {
  const card = '## Resume\nContinue the parser work.';
  const seen = world($, on, {
    cwd: TEST_FOLDER,
    run: () => good(1000, 500),
    cardRun: () => ({ exitCode: 0, stdout: card, stderr: '' }),
  });
  const out: any = await $.session.compact(compactInput('manual'));
  expect(out.messages).toEqual([KEPT, reminderMsg(card)]);
  expect(seen.cardRuns).toHaveLength(1);
  expect(seen.cardRuns[0].argv).toEqual(['python', '-m', 'jev_compaction.card', '--cwd', TEST_FOLDER]);
  expect(seen.cardRuns[0].init).toEqual({
    cwd: 'C:/projects/khulasa',
    stdin: JSON.stringify({ messages: MESSAGES }),
    timeoutMs: 20_000,
  });
  expect(seen.modelCalls).toHaveLength(0);
});

test('reminder: replaces the story placeholder with Haiku text', async ($, on) => {
  const card = '## Resume\n\n<<STORY>>\n\nContinue the parser work.';
  const story = 'We were refining the parser because the next session needed a clear handoff.';
  const seen = world($, on, {
    cwd: TEST_FOLDER,
    run: () => good(1000, 500),
    cardRun: () => ({ exitCode: 0, stdout: card, stderr: '' }),
    modelResult: { isAnswered: true, text: story, usage: { input_tokens: 0, output_tokens: 0 } },
  });
  const out: any = await $.session.compact(compactInput('manual'));
  expect(out.messages.at(-1).text).toBe(
    `## Resume\n\n## Story so far (Haiku, may be imprecise)\n${story}\n\nContinue the parser work.`,
  );
  expect(seen.modelCalls).toHaveLength(1);
  expect(seen.modelCalls[0]).toMatchObject({ model: 'haiku', maxTokens: 220, timeoutMs: 20_000 });
  expect(seen.modelCalls[0].prompt).toContain('user: hello');
  expect(seen.modelCalls[0].prompt).toContain('assistant: hi');
  expect(seen.modelCalls[0].prompt).toContain(
    'Plain prose, no heading. Describe only what the conversation shows; do not guess what names refer to.',
  );
});

test('reminder: strips a leading markdown heading from the story', async ($, on) => {
  world($, on, {
    cwd: TEST_FOLDER,
    run: () => good(1000, 500),
    cardRun: () => ({ exitCode: 0, stdout: '<<STORY>>', stderr: '' }),
    modelResult: {
      isAnswered: true,
      text: '# The Story\n\nWe were refining the parser for the next session.',
      usage: { input_tokens: 0, output_tokens: 0 },
    },
  });
  const out: any = await $.session.compact(compactInput('manual'));
  expect(out.messages.at(-1).text).toBe(
    '## Story so far (Haiku, may be imprecise)\nWe were refining the parser for the next session.',
  );
});

test('reminder: cuts an incomplete tail back to the last full sentence', async ($, on) => {
  world($, on, {
    cwd: TEST_FOLDER,
    run: () => good(1000, 500),
    cardRun: () => ({ exitCode: 0, stdout: '<<STORY>>', stderr: '' }),
    modelResult: {
      isAnswered: true,
      text: 'We fixed the parser. The next session will continue the unfinished',
      usage: { input_tokens: 0, output_tokens: 0 },
    },
  });
  const out: any = await $.session.compact(compactInput('manual'));
  expect(out.messages.at(-1).text).toBe('## Story so far (Haiku, may be imprecise)\nWe fixed the parser.');
});

test('reminder: adds an ellipsis when the bounded story has no sentence end', async ($, on) => {
  const story = Array.from({ length: 101 }, () => 'word').join(' ');
  world($, on, {
    cwd: TEST_FOLDER,
    run: () => good(1000, 500),
    cardRun: () => ({ exitCode: 0, stdout: '<<STORY>>', stderr: '' }),
    modelResult: { isAnswered: true, text: story, usage: { input_tokens: 0, output_tokens: 0 } },
  });
  const out: any = await $.session.compact(compactInput('manual'));
  const result = out.messages.at(-1).text.split('\n').at(-1) as string;
  expect(result.split(/\s+/)).toHaveLength(100);
  expect(result.endsWith('word…')).toBe(true);
});

test('reminder: bounds the story prompt and Haiku reply', async ($, on) => {
  const messages = Array.from({ length: 50 }, (_, index) => ({
    role: index % 2 === 0 ? 'user' : 'assistant',
    text: `${index} ${'x'.repeat(800)}`,
    toolUses: ['tool output must stay out'],
  }));
  const story = Array.from({ length: 101 }, () => 'word').join(' ');
  const seen = world($, on, {
    cwd: TEST_FOLDER,
    run: () => good(1000, 500),
    cardRun: () => ({ exitCode: 0, stdout: '<<STORY>>', stderr: '' }),
    modelResult: { isAnswered: true, text: story, usage: { input_tokens: 0, output_tokens: 0 } },
  });
  const out: any = await $.session.compact({ trigger: 'manual', messages } as any);
  expect(seen.modelCalls[0].prompt.length).toBeLessThanOrEqual(30_000);
  expect(seen.modelCalls[0].prompt).toContain('49 ');
  expect(seen.modelCalls[0].prompt).not.toContain('tool output must stay out');
  expect(out.messages.at(-1).text.split('\n').at(-1)?.split(/\s+/)).toHaveLength(100);
});

test('reminder: drops a Haiku story containing a digit', async ($, on) => {
  const seen = world($, on, {
    cwd: TEST_FOLDER,
    run: () => good(1000, 500),
    cardRun: () => ({ exitCode: 0, stdout: 'Resume\n<<STORY>>\nContinue.', stderr: '' }),
    modelResult: { isAnswered: true, text: 'The work was fixing issue 2.', usage: { input_tokens: 0, output_tokens: 0 } },
  });
  const out: any = await $.session.compact(compactInput('manual'));
  expect(out.messages.at(-1).text).toBe('Resume\nContinue.');
  expect(out.messages.at(-1).text).not.toContain('<<STORY>>');
});

test('reminder: removes the story placeholder when Haiku fails', async ($, on) => {
  world($, on, {
    cwd: TEST_FOLDER,
    run: () => good(1000, 500),
    cardRun: () => ({ exitCode: 0, stdout: 'Resume\n<<STORY>>\nContinue.', stderr: '' }),
    modelResult: { isAnswered: false, reason: 'empty-reply', usage: { input_tokens: 0, output_tokens: 0 } },
  });
  const out: any = await $.session.compact(compactInput('manual'));
  expect(out.messages.at(-1).text).toBe('Resume\nContinue.');
});

test('reminder: haikuStory false removes the placeholder without a model call', async ($, on) => {
  const seen = world($, on, {});
  const card = await replaceStoryMarker($, 'Resume\n<<STORY>>\nContinue.', MESSAGES, false);
  expect(card).toBe('Resume\nContinue.');
  expect(seen.modelCalls).toHaveLength(0);
});

test('reminder: card process failure falls back to the static reminder file', async ($, on) => {
  const seen = world($, on, {
    cwd: TEST_FOLDER,
    reads: READS,
    run: () => good(1000, 500),
    cardRun: () => ({ exitCode: 1, stdout: 'partial', stderr: 'failed' }),
  });
  const out: any = await $.session.compact(compactInput('manual'));
  expect(out.messages).toEqual([KEPT, reminderMsg('DEFAULT-REMINDER')]);
  expect(seen.cardRuns).toHaveLength(1);
  expect(seen.reads.map((path) => path.replace(/\\/g, '/'))).toContain(
    'C:/projects/khulasa/reminders/map.json',
  );
});

test('reminder: appended on the built-in next(e) path', async ($, on) => {
  const summary = { role: 'user' as const, text: 'the summary', toolUses: [] as never[] };
  world($, on, { cwd: TEST_FOLDER, reads: READS, builtIn: [summary], run: NO_JEV });
  const out: any = await $.session.compact(compactInput('auto'));
  expect(out.messages).toEqual([summary, reminderMsg('DEFAULT-REMINDER')]);
});

test('reminder: appended where featuresUnder applies, omitted elsewhere', async ($, on) => {
  const seen = world($, on, { cwd: INSIDE, reads: READS, run: () => good(1000, 500) });
  const out: any = await $.session.compact(compactInput('manual'));
  if (featuresOn(INSIDE)) {
    expect(out.messages).toEqual([KEPT, reminderMsg('DEFAULT-REMINDER')]);
    expect(seen.cardRuns).toHaveLength(1);
  } else {
    expect(out.messages).toEqual([KEPT]);
    expect(seen.cardRuns).toHaveLength(0);
  }
});

const REMINDER_CASES: [string, string, string | undefined][] = [
  ['desktop test folder', TEST_FOLDER, 'DEFAULT-REMINDER'],
  ['folder under test root (case, backslashes)', 'C:/projects/your-project\\calibration\\test\\docs', 'DEFAULT-REMINDER'],
  ['example project root', 'C:/projects/owned-example', 'DEFAULT-REMINDER'],
  ['prefix rule', 'C:/projects/your-project/session-example', 'PREFIX-REMINDER'],
  ['configured root', INSIDE, 'DEFAULT-REMINDER'],
];
for (const [label, cwd, expected] of REMINDER_CASES) {
  test(`reminder: right file per cwd, ${label}`, async ($, on) => {
    world($, on, { cwd, reads: READS, run: () => good(1000, 500) });
    const out: any = await $.session.compact(compactInput('manual'));
    if (!featuresOn(cwd)) expect(out.messages).toEqual([KEPT]);
    else expect(out.messages.at(-1).text).toBe(expected);
  });
}

test('featuresUnder: empty means no feature folders', () => {
  const featureRoots = rootsFrom({ featuresUnder: '' }, 'featuresUnder');
  const onlyRoots = rootsFrom({ onlyUnder: 'C:/projects/your-project;C:/projects/owned-example' }, 'onlyUnder');
  const allowedOnly = 'C:/projects/owned-example';
  const elsewhere = 'C:/projects/elsewhere';
  expect({
    featureRoots,
    allowedWithFeatureRoots: isUnder(allowedOnly, featureRoots),
    allowedWithOnlyRoots: isUnder(allowedOnly, onlyRoots),
    elsewhereWithFeatureRoots: isUnder(elsewhere, featureRoots),
    elsewhereWithOnlyRoots: isUnder(elsewhere, onlyRoots),
  }).toEqual({
    featureRoots: [],
    allowedWithFeatureRoots: false,
    allowedWithOnlyRoots: true,
    elsewhereWithFeatureRoots: false,
    elsewhereWithOnlyRoots: false,
  });
});

test('onlyUnder: empty means no allowed folders', () => {
  const roots = rootsFrom({ onlyUnder: '' }, 'onlyUnder');
  expect(roots).toEqual([]);
  expect(isUnder(INSIDE, roots)).toBe(false);
});

test('reminder: no duplicate when the last message already has that text', async ($, on) => {
  const dup = { role: 'user' as const, text: 'DEFAULT-REMINDER', toolUses: [] as never[] };
  world($, on, { cwd: TEST_FOLDER, reads: READS, builtIn: [dup], run: NO_JEV });
  const out: any = await $.session.compact(compactInput('manual'));
  expect(out.messages).toEqual([dup]);
});

test('reminder: not on precompute', async ($, on) => {
  const summary = { role: 'user' as const, text: 'the summary', toolUses: [] as never[] };
  world($, on, { cwd: TEST_FOLDER, reads: READS, builtIn: [summary] });
  const out: any = await $.session.compact(compactInput('precompute'));
  expect(out.messages).toEqual([summary]);
});

test('reminder: not on skip', async ($, on) => {
  world($, on, { reads: READS, run: () => good(1000, 950) });
  expect(await $.session.compact(compactInput('manual'))).toEqual({ skip: BUILT_IN });
});

test('reminder: an fs.read failure leaves the result unchanged', async ($, on) => {
  world($, on, { cwd: TEST_FOLDER, reads: {}, run: () => good(1000, 500) });
  expect(await $.session.compact(compactInput('manual'))).toEqual({ messages: [KEPT] });
});

test('reminder: a bad map.json leaves the result unchanged', async ($, on) => {
  world($, on, { cwd: TEST_FOLDER, reads: { ...READS, 'map.json': '{not json' }, run: () => good(1000, 500) });
  expect(await $.session.compact(compactInput('manual'))).toEqual({ messages: [KEPT] });
});

test('reminder: not outside onlyUnder', async ($, on) => {
  const summary = { role: 'user' as const, text: 'the summary', toolUses: [] as never[] };
  world($, on, { cwd: 'C:/projects/Elsewhere', reads: READS, builtIn: [summary] });
  expect(((await $.session.compact(compactInput('manual'))) as any).messages).toEqual([summary]);
});

test('reminder: not with the off switch', async ($, on) => {
  const summary = { role: 'user' as const, text: 'the summary', toolUses: [] as never[] };
  world($, on, { exists: true, reads: READS, builtIn: [summary] });
  expect(((await $.session.compact(compactInput('manual'))) as any).messages).toEqual([summary]);
});

test('reminder: not for a subagent compaction', async ($, on) => {
  world($, on, { cwd: TEST_FOLDER, reads: READS, run: () => good(1000, 500) });
  const out: any = await $.session.compact({ ...compactInput('manual'), agentId: 'sub-1' });
  expect(out.messages).toEqual([KEPT]);
});

// ---------- C. automatic compaction and resume ----------

const AUTO_RESUME_PROMPT = 'Compaction finished. Follow the re-orientation reminder above, then continue the task you were doing.';

test('auto-compact: fires at the auto level inside featuresUnder, then resumes once after the reminder', async ($, on) => {
  let tokens = WARN_AT;
  const seen = world($, on, {
    cwd: TEST_FOLDER,
    reads: READS,
    threshold: THRESHOLD,
    tokens: () => tokens,
    run: () => good(1000, 500),
  });
  await $.prompt.submit({ text: 'keep working' });
  expect(seen.promptContexts[0]).toEqual([warningText(WARN_AT)]);

  tokens = AUTO_AT;
  await $.turn.complete(completedTurn());
  await $.turn.complete(completedTurn());
  expect(seen.runs.length).toBe(1);
  expect(seen.commandCalls).toEqual([]);
  expect(seen.events).toContain('read:default.md');
  expect(seen.promptTexts).toEqual(['keep working', AUTO_RESUME_PROMPT]);
  expect(seen.events.indexOf('read:default.md')).toBeLessThan(seen.events.indexOf(`prompt:${AUTO_RESUME_PROMPT}`));
});

test('auto-compact: not below the auto level', async ($, on) => {
  const seen = world($, on, { cwd: TEST_FOLDER, threshold: THRESHOLD, tokens: () => AUTO_BELOW });
  await $.turn.complete(completedTurn());
  expect(seen.runs.length).toBe(0);
  expect(seen.promptTexts).toEqual([]);
});

test('auto-compact: follows featuresUnder', async ($, on) => {
  const seen = world($, on, { cwd: INSIDE, reads: READS, threshold: THRESHOLD, tokens: () => AUTO_AT, run: () => good(1000, 500) });
  await $.turn.complete(completedTurn());
  if (featuresOn(INSIDE)) {
    expect(seen.runs.length).toBe(1);
  } else {
    expect(seen.runs.length).toBe(0);
    expect(seen.usageCalls.length).toBe(0);
  }
});

// Inside onlyUnder's parent but outside every root: the features (and the hook itself) stay OFF.
test('featuresUnder: a sibling folder outside all roots keeps features off', async ($, on) => {
  const cwd = 'C:/projects/example-project-team';
  expect(featuresOn(cwd)).toBe(false);
  const seen = world($, on, { cwd, reads: READS, threshold: THRESHOLD, tokens: () => AUTO_AT, run: () => good(1000, 500) });
  const r: any = await $.tool.call(readTool);
  expect(r.context ?? []).toEqual([]);
  await $.turn.complete(completedTurn());
  expect(seen.runs.length).toBe(0);
  expect(seen.cardRuns).toHaveLength(0);
  expect(await $.session.compact(compactInput('manual'))).toEqual({ skip: BUILT_IN });
  expect(seen.runs.length).toBe(0);
});

test('auto-compact: not for subagents or aborted turns', async ($, on) => {
  const seen = world($, on, { cwd: TEST_FOLDER, threshold: THRESHOLD, tokens: () => AUTO_AT });
  await $.turn.complete(completedTurn({ agentId: 'sub-1' }));
  await $.turn.complete(completedTurn({ isAborted: true }));
  expect(seen.runs.length).toBe(0);
  expect(seen.usageCalls.length).toBe(0);
});

test('auto-compact: one compaction per crossing, re-armed below the auto level', async ($, on) => {
  let tokens = AUTO_AT;
  const seen = world($, on, {
    cwd: TEST_FOLDER,
    threshold: THRESHOLD,
    tokens: () => tokens,
    run: () => good(1000, 500),
  });
  await $.turn.complete(completedTurn());
  await $.turn.complete(completedTurn());
  tokens = AUTO_BELOW;
  await $.turn.complete(completedTurn());
  tokens = AUTO_AT;
  await $.turn.complete(completedTurn());
  expect(seen.runs.length).toBe(2);
});

test('auto-compact: hard cap of 2 per session, even when re-armed', async ($, on) => {
  let tokens = AUTO_AT;
  const seen = world($, on, {
    cwd: TEST_FOLDER,
    threshold: THRESHOLD,
    tokens: () => tokens,
    compactThrows: true,
  });
  for (let i = 0; i < 4; i++) {
    tokens = AUTO_AT;
    await $.turn.complete(completedTurn());
    tokens = AUTO_BELOW;
    await $.turn.complete(completedTurn());
  }
  expect(seen.runs.length).toBe(2);
  expect(seen.commandCalls).toEqual(['compact', 'compact']);
});

test('auto-compact: autoCompactAtPercent 0 disables it', () => {
  expect(autoCompactAction(AUTO_AT, THRESHOLD, 0, false)).toBe('off');
});

test('auto-resume: manual compaction does not submit a continuation', async ($, on) => {
  const seen = world($, on, { cwd: TEST_FOLDER, reads: READS, run: () => good(1000, 500) });
  await $.session.compact(compactInput('manual'));
  expect(seen.promptTexts).toEqual([]);
});

test('auto-compact: compact() reject queues /compact and one resume prompt', async ($, on) => {
  const seen = world($, on, {
    cwd: TEST_FOLDER,
    threshold: THRESHOLD,
    tokens: () => AUTO_AT,
    compactThrows: true,
  });
  const result = await $.turn.complete(completedTurn());
  for (let i = 0; i < 20 && seen.promptTexts.length === 0; i++) await new Promise((resolve) => setTimeout(resolve, 1));
  expect(result.text).toBe('done');
  expect(seen.compactTriggers.length).toBe(1);
  expect(seen.commandCalls).toEqual(['compact']);
  expect(seen.promptTexts).toEqual([AUTO_RESUME_PROMPT]);
  expect(seen.events.indexOf('command:compact')).toBeLessThan(seen.events.indexOf(`prompt:${AUTO_RESUME_PROMPT}`));
});

test('auto-compact: command.run rejection is swallowed and the turn completes', async ($, on) => {
  const seen = world($, on, {
    cwd: TEST_FOLDER,
    threshold: THRESHOLD,
    tokens: () => AUTO_AT,
    compactThrows: true,
    commandThrows: true,
  });
  const result = await $.turn.complete(completedTurn());
  for (let i = 0; i < 20 && seen.promptTexts.length === 0; i++) await new Promise((resolve) => setTimeout(resolve, 1));
  expect(result.text).toBe('done');
  expect(seen.commandCalls).toEqual(['compact']);
  expect(seen.promptTexts).toEqual([AUTO_RESUME_PROMPT]);
  expect(seen.events.indexOf('command:compact')).toBeLessThan(seen.events.indexOf(`prompt:${AUTO_RESUME_PROMPT}`));
});

test('warning: a non-owner session is told where to save its checkpoint', async ($, on) => {
  const line = 'You are Project Manager, not this folder owner: write your checkpoint to .claude/resume/example project-project-manager.md';
  const seen = world($, on, {
    cwd: TEST_FOLDER, reads: READS, threshold: THRESHOLD, tokens: () => WARN_AT, sessionId: 'abc-123',
    cardRun: (argv: readonly string[]) => ({ exitCode: 0, stdout: argv.includes('--save-target') ? line + '\n' : '', stderr: '' }),
  });
  const first: any = await $.tool.call(readTool);
  expect(first.context).toEqual([`${warningText(WARN_AT)}\n${line}`]);
  expect(seen.cardRuns[0].argv.slice(-3)).toEqual(['--session-id', 'abc-123', '--save-target']);
});

test('warning: the plain warning still goes out when the save-target lookup fails', async ($, on) => {
  world($, on, {
    cwd: TEST_FOLDER, reads: READS, threshold: THRESHOLD, tokens: () => WARN_AT, sessionId: 'abc-123',
    cardRun: () => ({ exitCode: 1, stdout: '', stderr: 'boom' }),
  });
  const first: any = await $.tool.call(readTool);
  expect(first.context).toEqual([warningText(WARN_AT)]);
});

test('story prompt: includes tool-call descriptions, newest last', async ($, on) => {
  const seen = world($, on, {
    cwd: TEST_FOLDER,
    run: () => good(1000, 500),
    cardRun: () => ({ exitCode: 0, stdout: '## Resume\n<<STORY>>', stderr: '' }),
  });
  const messages = [
    { role: 'assistant', text: 'old advice to the lead agent', toolUses: [] },
    { role: 'assistant', text: '', toolUses: [{ tool: 'Bash', input: { command: 'pytest', description: 'Test the batch of eight PRs' } }] },
  ];
  await $.session.compact({ ...compactInput('manual'), messages } as any);
  const prompt: string = seen.modelCalls[0]?.prompt ?? '';
  expect(prompt).toContain('action: Test the batch of eight PRs');
  expect(prompt.indexOf('old advice to the lead agent')).toBeLessThan(prompt.indexOf('action: Test the batch'));
});
