// The plugin's default levels, in one place. plugin.json userConfig defaults must equal these
// (tests/test_plugin_levels.py checks it), jev.ts uses them as fallbacks, and jev.test.ts checks
// that the levels the loaded hook actually uses are these.
export const LEVELS = {
  warnAtPercent: 90,
  autoCompactAtPercent: 95,
  minReductionRatio: 0.35,
  // Example roots (`;`-separated): replace with your project folders (ADD-PROJECT does it).
  featuresUnder: 'C:/projects/your-project;C:/projects/owned-example',
} as const;
