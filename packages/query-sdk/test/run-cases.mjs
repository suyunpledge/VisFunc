export async function runCases(runtime, cases) {
  const results = [];
  for (const { kind, argument } of cases) {
    try {
      const result =
        kind === "timing"
          ? runtime.timing(argument)
          : await runtime.call(argument);
      results.push({ ok: true, result });
    } catch (error) {
      results.push({ ok: false, error: error.message });
    }
  }
  return results;
}
