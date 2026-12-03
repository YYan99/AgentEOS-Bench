import { defineTool } from '@deepseek-ai/dsh-tools';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
const run = promisify(execFile);
export const name = 'sat-planner';
export const inject = ['tools', 'workingDirectory'];
export function apply(ctx) {
  for (const mode of ['context', 'evaluate']) {
    ctx.tools.register(defineTool({
      name: `sat_${mode}`,
      description: mode === 'context'
        ? 'Read EOS instance scale, resource upper bounds and algorithm guidance. Load the sat-planning skill before developing a solver.'
        : 'Evaluate a solve source on the configured training instances. Return validated profit, upper-bound gaps, timing and errors; save full schedules.',
      parameters: mode === 'context' ? {} : {
        source_path: { type: 'string', required: true, description: 'Path to the Python solve source.' }
      },
      output: { schema: { type: 'object', properties: {}, additionalProperties: true }, render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }] },
      async execute(args, exec) {
        const cwd = await ctx.workingDirectory.ensure(exec.agent, exec.signal);
        const { stdout } = await run('/opt/venv/bin/python',
          ['/opt/sat-planner/context.py', mode, ...(mode === 'evaluate' ? [args.source_path] : [])],
          { cwd, signal: exec.signal, maxBuffer: 16 * 1024 * 1024 });
        return JSON.parse(stdout);
      }
    }));
  }
}
