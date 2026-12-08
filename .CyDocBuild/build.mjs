import { readFile, copyFile } from 'node:fs/promises';
import { spawnSync } from 'node:child_process';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const args = process.argv.slice(2);
const sourceIndex = args.indexOf('--cydoc');
const source = sourceIndex >= 0 ? args[sourceIndex + 1] : process.env.CYDOC_DIR;
if (!source || source.startsWith('--')) {
  console.error('Use: node .CyDocBuild/build.mjs --cydoc PATH_TO_BUILT_CYDOC_0_2_0 [--check]');
  process.exit(2);
}
const cydoc = resolve(source);
const pkg = JSON.parse(await readFile(resolve(cydoc, 'package.json'), 'utf8'));
if (pkg.name !== 'cydoc' || pkg.version !== '0.2.0') {
  throw new Error('CyNSD documentation requires CyDoc 0.2.0.');
}
const config = resolve(dirname(fileURLToPath(import.meta.url)), 'cydoc.config.json');
const result = spawnSync(process.execPath, [resolve(cydoc, 'tools/cli.mjs'), args.includes('--check') ? 'check' : 'build', config], { stdio: 'inherit' });
if (result.error) throw result.error;
if (result.status === 0) {
  const workspace = dirname(fileURLToPath(import.meta.url));
  await copyFile(resolve(workspace, 'notices/CyDoc.LICENSE.txt'), resolve(workspace, '../Documentation/DocData/CyDoc.LICENSE.txt'));
}
process.exitCode = result.status ?? 1;
