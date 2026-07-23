import { spawn } from 'node:child_process';

export function callRuntime(request) {
  return new Promise((resolve, reject) => {
    const child = spawn('php', ['local/php/BgaRuntime.php']);
    let stdout = '';
    let stderr = '';

    child.stdout.setEncoding('utf8');
    child.stderr.setEncoding('utf8');
    child.stdout.on('data', chunk => stdout += chunk);
    child.stderr.on('data', chunk => stderr += chunk);
    child.on('error', reject);
    child.on('close', code => {
      if (code !== 0) {
        reject(new Error(stderr.trim() || stdout.trim() || `PHP runtime exited with code ${code}`));
        return;
      }

      try {
        resolve(JSON.parse(stdout));
      } catch (error) {
        reject(new Error(`Invalid PHP runtime response: ${error.message}`));
      }
    });
    child.stdin.end(JSON.stringify(request));
  });
}
