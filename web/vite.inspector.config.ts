import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join, resolve } from 'node:path';

const rootDir = fileURLToPath(new URL('.', import.meta.url));
const outDir = resolve(rootDir, 'dist/inspector-assets');

export default defineConfig({
  publicDir: false,
  plugins: [
    react(),
    {
      name: 'q4sm-inspector-manifest',
      writeBundle(options) {
        const dir = options.dir ? resolve(options.dir) : outDir;
        const files = readdirSync(dir)
          .filter((name) => name !== 'manifest.json' && statSync(join(dir, name)).isFile())
          .sort()
          .map((name) => {
            const data = readFileSync(join(dir, name));
            return {
              name,
              bytes: data.length,
              sha256: createHash('sha256').update(data).digest('hex'),
            };
          });
        writeFileSync(
          join(dir, 'manifest.json'),
          JSON.stringify({ schema: 'q4sm.inspector-assets.v1', files }, null, 2) + '\n',
        );
      },
    },
  ],
  build: {
    outDir,
    emptyOutDir: true,
    cssCodeSplit: false,
    assetsInlineLimit: 0,
    rollupOptions: {
      preserveEntrySignatures: 'strict',
      input: resolve(rootDir, 'src/inspector/main.tsx'),
      output: {
        format: 'es',
        entryFileNames: 'inspector.js',
        chunkFileNames: 'inspector-[name].js',
        assetFileNames: 'inspector.[ext]',
        inlineDynamicImports: true,
      },
    },
  },
});
