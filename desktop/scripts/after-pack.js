// electron-builder drops node_modules folders from extraResources, but the Next.js
// standalone server needs its own node_modules. Copy the whole server after packing.
const fs = require('node:fs');
const path = require('node:path');

exports.default = async function afterPack(context) {
  const resources =
    context.electronPlatformName === 'darwin'
      ? path.join(context.appOutDir, `${context.packager.appInfo.productFilename}.app`, 'Contents', 'Resources')
      : path.join(context.appOutDir, 'resources');
  const source = path.join(context.packager.projectDir, 'web-server');
  if (!fs.existsSync(path.join(source, 'server.js'))) {
    throw new Error('web-server/ is missing. Run "npm run build:web" before packaging.');
  }
  const target = path.join(resources, 'web-server');
  fs.rmSync(target, { recursive: true, force: true });
  fs.cpSync(source, target, { recursive: true });
};
