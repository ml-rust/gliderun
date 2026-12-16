// Generate desktop packaging formats only. The editable master lives in the UI.
import { copyFileSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const output = mkdtempSync(join(tmpdir(), "gliderun-icons-"));
try {
  const run = Bun.spawnSync(["bun", "run", "tauri", "icon", "ui/icons/app.svg", "-o", output]);
  if (!run.success) throw new Error(run.stderr.toString());
  for (const file of ["32x32.png", "64x64.png", "128x128.png", "128x128@2x.png",
                      "icon.png", "icon.ico", "icon.icns"]) {
    copyFileSync(join(output, file), join("src-tauri/icons", file));
  }
} finally {
  rmSync(output, { recursive: true, force: true });
}
