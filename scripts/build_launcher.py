"""Сборка exe-лаунчера для detect_wheels.py встроенным компилятором C# (csc.exe, .NET Framework 4.x).

Исходник: tools/launcher/Launcher.cs (WinForms: список видео из data\\raw_videos, оценка времени,
запуск detect_wheels.py, прогресс в %, кнопка «Остановить» с сохранением частичных результатов).
Результат: dist/detect_wheels.exe (запускать двойным кликом; .NET Framework 4.x есть в Windows 10/11).

Запуск: python scripts/build_launcher.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tools" / "launcher" / "Launcher.cs"
OUT = ROOT / "dist" / "detect_wheels.exe"


def find_csc() -> str:
    candidates = [
        Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"),
        Path(r"C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    for name in ("csc.exe", "dotnet"):
        p = shutil.which(name)
        if p and name == "csc.exe":
            return p
    raise FileNotFoundError("csc.exe не найден (нужен .NET Framework 4.x, встроен в Windows 10/11)")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    csc = find_csc()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        csc, "/nologo", "/target:winexe", "/codepage:65001", "/optimize+",
        f"/out:{OUT}",
        "/r:System.Windows.Forms.dll", "/r:System.Drawing.dll", "/r:System.Core.dll",
        "/r:System.Web.Extensions.dll",
        str(SRC),
    ]
    print("csc:", csc)
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (res.stdout or "") + (res.stderr or "")
    if out.strip():
        print(out.strip())
    if res.returncode != 0 or not OUT.exists():
        print("Сборка не удалась")
        return 1
    print(f"Готово: {OUT} ({OUT.stat().st_size / 1024:.0f} КБ)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
