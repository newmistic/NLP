"""Read-only Python checks for saved workspace files; never execute their code."""
from __future__ import annotations

import builtins
import symtable

from src.sandbox import SandboxError, resolve


def python_findings(agent_id: str, relative: str) -> list[str]:
    if not relative.endswith('.py'):
        return []
    try:
        path = resolve(agent_id, relative)
        if path.stat().st_size > 256 * 1024:
            return []
        source = path.read_text(encoding='utf-8')
        table = symtable.symtable(source, relative, 'exec')
    except SyntaxError as exc:
        return [f'{relative}:{exc.lineno}: Python syntax error: {exc.msg}']
    except (OSError, UnicodeError, ValueError, SandboxError):
        return []
    defined = {symbol.get_name() for symbol in table.get_symbols()
               if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()}
    known = defined | set(dir(builtins)) | {'__file__', '__name__', '__package__', '__builtins__',
                                          '__spec__', '__loader__', '__cached__'}
    missing = set()
    pending = [table]
    while pending:
        scope = pending.pop()
        missing.update(symbol.get_name() for symbol in scope.get_symbols()
                       if symbol.is_global() and symbol.is_referenced() and symbol.get_name() not in known)
        pending.extend(scope.get_children())
    return ([f'{relative}: possibly undefined global names: {", ".join(sorted(missing)[:20])}. '
             'Complete their definitions or verify that runtime initialization deliberately supplies them.']
            if missing else [])
