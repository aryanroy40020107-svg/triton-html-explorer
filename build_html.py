#!/usr/bin/env python3
import difflib
import html
import json
import os
import pathlib
import re
import subprocess
import sys
from collections import defaultdict

VERSIONS = ["v2.0.0", "v3.1.0", "v3.9.0"]
VALID_EXTS = (".cpp", ".cc", ".c", ".h", ".hpp", ".td", ".py")
SKIP_DIRS = {"test", "tests", "unittest", "docs", "benchmarks", "tutorials"}

IGNORE_WORDS = {
    "if", "else", "for", "while", "do", "switch", "case", "default", "break",
    "continue", "return", "goto", "sizeof", "typedef", "struct", "union", "enum",
    "class", "namespace", "template", "typename", "using", "public", "private",
    "protected", "virtual", "override", "final", "static", "extern", "const",
    "constexpr", "volatile", "inline", "void", "char", "short", "int", "long",
    "float", "double", "bool", "auto", "signed", "unsigned", "NULL", "nullptr",
    "true", "false", "def", "import", "from", "as", "pass", "None", "True",
    "False", "self", "cls", "and", "or", "not", "in", "is", "lambda", "with", "yield"
}

# Core MLIR / Triton / GPU Compiler Primitives highlighted in red/bold
CORE_PRIMITIVES = {
    "matchAndRewrite", "replaceOp", "replaceOpWithNewOp", "create",
    "populateTritonGPUToLLVMPatterns", "addPass", "runOnOperation",
    "jit", "autotune", "heuristics", "program_id", "arange", "load", "store", "dot"
}

MACRO_DEF_RE = re.compile(r"^\s*#\s*define\s+([a-zA-Z_]\w*)(.*)")
CPP_FUNC_RE = re.compile(r"^[a-zA-Z_][\w:<>\s\*&]*?\b([a-zA-Z_]\w*)\s*\([^;]*?\)\s*(?:const\s*)?(?:override\s*)?\{?\s*$")
TYPE_DEF_RE = re.compile(r"^\s*(?:typedef\s+)?(?:struct|class|union|enum)\s+([a-zA-Z_]\w*)")
PY_DEF_RE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([a-zA-Z_]\w*)\s*[\(:]")
TD_DEF_RE = re.compile(r"^\s*(?:def|class|multiclass)\s+([a-zA-Z_]\w*)")
INCLUDE_RE = re.compile(r'^(\s*#\s*include\s*)(&quot;|&lt;)([^&]+)(&quot;|&gt;)')


def git_ls_tree(repo: pathlib.Path, tag: str):
    out = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "-r", tag], text=True)
    files = {}
    for line in out.splitlines():
        meta, path = line.split("\t", 1)
        _, obj_type, sha = meta.split()
        parts = set(pathlib.PurePosixPath(path).parts[:-1])
        if obj_type == "blob" and path.endswith(VALID_EXTS) and not (parts & SKIP_DIRS):
            files[path] = sha
    return files


def git_read_blob(repo: pathlib.Path, sha: str) -> str:
    raw = subprocess.check_output(["git", "-C", str(repo), "cat-file", "-p", sha])
    return raw.decode("utf-8", errors="replace")


def index_version(tag: str, files: dict, blob_cache: dict):
    defs = defaultdict(list)
    tooltips = {}
    for path, sha in files.items():
        lines = blob_cache[sha].splitlines()
        is_py = path.endswith(".py")
        is_td = path.endswith(".td")
        for idx, line in enumerate(lines, 1):
            if is_py:
                m = PY_DEF_RE.match(line)
                if m and m.group(1) not in IGNORE_WORDS:
                    sym = m.group(1)
                    defs[sym].append([path, idx])
                    tooltips.setdefault(sym, line.strip()[:120])
            elif is_td:
                m = TD_DEF_RE.match(line)
                if m and m.group(1) not in IGNORE_WORDS:
                    sym = m.group(1)
                    defs[sym].append([path, idx])
                    tooltips.setdefault(sym, line.strip()[:120])
            else:
                for rx in (MACRO_DEF_RE, CPP_FUNC_RE, TYPE_DEF_RE):
                    m = rx.match(line)
                    if m and m.group(1) not in IGNORE_WORDS:
                        sym = m.group(1)
                        defs[sym].append([path, idx])
                        tooltips.setdefault(sym, line.strip()[:120])
                        break

    known = set(defs.keys())
    def_locs = {tuple(loc) for locs in defs.values() for loc in locs}
    refs = defaultdict(list)

    for path, sha in files.items():
        for idx, line in enumerate(blob_cache[sha].splitlines(), 1):
            code_part = line.split("//")[0]
            if path.endswith(".py"):
                code_part = code_part.split("#")[0]
            for m in re.finditer(r"\b([a-zA-Z_]\w*)\b", code_part):
                w = m.group(1)
                if w in known and len(refs[w]) < 150 and (path, idx) not in def_locs:
                    refs[w].append([path, idx])

    xref = {sym: {"defs": defs[sym][:30], "refs": refs[sym]} for sym in known}
    return xref, tooltips


def resolve_include(inc_path: str, cur_path: str, all_paths: set, inc_roots: list):
    cur_dir = pathlib.PurePosixPath(cur_path).parent
    candidates = [str(cur_dir / inc_path)] + [f"{r}/{inc_path}".lstrip("/") for r in inc_roots]
    for cand in candidates:
        norm = os.path.normpath(cand).replace("\\", "/")
        if norm in all_paths:
            return norm
    return None


def compute_added_lines(prev_text: str | None, cur_text: str) -> set:
    if not prev_text:
        return set()
    added = set()
    matcher = difflib.SequenceMatcher(None, prev_text.splitlines(), cur_text.splitlines(), autojunk=False)
    for tag, _, _, j1, j2 in matcher.get_opcodes():
        if tag in ("insert", "replace"):
            added.update(range(j1 + 1, j2 + 1))
    return added


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{tag} — {path}</title>
<style>
  body {{ margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #0d1117; color: #c9d1d9; display: flex; flex-direction: column; height: 100vh; }}
  header {{ background: #161b22; padding: 10px 16px; border-bottom: 1px solid #30363d; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  select, button, input {{ background: #21262d; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 4px 10px; cursor: pointer; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 6px; padding: 6px 16px; background: #161b22; border-bottom: 1px solid #30363d; }}
  .pill {{ background: #1f6feb22; color: #58a6ff; padding: 2px 8px; border-radius: 12px; font-size: 12px; text-decoration: none; }}
  .workspace {{ display: flex; flex: 1; overflow: hidden; }}
  .code-pane {{ flex: 1; overflow: auto; padding: 12px 0; }}
  .line {{ display: flex; padding: 0 16px; line-height: 1.45; font-size: 13px; white-space: pre; }}
  .line:target {{ background: #bb800933; }}
  .line.added {{ border-left: 3px solid #3fb950; background: #2ea04315; }}
  .lno {{ width: 52px; color: #6e7681; text-decoration: none; user-select: none; flex-shrink: 0; }}
  .sym {{ color: #79c0ff; cursor: pointer; }}
  .sym:hover {{ text-decoration: underline; }}
  .ipc {{ color: #ff7b72; font-weight: bold; cursor: pointer; }}
  .inc {{ color: #a5d6ff; text-decoration: underline; }}
  #xref-modal {{ display: none; position: fixed; bottom: 16px; right: 24px; width: 460px; max-height: 55vh; overflow: auto; background: #161b22; border: 1px solid #58a6ff; border-radius: 8px; padding: 12px; z-index: 50; box-shadow: 0 8px 24px #000000aa; }}
  #notes-drawer {{ width: 340px; background: #161b22; border-left: 1px solid #30363d; padding: 12px; display: flex; flex-direction: column; gap: 8px; overflow-y: auto; }}
  textarea {{ flex: 1; min-height: 160px; background: #0d1117; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 8px; font-family: sans-serif; }}
</style>
</head>
<body>
<header>
  <a href="{root_rel}index.html" style="color:#58a6ff;text-decoration:none;font-weight:bold;">Triton GPU Compiler Explorer</a>
  <select onchange="switchVersion(this.value)">{version_options}</select>
  <span>{path}</span>
  <button onclick="toggleNotes()">Notes & PDFs</button>
</header>
<div class="pills">{pills_html}</div>
<div class="workspace">
  <div class="code-pane">{code_html}</div>
  <aside id="notes-drawer" style="display:none;">
    <strong>Private Encrypted Study Notes</strong>
    <small style="color:#8b949e;">Scope: {path} (stored locally in IndexedDB)</small>
    <input type="password" id="note-pass" placeholder="Set/Enter Vault Password">
    <select id="note-scope">
      <option value="file:{path}">File: {path}</option>
      <option value="mod:{module_dir}">Module: {module_dir}/</option>
    </select>
    <textarea id="note-text" placeholder="Write high-level MLIR/PTX/ROCm notes here..."></textarea>
    <input type="file" id="note-file" accept="image/*,.pdf" multiple>
    <div style="display:flex;gap:6px;">
      <button onclick="saveVault()">Unlock / Save</button>
      <button onclick="loadVault()">Load</button>
    </div>
    <div id="attachments-list"></div>
  </aside>
</div>
<div id="xref-modal"></div>
<script src="{root_rel}{tag}/xref_index.js"></script>
<script>
const ROOT_REL = "{root_rel}";
const CUR_TAG = "{tag}";
const CUR_PATH = "{path}";

function switchVersion(newTag) {{
  window.location.href = ROOT_REL + newTag + "/" + CUR_PATH + ".html";
}}

function showXref(sym) {{
  const data = window.XREF_INDEX && window.XREF_INDEX[sym];
  if (!data) return;
  const box = document.getElementById("xref-modal");
  let html = `<div style="display:flex;justify-content:space-between;"><strong>${{sym}}</strong><button onclick="this.parentElement.parentElement.style.display='none'">✕</button></div>`;
  html += `<div style="color:#3fb950;margin-top:6px;">Definitions (${{data.defs.length}})</div>`;
  data.defs.forEach(([f, l]) => {{
    html += `<div><a style="color:#58a6ff" href="${{ROOT_REL}}${{CUR_TAG}}/${{f}}.html#L${{l}}">${{f}}:${{l}}</a></div>`;
  }});
  html += `<div style="color:#d29922;margin-top:6px;">References (${{data.refs.length}})</div>`;
  data.refs.forEach(([f, l]) => {{
    html += `<div><a style="color:#c9d1d9" href="${{ROOT_REL}}${{CUR_TAG}}/${{f}}.html#L${{l}}">${{f}}:${{l}}</a></div>`;
  }});
  box.innerHTML = html;
  box.style.display = "block";
}}

function toggleNotes() {{
  const d = document.getElementById("notes-drawer");
  d.style.display = d.style.display === "none" ? "flex" : "none";
}}

function openDB() {{
  return new Promise((res, rej) => {{
    const req = indexedDB.open("TritonStudyVault", 1);
    req.onupgradeneeded = () => req.result.createObjectStore("notes");
    req.onsuccess = () => res(req.result);
    req.onerror = () => rej(req.error);
  }});
}}

async function deriveKey(password, salt) {{
  const enc = new TextEncoder();
  const baseKey = await crypto.subtle.importKey("raw", enc.encode(password), "PBKDF2", false, ["deriveKey"]);
  return crypto.subtle.deriveKey(
    {{ name: "PBKDF2", salt, iterations: 100000, hash: "SHA-256" }},
    baseKey,
    {{ name: "AES-GCM", length: 256 }},
    false,
    ["encrypt", "decrypt"]
  );
}}

async function saveVault() {{
  const pass = document.getElementById("note-pass").value;
  if (!pass) return alert("Enter a password first to lock your notes/PDFs.");
  const scope = document.getElementById("note-scope").value;
  const text = document.getElementById("note-text").value;
  const files = document.getElementById("note-file").files;
  const attachments = [];
  for (const f of files) {{
    const buf = await f.arrayBuffer();
    attachments.push({{ name: f.name, type: f.type, bytes: Array.from(new Uint8Array(buf)) }});
  }}
  const payload = JSON.stringify({{ text, attachments }});
  const salt = crypto.getRandomValues(new Uint8Array(16));
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const key = await deriveKey(pass, salt);
  const cipher = await crypto.subtle.encrypt({{ name: "AES-GCM", iv }}, key, new TextEncoder().encode(payload));
  const db = await openDB();
  const tx = db.transaction("notes", "readwrite");
  tx.objectStore("notes").put({{ salt: Array.from(salt), iv: Array.from(iv), cipher: Array.from(new Uint8Array(cipher)) }}, scope);
  alert("Encrypted & saved locally!");
}}

async function loadVault() {{
  const pass = document.getElementById("note-pass").value;
  if (!pass) return alert("Enter your vault password.");
  const scope = document.getElementById("note-scope").value;
  const db = await openDB();
  const tx = db.transaction("notes", "readonly");
  const req = tx.objectStore("notes").get(scope);
  req.onsuccess = async () => {{
    if (!req.result) return alert("No saved notes for this scope yet.");
    try {{
      const key = await deriveKey(pass, new Uint8Array(req.result.salt));
      const plain = await crypto.subtle.decrypt(
        {{ name: "AES-GCM", iv: new Uint8Array(req.result.iv) }},
        key,
        new Uint8Array(req.result.cipher)
      );
      const data = JSON.parse(new TextDecoder().decode(plain));
      document.getElementById("note-text").value = data.text || "";
      const list = document.getElementById("attachments-list");
      list.innerHTML = "";
      (data.attachments || []).forEach(att => {{
        const blob = new Blob([new Uint8Array(att.bytes)], {{ type: att.type }});
        const url = URL.createObjectURL(blob);
        list.innerHTML += `<div><a style="color:#58a6ff" href="${{url}}" target="_blank">${{att.name}}</a></div>`;
      }});
    }} catch (e) {{
      alert("Wrong password or corrupted vault data.");
    }}
  }};
}}
</script>
</body>
</html>
"""


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <triton_repo_path> <output_dir>", file=sys.stderr)
        sys.exit(1)

    repo = pathlib.Path(sys.argv[1])
    out_dir = pathlib.Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    version_trees = {}
    blob_cache = {}
    for tag in VERSIONS:
        print(f"Scanning {tag}...")
        files = git_ls_tree(repo, tag)
        version_trees[tag] = files
        for sha in files.values():
            if sha not in blob_cache:
                blob_cache[sha] = git_read_blob(repo, sha)

    prev_files = {}
    for tag in VERSIONS:
        print(f"Indexing & rendering {tag}...")
        files = version_trees[tag]
        all_paths = set(files.keys())
        inc_roots = sorted({str(pathlib.PurePosixPath(p).parent) for p in all_paths if p.endswith((".h", ".hpp", ".td"))})
        xref, tooltips = index_version(tag, files, blob_cache)
        known = set(xref.keys())

        tag_dir = out_dir / tag
        tag_dir.mkdir(parents=True, exist_ok=True)
        (tag_dir / "xref_index.js").write_text("window.XREF_INDEX = " + json.dumps(xref) + ";", encoding="utf-8")

        for path, sha in files.items():
            text = blob_cache[sha]
            prev_sha = prev_files.get(path)
            prev_text = blob_cache[prev_sha] if prev_sha and prev_sha != sha else None
            added_lines = compute_added_lines(prev_text, text)

            depth = len(pathlib.PurePosixPath(path).parts)
            root_rel = "../" * depth
            pills = []
            code_rows = []

            for idx, raw_line in enumerate(text.splitlines(), 1):
                for rx in (CPP_FUNC_RE, PY_DEF_RE, TD_DEF_RE):
                    m = rx.match(raw_line)
                    if m and m.group(1) not in IGNORE_WORDS and len(pills) < 12:
                        pills.append(f'<a class="pill" href="#L{idx}">{html.escape(m.group(1))}</a>')
                        break

                esc = html.escape(raw_line)
                inc_m = INCLUDE_RE.match(esc)
                if inc_m:
                    target = resolve_include(inc_m.group(3), path, all_paths, inc_roots)
                    if target:
                        rel_href = os.path.relpath(
                            f"{tag}/{target}.html",
                            f"{tag}/{pathlib.PurePosixPath(path).parent}"
                        ).replace("\\", "/")
                        rendered_line = f'{inc_m.group(1)}{inc_m.group(2)}<a class="inc" href="{rel_href}">{inc_m.group(3)}</a>{inc_m.group(4)}'
                    else:
                        rendered_line = esc
                else:
                    def repl(m):
                        w = m.group(1)
                        if w in CORE_PRIMITIVES:
                            return f'<span class="ipc" onclick="showXref(\'{w}\')">{w}</span>'
                        if w in known:
                            tip = html.escape(tooltips.get(w, ""), quote=True)
                            return f'<span class="sym" title="{tip}" onclick="showXref(\'{w}\')">{w}</span>'
                        return w
                    rendered_line = re.sub(r"\b([a-zA-Z_]\w*)\b", repl, esc)

                cls = "line added" if idx in added_lines else "line"
                code_rows.append(f'<div class="{cls}" id="L{idx}"><a class="lno" href="#L{idx}">{idx}</a><span>{rendered_line}</span></div>')

            ver_opts = "".join(f'<option value="{v}" {"selected" if v == tag else ""}>{v}</option>' for v in VERSIONS)
            mod_dir = str(pathlib.PurePosixPath(path).parent)
            out_file = tag_dir / f"{path}.html"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(
                HTML_TEMPLATE.format(
                    tag=tag, path=path, root_rel=root_rel, version_options=ver_opts,
                    pills_html="".join(pills), code_html="\n".join(code_rows), module_dir=mod_dir
                ),
                encoding="utf-8"
            )
        prev_files = files

    links = "".join(f'<li><a href="{v}/index.html" style="color:#58a6ff;">{v} ({len(version_trees[v])} files)</a></li>' for v in VERSIONS)
    for v in VERSIONS:
        file_list = "".join(f'<li><a href="{p}.html" style="color:#c9d1d9;">{p}</a></li>' for p in sorted(version_trees[v]))
        (out_dir / v / "index.html").write_text(
            f'<body style="background:#0d1117;color:#c9d1d9;font-family:monospace;padding:20px;"><h2>OpenAI Triton {v}</h2><ul>{file_list}</ul></body>',
            encoding="utf-8"
        )
    (out_dir / "index.html").write_text(
        f'<body style="background:#0d1117;color:#c9d1d9;font-family:monospace;padding:20px;"><h1>OpenAI Triton Multi-Version Explorer</h1><ul>{links}</ul></body>',
        encoding="utf-8"
    )


if __name__ == "__main__":
    main()
