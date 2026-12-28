/* Kenny Offline Code Block Highlighter, Language Detector & Raw Code Registry
 * Zero external dependencies — works 100% offline with Kenny's dark theme.
 */

(function () {
  const rawStore = new Map();
  let nextBlockId = 1;

  const LANG_ALIASES = {
    py: "python",
    python: "python",
    python3: "python",
    js: "javascript",
    jsx: "javascript",
    mjs: "javascript",
    cjs: "javascript",
    javascript: "javascript",
    ts: "typescript",
    tsx: "typescript",
    typescript: "typescript",
    html: "html",
    htm: "html",
    xml: "xml",
    svg: "xml",
    css: "css",
    scss: "css",
    less: "css",
    json: "json",
    jsonc: "json",
    sh: "bash",
    bash: "bash",
    zsh: "bash",
    shell: "bash",
    ps1: "powershell",
    pwsh: "powershell",
    powershell: "powershell",
    bat: "batch",
    cmd: "batch",
    sql: "sql",
    c: "c",
    h: "c",
    cpp: "cpp",
    cc: "cpp",
    cxx: "cpp",
    hpp: "cpp",
    cs: "csharp",
    csharp: "csharp",
    java: "java",
    go: "go",
    golang: "go",
    rs: "rust",
    rust: "rust",
    yaml: "yaml",
    yml: "yaml",
    toml: "toml",
    md: "markdown",
    markdown: "markdown",
    txt: "text",
    text: "text",
    plaintext: "text",
  };

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function normalizeLang(rawLang) {
    const cleaned = String(rawLang || "")
      .trim()
      .toLowerCase()
      .replace(/^\.+/, "");
    if (!cleaned) return "";
    return LANG_ALIASES[cleaned] || cleaned;
  }

  function detectLanguage(code, explicitLang) {
    const norm = normalizeLang(explicitLang);
    if (norm) return norm;

    const src = String(code || "").trim();
    if (!src) return "text";

    // JSON check
    if ((src.startsWith("{") && src.endsWith("}")) || (src.startsWith("[") && src.endsWith("]"))) {
      try {
        JSON.parse(src);
        return "json";
      } catch (_ignored) {
        // Not strict JSON; continue heuristics
      }
    }

    // HTML / XML
    if (/^\s*<!DOCTYPE\s+html/i.test(src) || /<\/?(?:html|head|body|div|span|section|script|style|button|input|form)\b/i.test(src)) {
      return "html";
    }

    // Python
    if (
      /^\s*(?:from\s+[\w.]+\s+import|import\s+[\w.]+|def\s+\w+\s*\(|class\s+\w+\s*(?:\(|:)|if\s+__name__\s*==)/m.test(src) ||
      /\b(?:elif|None|True|False|self\.)\b/.test(src)
    ) {
      return "python";
    }

    // PowerShell
    if (/\b(?:Get-|Set-|Write-Output|Write-Host|Select-Object|ForEach-Object)\b/.test(src) || /\$env:/.test(src)) {
      return "powershell";
    }

    // TypeScript / JavaScript
    if (/\b(?:interface\s+\w+|type\s+\w+\s*=|:\s*(?:string|number|boolean|void)\b)/.test(src)) {
      return "typescript";
    }
    if (/\b(?:const|let|var|function|async|await|document\.|window\.|console\.log|export\s+default|=>)\b/.test(src)) {
      return "javascript";
    }

    // CSS
    if (/(?:^|\n)\s*[.#@]?[\w-]+\s*\{[\s\S]*?:[^;]+;/m.test(src)) {
      return "css";
    }

    // SQL
    if (/^\s*(?:SELECT|INSERT\s+INTO|UPDATE|DELETE\s+FROM|CREATE\s+TABLE|ALTER\s+TABLE)\b/im.test(src)) {
      return "sql";
    }

    // C / C++
    if (/^\s*#include\s*[<"]/m.test(src) || /\b(?:std::|printf\s*\(|int\s+main\s*\()/m.test(src)) {
      return "cpp";
    }

    // Bash / Shell
    if (/^#!\/.*(?:bash|sh)\b/m.test(src) || /^\s*(?:sudo|apt|pip|npm|git|cd|ls|grep|chmod|export)\s+/m.test(src)) {
      return "bash";
    }

    return "text";
  }

  const KEYWORDS_BY_LANG = {
    python: new Set([
      "and", "as", "assert", "async", "await", "break", "class", "continue", "def", "del",
      "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in",
      "is", "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while",
      "with", "yield", "match", "case", "True", "False", "None",
    ]),
    javascript: new Set([
      "async", "await", "break", "case", "catch", "class", "const", "continue", "debugger",
      "default", "delete", "do", "else", "export", "extends", "finally", "for", "from",
      "function", "if", "import", "in", "instanceof", "let", "new", "of", "return", "static",
      "super", "switch", "this", "throw", "try", "typeof", "var", "void", "while", "yield",
      "true", "false", "null", "undefined",
    ]),
    typescript: new Set([
      "abstract", "as", "async", "await", "break", "case", "catch", "class", "const", "continue",
      "default", "delete", "do", "else", "enum", "export", "extends", "finally", "for", "from",
      "function", "if", "implements", "import", "in", "instanceof", "interface", "keyof", "let",
      "namespace", "new", "of", "private", "protected", "public", "readonly", "return", "static",
      "super", "switch", "this", "throw", "try", "type", "typeof", "var", "void", "while",
      "true", "false", "null", "undefined",
    ]),
    sql: new Set([
      "select", "from", "where", "join", "inner", "left", "right", "outer", "on", "group",
      "by", "order", "having", "limit", "offset", "insert", "into", "values", "update", "set",
      "delete", "create", "table", "alter", "drop", "index", "as", "and", "or", "not", "null",
      "primary", "key", "foreign", "references", "distinct", "count", "sum", "avg", "asc", "desc",
    ]),
    bash: new Set([
      "if", "then", "else", "elif", "fi", "for", "in", "do", "done", "while", "case", "esac",
      "function", "return", "local", "export", "source", "echo", "exit", "true", "false",
    ]),
    powershell: new Set([
      "if", "else", "elseif", "switch", "for", "foreach", "while", "do", "function", "param",
      "return", "try", "catch", "finally", "throw", "in", "true", "false", "null",
    ]),
    cpp: new Set([
      "auto", "bool", "break", "case", "catch", "char", "class", "const", "constexpr", "continue",
      "default", "delete", "do", "double", "else", "enum", "explicit", "extern", "false", "float",
      "for", "if", "inline", "int", "long", "namespace", "new", "nullptr", "operator", "private",
      "protected", "public", "return", "short", "signed", "sizeof", "static", "struct", "switch",
      "template", "this", "throw", "true", "try", "typedef", "typename", "unsigned", "using",
      "virtual", "void", "while",
    ]),
    c: new Set([
      "auto", "break", "case", "char", "const", "continue", "default", "do", "double", "else",
      "enum", "extern", "float", "for", "goto", "if", "inline", "int", "long", "register",
      "return", "short", "signed", "sizeof", "static", "struct", "switch", "typedef", "union",
      "unsigned", "void", "volatile", "while", "NULL",
    ]),
    go: new Set([
      "break", "case", "chan", "const", "continue", "default", "defer", "else", "fallthrough",
      "for", "func", "go", "goto", "if", "import", "interface", "map", "package", "range",
      "return", "select", "struct", "switch", "type", "var", "true", "false", "nil",
    ]),
    rust: new Set([
      "as", "async", "await", "break", "const", "continue", "crate", "else", "enum", "extern",
      "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut",
      "pub", "ref", "return", "self", "Self", "static", "struct", "super", "trait", "true",
      "type", "unsafe", "use", "where", "while",
    ]),
    java: new Set([
      "abstract", "boolean", "break", "byte", "case", "catch", "char", "class", "continue",
      "default", "do", "double", "else", "enum", "extends", "final", "finally", "float", "for",
      "if", "implements", "import", "instanceof", "int", "interface", "long", "new", "package",
      "private", "protected", "public", "return", "short", "static", "super", "switch", "this",
      "throw", "throws", "try", "void", "while", "true", "false", "null",
    ]),
    csharp: new Set([
      "abstract", "as", "async", "await", "bool", "break", "byte", "case", "catch", "char",
      "class", "const", "continue", "decimal", "default", "do", "double", "else", "enum",
      "false", "finally", "float", "for", "foreach", "if", "in", "int", "interface", "internal",
      "is", "long", "namespace", "new", "null", "object", "override", "private", "protected",
      "public", "readonly", "return", "static", "string", "struct", "switch", "this", "throw",
      "true", "try", "using", "var", "virtual", "void", "while",
    ]),
  };

  const BUILTINS_BY_LANG = {
    python: new Set([
      "print", "len", "range", "int", "str", "float", "bool", "list", "dict", "set", "tuple",
      "open", "type", "isinstance", "enumerate", "zip", "map", "filter", "sum", "min", "max",
      "abs", "round", "sorted", "super", "self", "Exception", "ValueError", "TypeError", "KeyError",
    ]),
    javascript: new Set([
      "console", "document", "window", "Math", "JSON", "Object", "Array", "Promise", "Map",
      "Set", "Date", "Error", "fetch", "setTimeout", "clearTimeout", "parseInt", "parseFloat",
    ]),
    typescript: new Set([
      "console", "document", "window", "Math", "JSON", "Object", "Array", "Promise", "Map",
      "Set", "Date", "Error", "fetch", "Record", "Partial", "Required", "string", "number", "boolean",
    ]),
  };

  function highlightHtmlOrXml(code) {
    const tokenRe = /(<!--[\s\S]*?-->)|(<\/?[A-Za-z][\w:-]*)|(\/?>)|([A-Za-z_:][\w:.-]*(?=\s*=))|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')/g;
    let out = "";
    let last = 0;
    let m;
    while ((m = tokenRe.exec(code)) !== null) {
      if (m.index > last) out += escapeHtml(code.slice(last, m.index));
      const [full, comment, tagOpen, tagClose, attr, str] = m;
      if (comment) out += `<span class="tok-comment">${escapeHtml(comment)}</span>`;
      else if (tagOpen) out += `<span class="tok-tag">${escapeHtml(tagOpen)}</span>`;
      else if (tagClose) out += `<span class="tok-tag">${escapeHtml(tagClose)}</span>`;
      else if (attr) out += `<span class="tok-attr">${escapeHtml(attr)}</span>`;
      else if (str) out += `<span class="tok-string">${escapeHtml(str)}</span>`;
      else out += escapeHtml(full);
      last = tokenRe.lastIndex;
    }
    if (last < code.length) out += escapeHtml(code.slice(last));
    return out;
  }

  function highlightJson(code) {
    const tokenRe = /("(?:\\.|[^"\\])*")(\s*:)?|(\b(?:true|false|null)\b)|(-?\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)/g;
    let out = "";
    let last = 0;
    let m;
    while ((m = tokenRe.exec(code)) !== null) {
      if (m.index > last) out += escapeHtml(code.slice(last, m.index));
      const [full, str, colon, kw, num] = m;
      if (str && colon) {
        out += `<span class="tok-attr">${escapeHtml(str)}</span>${escapeHtml(colon)}`;
      } else if (str) {
        out += `<span class="tok-string">${escapeHtml(str)}</span>`;
      } else if (kw) {
        out += `<span class="tok-keyword">${escapeHtml(kw)}</span>`;
      } else if (num) {
        out += `<span class="tok-number">${escapeHtml(num)}</span>`;
      } else {
        out += escapeHtml(full);
      }
      last = tokenRe.lastIndex;
    }
    if (last < code.length) out += escapeHtml(code.slice(last));
    return out;
  }

  function highlightCss(code) {
    const tokenRe = /(\/\*[\s\S]*?\*\/)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(#[0-9a-fA-F]{3,8}\b|\b\d+(?:\.\d+)?(?:px|em|rem|%|vh|vw|s|ms|deg)?\b)|(--[\w-]+)|(@[\w-]+)|([a-z-]+(?=\s*:))/g;
    let out = "";
    let last = 0;
    let m;
    while ((m = tokenRe.exec(code)) !== null) {
      if (m.index > last) out += escapeHtml(code.slice(last, m.index));
      const [full, comment, str, num, cssVar, atRule, prop] = m;
      if (comment) out += `<span class="tok-comment">${escapeHtml(comment)}</span>`;
      else if (str) out += `<span class="tok-string">${escapeHtml(str)}</span>`;
      else if (num) out += `<span class="tok-number">${escapeHtml(num)}</span>`;
      else if (cssVar) out += `<span class="tok-builtin">${escapeHtml(cssVar)}</span>`;
      else if (atRule) out += `<span class="tok-keyword">${escapeHtml(atRule)}</span>`;
      else if (prop) out += `<span class="tok-attr">${escapeHtml(prop)}</span>`;
      else out += escapeHtml(full);
      last = tokenRe.lastIndex;
    }
    if (last < code.length) out += escapeHtml(code.slice(last));
    return out;
  }

  function highlightGeneral(code, lang) {
    const kws = KEYWORDS_BY_LANG[lang] || KEYWORDS_BY_LANG.javascript;
    const builtins = BUILTINS_BY_LANG[lang] || new Set();
    const isCaseInsensitive = lang === "sql" || lang === "powershell";
    const hashComments = lang === "python" || lang === "bash" || lang === "powershell" || lang === "yaml" || lang === "toml";

    const pattern = hashComments
      ? /(#[^\n]*)|("""[\s\S]*?"""|'''[\s\S]*?'''|f?"(?:\\.|[^"\\\n])*"|f?'(?:\\.|[^'\\\n])*')|(@[A-Za-z_]\w*)|(\b0x[0-9a-fA-F]+\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)|(\b[A-Za-z_]\w*\b)(?=\s*\()|(\b[A-Za-z_]\w*\b)/g
      : /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|--[^\n]*)|(`(?:\\.|[^`\\])*`|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|(#\w+|@[A-Za-z_]\w*)|(\b0x[0-9a-fA-F]+\b|\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\b)|(\b[A-Za-z_]\w*\b)(?=\s*\()|(\b[A-Za-z_]\w*\b)/g;

    let out = "";
    let last = 0;
    let m;
    while ((m = pattern.exec(code)) !== null) {
      if (m.index > last) out += escapeHtml(code.slice(last, m.index));
      const [full, comment, str, decorator, num, fnIdent, ident] = m;
      if (comment) {
        out += `<span class="tok-comment">${escapeHtml(comment)}</span>`;
      } else if (str) {
        out += `<span class="tok-string">${escapeHtml(str)}</span>`;
      } else if (decorator) {
        out += `<span class="tok-decorator">${escapeHtml(decorator)}</span>`;
      } else if (num) {
        out += `<span class="tok-number">${escapeHtml(num)}</span>`;
      } else if (fnIdent) {
        const key = isCaseInsensitive ? fnIdent.toLowerCase() : fnIdent;
        if (kws.has(key)) out += `<span class="tok-keyword">${escapeHtml(fnIdent)}</span>`;
        else if (builtins.has(fnIdent)) out += `<span class="tok-builtin">${escapeHtml(fnIdent)}</span>`;
        else out += `<span class="tok-func">${escapeHtml(fnIdent)}</span>`;
      } else if (ident) {
        const key = isCaseInsensitive ? ident.toLowerCase() : ident;
        if (kws.has(key)) out += `<span class="tok-keyword">${escapeHtml(ident)}</span>`;
        else if (builtins.has(ident)) out += `<span class="tok-builtin">${escapeHtml(ident)}</span>`;
        else out += escapeHtml(ident);
      } else {
        out += escapeHtml(full);
      }
      last = pattern.lastIndex;
    }
    if (last < code.length) out += escapeHtml(code.slice(last));
    return out;
  }

  function highlightCode(code, lang) {
    const src = String(code || "");
    if (!src || lang === "text" || lang === "markdown") {
      return escapeHtml(src);
    }
    if (lang === "html" || lang === "xml") return highlightHtmlOrXml(src);
    if (lang === "json") return highlightJson(src);
    if (lang === "css") return highlightCss(src);
    return highlightGeneral(src, lang);
  }

  function registerRawCode(rawCode) {
    const id = `cb_${nextBlockId++}`;
    rawStore.set(id, String(rawCode || ""));
    if (rawStore.size > 600) {
      const firstKey = rawStore.keys().next().value;
      if (firstKey) rawStore.delete(firstKey);
    }
    return id;
  }

  function getRawCode(id) {
    return rawStore.has(id) ? rawStore.get(id) : null;
  }

  function renderCodeBlockHtml(rawCode, explicitLang, opts = {}) {
    const code = String(rawCode || "").replace(/\r\n/g, "\n").replace(/\n$/, "");
    const lang = detectLanguage(code, explicitLang);
    const blockId = registerRawCode(code);
    const highlighted = highlightCode(code, lang);
    const copyLabel = opts.copyLabel || "Copy";
    const applyTarget = opts.applyTargetPath ? String(opts.applyTargetPath).trim() : "";
    const applyLabel = opts.applyLabel || "Apply to";

    const applyBtnHtml = applyTarget
      ? `<button type="button" class="code-apply-btn" data-code-id="${blockId}" data-apply-path="${escapeHtml(applyTarget)}">💾 ${escapeHtml(applyLabel)} ${escapeHtml(applyTarget)}</button>`
      : "";

    return (
      `<div class="code-block" data-lang="${escapeHtml(lang)}">` +
        `<div class="code-block-header">` +
          `<span class="code-lang-badge">${escapeHtml(lang)}</span>` +
          `<div class="code-block-actions">` +
            applyBtnHtml +
            `<button type="button" class="code-copy-btn" data-code-id="${blockId}">📋 ${escapeHtml(copyLabel)}</button>` +
          `</div>` +
        `</div>` +
        `<pre class="code-block-pre"><code class="lang-${escapeHtml(lang)}">${highlighted}</code></pre>` +
      `</div>`
    );
  }

  window.KennyCodeBlocks = {
    detectLanguage,
    highlightCode,
    renderCodeBlockHtml,
    getRawCode,
  };
})();
