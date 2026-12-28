"""Read-only presentation of GalleryManager records. Never trust a client path."""
from dataclasses import dataclass
from hashlib import sha256
from html import escape
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import gradio as gr

PAGE_SIZE = 24
# Active engines selectable for generation (plus the standalone upscaler).
ACTIVE_ENGINES = {
    "anima": "Anima 2B Turbo v1.2", "moss": "MOSS Image SFT 5B",
    "qwen21": "Qwen Image 2.1 Turbo", "krea2": "Krea 2 Turbo 12B",
    "z_image": "Z-Image Turbo", "wan21": "Wan 2.1 I2V",
    "upscaler": "Standalone Upscaler",
}
# Retired engines: historical media keeps its original label and stays
# viewable/filterable/downloadable/deletable/exportable, but these IDs are
# never selectable for generation.
HISTORICAL_ENGINES = {
    "chroma": "Chroma1 HD",
    "flux_fusion": "Flux Fusion V2",
}
RETIRED_ENGINE_IDS = frozenset(HISTORICAL_ENGINES)
# Display/filter labels for every engine that may appear in saved media.
ENGINES = {**ACTIVE_ENGINES, **HISTORICAL_ENGINES}
ICONS = {
    "studio": "M4 5h16v14H4z M10 5v14",
    "grid": "M4 4h6v6H4z M14 4h6v6h-6z M4 14h6v6H4z M14 14h6v6h-6z",
    "reuse": "M4 4v6h6 M4 10a8 8 0 1 1 1 7",
    "send": "M14 4h6v6 M20 4l-6 6 M4 14v6h6 M4 20l6-6",
    "download": "M12 3v12 M7 10l5 5 5-5 M4 16v4h16v-4",
    "close": "M6 6l12 12 M6 18L18 6",
    "copy": "M8 8h12v13H8z M16 5V3H4v13h1",
    "delete": "M4 6h16 M9 6V3h6v3 M6 6l1 15h10l1-15 M10 10v7 M14 10v7",
    "video": "M7 4l12 8-12 8z",
    "settings": "M3 7h4m4 0h10 M3 17h10m4 0h4 M7 5h4v4H7z M13 15h4v4h-4z",
    "image": "M3 4h18v16H3z M3 17l6-6 5 5 3-3 4 4 M15 8h1v1h-1z",
    "composer": "M4 5h16v6H4z M8 17l4-4 4 4",
}


def icon(name):
    return (f'<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" '
            f'stroke-linecap="round" stroke-linejoin="round" stroke-width="1.7" aria-hidden="true">'
            f'<path d="{ICONS[name]}"/></svg>')


NAV = f"""
<nav aria-label="Workspace">
 <strong><svg width="30" height="32" viewBox="0 0 32 32" fill="currentColor" aria-hidden="true">
 <path d="M16 1 31 9 16 17 1 9Z M1 13l15 8 15-8v4l-15 8L1 17Z M1 21l15 8 15-8v3l-15 8L1 24Z"/>
 </svg>Colab T4 <span>Diffusion</span></strong>
 <button data-view="studio" aria-pressed="true">{icon('studio')}Studio</button>
 <button data-view="gallery" aria-pressed="false">{icon('grid')}Gallery</button>
 <button id="composer-toggle" aria-expanded="true" aria-controls="composer" aria-label="Hide generator" title="Hide generator">{icon('composer')}</button>
 <button id="settings" aria-expanded="false" aria-controls="sidebar" aria-label="Settings">{icon('settings')}</button>
</nav>"""


@dataclass(frozen=True)
class Item:
    path: Path
    preview: Path | None
    meta: dict

    @property
    def key(self):
        return sha256(self.path.name.encode()).hexdigest()

    @property
    def video(self):
        return self.path.suffix == ".mp4"

    @property
    def engine(self):
        return str(self.meta.get("engine_id", "unknown"))

    @property
    def retired(self):
        return self.engine in RETIRED_ENGINE_IDS

    @property
    def name(self):
        return escape(ENGINES.get(self.engine, self.engine))


def items(manager, listing):
    """Preserve list_items' newest-first order, ignoring untrusted sidecar paths."""
    previews, paths, _ = listing
    root = manager.gallery_dir.resolve()
    for (thumb, _), media in zip(previews, paths):
        path, preview = Path(media), Path(thumb)
        if (path.is_symlink() or path.parent.resolve() != root or not path.is_file()
                or path.with_suffix(".json").is_symlink()
                or path.suffix not in (".png", ".jpg", ".webp", ".jpeg", ".mp4")):
            continue
        if (preview == path or preview.suffix != ".jpg" or not preview.is_file()
                or preview.is_symlink() or preview.parent.resolve() != root):
            preview = None
        meta = manager.get_metadata_for_media(media)
        if isinstance(meta, dict):
            yield Item(path, preview, meta)


def lookup(manager, key):
    # Legacy Python callbacks also accept a path, only by exact active membership.
    return next((i for i in items(manager, manager.list_items())
                 if key in (i.key, str(i.path))), None)


def page(records, kind, engine, order, limit):
    matches = [i for i in records if (kind == "All" or kind == ("Videos" if i.video else "Images"))
               and (engine == "All" or i.engine == engine)]
    if order == "Oldest first":
        matches.reverse()
    return matches[:limit], len(matches)


def url(path):
    prefix = "./" if gr.__version__.startswith("4.") else "./gradio_api/"
    return prefix + "file=" + quote(str(path.resolve()), safe="/")


def text(value):
    return escape(str(value)) if value is not None and value != "" else "—"


def resolution(m):
    return f'{text(m.get("width"))} × {text(m.get("height"))}' if m.get("width") and m.get("height") else "—"


def duration(m, key):
    val = m.get(key)
    return f"{val:.6g}s" if isinstance(val, (int, float)) else "—"


def actions(i, detail=False):
    send = "" if i.video else (
        f'<button data-action="send" title="Send to Upscaler" aria-label="Send to Upscaler">'
        f'{icon("send")}{"Send to Upscaler" if detail else ""}</button>')
    return (f'<button data-action="reuse" title="Reuse prompt, negative prompt, size, steps, CFG, shift and seed">'
            f'{icon("reuse")}Reuse Parameters</button>{send}'
            f'<a download href="{url(i.path)}" aria-label="Download" title="Download">'
            f'{icon("download")}{"Download" if detail else ""}</a>')


def card(i, grid=False):
    m = i.meta
    poster = (f'<img loading="lazy" src="{url(i.preview)}" alt="">' if i.preview
              else '<span class="no-preview">Preview unavailable</span>')
    badge = f'<span class="video-badge">{icon("video")}{duration(m, "duration_sec")}</span>' if i.video else ""
    photo = (f'<button class="photo" data-action="inspect" aria-label="View details for {i.name}">'
             f'{poster}{badge}</button>')
    if grid:
        return f'<article data-key="{i.key}">{photo}</article>'
    tags = [resolution(m), f'{text(m.get("fps"))} FPS' if i.video else f'{text(m.get("steps"))} steps',
            f'CFG {text(m.get("cfg"))}', f'Seed {text(m.get("seed"))}']
    chips = "".join(f"<span>{tag}</span>" for tag in tags if "—" not in tag)
    return f"""<article class="result" data-key="{i.key}">{photo}
    <section><header><h3>{i.name}</h3><time>{text(m.get('timestamp'))}</time></header>
    <p>{text(m.get('prompt'))}</p><div class="chips">{chips}</div>
    <div class="actions"><button data-action="inspect">Details</button>{actions(i)}</div>
    </section></article>"""


def render(records, grid=False):
    if not records:
        message = "No results match these filters." if grid else "Describe an image above to create your first result."
        return f'<div class="blank">{icon("image")}<b>No results yet</b>{message}</div>'
    cards = "".join(card(i, grid) for i in records)
    return f'<div class="{"masonry" if grid else "timeline"}">{cards}</div>'


def detail(i):
    if i is None:
        return '<dialog aria-label="Unavailable"><button data-action="close">Close</button>Media no longer available.</dialog>'
    m = i.meta
    media = (f'<video controls playsinline preload="metadata" src="{url(i.path)}"></video>' if i.video
             else f'<img src="{url(i.path)}" alt="{i.name} output">')
    loras = m.get("loras", m.get("custom_loras")) or []
    names = ", ".join(f'{v.get("name")} ({v.get("strength")})' if isinstance(v, dict) else str(v)
                      for v in loras)
    fields = [("Resolution", resolution(m)), ("Seed", text(m.get("seed"))),
              ("Sampler", text(m.get("sampler"))), ("Scheduler", text(m.get("scheduler"))),
              ("Steps", text(m.get("steps"))), ("CFG", text(m.get("cfg"))),
              ("Shift", text(m.get("shift"))), ("Render time", duration(m, "total_elapsed_sec")
               if "total_elapsed_sec" in m else duration(m, "elapsed_sec"))]
    if i.video:
        fields.extend([("FPS", text(m.get("fps"))), ("Duration", duration(m, "duration_sec")),
                       ("Frames", text(m.get("frames"))), ("Requested FPS", text((m.get("requested") or {}).get("fps")))])
    if m.get("seed") is not None:
        fields[1] = ("Seed", f'<button data-action="copy" data-source="seed-text" aria-label="Copy seed">'
                     f'<span id="seed-text">{text(m["seed"])}</span>{icon("copy")} </button>')
    props = "".join(f'<div><dt>{label}</dt><dd>{value}</dd></div>' for label, value in fields)
    timing = " · ".join(f"{label} {duration(m, key)}" for label, key in
                        [("Conditioning", "t_stage1"), ("Sampling", "t_stage2"), ("Decode", "t_stage3")] if key in m)
    return f"""<dialog id="detail-{uuid4().hex}" aria-label="Output details" data-key="{i.key}">
    <div class="viewer"><div class="original">{media}</div>
    <section><header><h2>{i.name}</h2>
    <button data-action="close" autofocus aria-label="Close">{icon('close')}</button></header>
    <time>{text(m.get('timestamp'))}</time>
    <h4>Prompt <button data-action="copy" data-source="positive">{icon('copy')}Copy Prompt</button></h4>
    <p id="positive">{text(m.get('prompt'))}</p>
    <h4>Negative prompt</h4><p>{text(m.get('negative_prompt'))}</p>
    <dl>{props}</dl><small>{timing}</small>
    <h4>Model</h4>{text(m.get('unet_name', m.get('upscale_info', m.get('engine_display'))))}
    <h4>LoRA</h4>{text(names or "None")}
    <h4>Text encoder / VAE</h4>{text(m.get('clip_name'))} / {text(m.get('vae_name'))}
    <div class="actions">{actions(i, True)}
    <button data-action="delete">{icon('delete')}Delete</button></div></section></div></dialog>"""


# Only media keys cross the bridge. The native dialog keeps both scroll containers
# mounted and inert while open. Use textContent (never HTML) for the clipboard.
BIND_UI = """() => {
  const root = document.getElementById("studio-root");
  if (!root || root.dataset.view) return;
  const find = selector => root.querySelector(selector);
  const settings = find("#settings");
  const composerToggle = find("#composer-toggle");
  // Gradio 6.34 measures on open and resize but misses nested panel scrolls.
  // Blur closes its listbox without changing the selection. Option scrolling stays native.
  const expandedCombo = '[role="combobox"][aria-expanded="true"]';
  for (const panel of root.querySelectorAll("#sidebar, #inputs")) {
    panel.addEventListener("scroll", () => panel.querySelector(expandedCombo)?.blur());
  }
  function drawer(open) {
    settings.setAttribute("aria-expanded", String(open));
    root.classList.toggle("expanded", open);
    find("#canvas").inert = open;
  }
  function setComposerCollapsed(collapsed) {
    root.classList.toggle("composer-collapsed", collapsed);
    if (composerToggle) {
      composerToggle.setAttribute("aria-expanded", String(!collapsed));
      const label = collapsed ? "Show generator" : "Hide generator";
      composerToggle.setAttribute("aria-label", label);
      composerToggle.setAttribute("title", label);
    }
  }
  function view(name) {
    drawer(false);
    root.dataset.view = name;
    root.querySelectorAll("nav button[data-view]").forEach(button =>
      button.setAttribute("aria-pressed", String(button.dataset.view === name)));
  }
  view("studio");
  matchMedia("(max-width: 800px)").addEventListener("change", () => { drawer(false); setComposerCollapsed(false); });
  let origin;
  new MutationObserver(() => {
    const dialog = find("dialog");
    if (!dialog || dialog.open) return;
    dialog.addEventListener("close", () => {
      dialog.querySelector("video")?.pause();
      // A job may have finished and replaced the cards while the viewer was open.
      const key = dialog.dataset.key;
      const section = root.dataset.view === "studio" ? "#history" : "#library";
      const target = origin?.isConnected ? origin : find(section + ' [data-key="' + key + '"] .photo');
      (target || find("nav [aria-pressed=true]")).focus({preventScroll: true});
    }, {once: true});
    dialog.showModal();
  }).observe(find("#viewer"), {childList:true, subtree:true});
  root.addEventListener("keydown", event => {
    if (event.key === "Escape" && root.classList.contains("expanded")) {
      if (event.target.matches(expandedCombo)) return;
      drawer(false);
      settings.focus();
    }
  });
  root.addEventListener("click", async event => {
    const button = event.target.closest("button");
    if (!button) return;
    if (button.dataset.view) return view(button.dataset.view);
    if (button === settings) return drawer(!root.classList.contains("expanded"));
    if (button === composerToggle) {
      drawer(false);
      return setComposerCollapsed(!root.classList.contains("composer-collapsed"));
    }
    const action = button.dataset.action;
    if (!action) return;
    const dialog = find("dialog");
    if (action === "close") return dialog.close();
    if (action === "copy") {
      try {
        await navigator.clipboard.writeText(find("#" + button.dataset.source).textContent);
        const label = button.lastChild;
        const previous = label.textContent;
        label.textContent = "Copied";
        setTimeout(() => label.textContent = previous, 1400);
      } catch {
        window.getSelection().selectAllChildren(find("#" + button.dataset.source));
      }
      return;
    }
    if (action === "delete" && !confirm("Delete this result and its metadata permanently?")) return;
    if (action === "inspect") origin = button;
    else dialog?.close();
    const field = find("#media-events textarea, #media-events input");
    field.value = button.closest("[data-key]").dataset.key;
    field.dispatchEvent(new Event("input", {bubbles:true}));
    find("#action-" + action).click();
    if (action === "send" || action === "reuse") {
      setComposerCollapsed(false);
      view("studio");
      find("#composer").scrollTop = 0;
    }
  });
}"""
