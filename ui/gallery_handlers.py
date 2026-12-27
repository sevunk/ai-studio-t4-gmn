"""History feed and masonry gallery callback factories."""
from typing import Callable, Dict

import gradio as gr

from ui import results_feed as feed
from ui.context import StudioContext
from ui.helpers import render_stepper_html


def create_gallery_handlers(ctx: StudioContext) -> Dict[str, Callable]:
    """Build gallery, history feed, inspection, parameter reuse, and export callbacks."""
    gal_mgr = ctx.gallery

    def use_last_result(path):
        for item in feed.items(gal_mgr, gal_mgr.list_items()):
            image = item.preview if item.video else item.path
            if image and str(image) == path:
                return gr.update(value=path)
        gr.Info("No recent image available.")
        return gr.update()

    def on_inspect_history_item(key):
        return feed.detail(feed.lookup(gal_mgr, key))

    def on_copy_history_params(selected_media_path: str):
        item = feed.lookup(gal_mgr, selected_media_path)
        if not item:
            return (*[gr.update() for _ in range(8)], render_stepper_html(banner_msg="Media no longer available."))
        meta = item.meta
        fields = ("prompt", "negative_prompt", "width", "height", "steps", "cfg", "shift", "seed")
        updates = [
            gr.update(value=str(meta[k]) if k == "seed" else meta[k])
            if meta.get(k) is not None
            else gr.update()
            for k in fields
        ]
        applied = ", ".join(k.replace("_", " ") for k in fields if meta.get(k) is not None)
        message = f"Reused: {applied}." if applied else "No reusable parameters available."
        if item.retired:
            message += (
                f" Warning: this result was made with the retired "
                f"{feed.HISTORICAL_ENGINES[item.engine]} engine, which is no longer "
                f"available; parameters were applied to the currently selected engine only."
            )
        return (
            *updates,
            render_stepper_html(banner_msg=message + " Engine, models, LoRAs, sampler and scheduler unchanged."),
        )

    def on_send_selected_to_upscaler(selected_media_path: str):
        item = feed.lookup(gal_mgr, selected_media_path)
        if not item or item.video:
            return gr.update(), gr.update(), render_stepper_html(banner_msg="Select an available image.")
        return gr.update(value=True), gr.update(value=str(item.path)), render_stepper_html(banner_msg="Image sent to Upscaler.")

    def on_delete_history_item(key):
        item = feed.lookup(gal_mgr, key)
        if not item or not gal_mgr.delete_item(str(item.path)):
            gr.Warning("Media unavailable or could not be deleted.")
        return "", gr.update(visible=False, value=None)

    def on_export_gallery_zip():
        zp = gal_mgr.export_all_to_zip()
        if not zp:
            gr.Info("There are no results to export.")
        return gr.update(visible=bool(zp), value=str(zp) if zp else None)

    def render_page(records, media, engine, order, count):
        shown, total = feed.page(records, media, engine, order, count)
        return feed.render(shown, grid=True), gr.update(visible=len(shown) < total), count

    def history_page(records, window, extend=False):
        count, last_key = window
        # New results can arrive between pages. Keep the loaded tail in view.
        if last_key:
            count = max(count, next((n for n, item in enumerate(records, 1) if item.key == last_key), 0))
        if extend:
            count += feed.PAGE_SIZE
        shown = records[:count]
        return (
            feed.render(shown),
            gr.update(visible=len(records) > count),
            (count, shown[-1].key if shown else None),
        )

    def load_older(window):
        return history_page(list(feed.items(gal_mgr, gal_mgr.list_items())), window, extend=True)

    def refresh(tuples, paths, summary, media, engine, order, count, window=(feed.PAGE_SIZE, None)):
        records = list(feed.items(gal_mgr, (tuples, paths, summary)))
        return (*history_page(records, window), *render_page(records, media, engine, order, count))

    def filter_gallery(media, engine, order, count=0):
        records = feed.items(gal_mgr, gal_mgr.list_items())
        return render_page(records, media, engine, order, count + feed.PAGE_SIZE)

    return {
        "use_last_result": use_last_result,
        "on_inspect_history_item": on_inspect_history_item,
        "on_copy_history_params": on_copy_history_params,
        "on_send_selected_to_upscaler": on_send_selected_to_upscaler,
        "on_delete_history_item": on_delete_history_item,
        "on_export_gallery_zip": on_export_gallery_zip,
        "render_page": render_page,
        "history_page": history_page,
        "load_older": load_older,
        "refresh": refresh,
        "filter_gallery": filter_gallery,
    }
