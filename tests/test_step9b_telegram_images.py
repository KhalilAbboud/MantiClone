"""Offline Telegram image transport and authorization tests; no model or network."""
import io
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

from PIL import Image, PngImagePlugin
import pytest
import telegram_bot as tg


def pixels(fmt="PNG", size=(80, 40), **kwargs):
    buf = io.BytesIO()
    Image.new("RGB", size, "orange").save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def photo(file_id="photo_big", width=80, height=40, size=500):
    return {"file_id": file_id, "width": width, "height": height, "file_size": size}


def update(uid=123, chat_type="private", **fields):
    return {"update_id": 1, "message": {"chat": {"id": uid, "type": chat_type},
            "from": {"id": uid, "is_bot": False}, **fields}}


@pytest.fixture
def env():
    api, run, audit = Mock(), Mock(), Mock()
    api.download_image.return_value = pixels()
    run.return_value = {"out": {"final": NS(status="answered", answer="Sourced answer", citations=[
        NS(document_id="SAN-MAN-001", page=5, element_id="AL-01")], uncertainties=[], clarification_question=None)}}
    users = {"tech": ["maintenance"], "guest": ["visiteur"]}
    bot = tg.Bot(api, {123: "tech", 456: "guest"}, lambda: users, run, audit)
    return NS(bot=bot, api=api, run=run, audit=audit, users=users)


def test_photo_caption_and_active_manual_reach_existing_agent(env):
    env.bot.handle(update(text="SAN-MAN-001"))
    env.bot.handle(update(photo=[photo("small", 20, 10), photo()], caption="What does this LED mean?"))
    env.api.download_image.assert_called_once_with("photo_big")
    args, kw = env.run.call_args
    assert args == ("What does this LED mean?", {"id": "tech", "groups": ["maintenance"]}, env.audit)
    assert kw["backend"] == "groq" and kw["manual_id"] == "SAN-MAN-001" and kw["equipment_id"] is None
    with Image.open(io.BytesIO(kw["image"])) as im:
        assert im.size == (80, 40) and im.getpixel((0, 0)) == (255, 165, 0)
    assert "Analyse de l'image" in env.api.send.call_args_list[-2].args[1]
    assert "AL-01" in env.api.send.call_args.args[1]


@pytest.mark.parametrize("caption", [None, "", "   "])
def test_photo_without_caption_uses_generic_question(env, caption):
    env.bot.handle(update(photo=[photo()], caption=caption))
    assert env.run.call_args.args[0] == tg.DEFAULT_IMAGE_QUESTION
    assert env.run.call_args.kwargs["manual_id"] is None


def test_photo_greeting_does_not_bypass_analysis(env):
    env.bot.handle(update(photo=[photo()], caption="hi"))
    env.run.assert_called_once()


@pytest.mark.parametrize("command,scope", [("/san", "SAN-MAN-001"), ("/brocade", "BROCADEG620"), ("/auto", None)])
def test_caption_override_does_not_change_selection(env, command, scope):
    env.bot.handle(update(text="SAN-MAN-001"))
    env.bot.handle(update(photo=[photo()], caption=command+" What does it show?"))
    assert env.run.call_args.kwargs["manual_id"] == scope
    assert env.run.call_args.args[0] == "What does it show?"
    assert env.bot.manual_by_user[123] == "SAN-MAN-001"


def test_bare_caption_override(env):
    env.bot.handle(update(photo=[photo()], caption="/brocade"))
    assert env.run.call_args.args[0] == tg.DEFAULT_IMAGE_QUESTION
    assert env.run.call_args.kwargs["manual_id"] == "BROCADEG620"
    assert env.bot.manual_by_user == {}


@pytest.mark.parametrize("mime,fmt", [("image/jpeg", "JPEG"), ("image/png", "PNG")])
def test_send_as_file_supported(env, mime, fmt):
    env.api.download_image.return_value = pixels(fmt)
    env.bot.handle(update(document={"file_id": "original", "mime_type": mime}, caption="Identify this diagram"))
    env.api.download_image.assert_called_once_with("original")
    assert env.run.call_args.kwargs["image"]


def test_largest_valid_variant_not_over_limit():
    assert tg.image_file_id({"photo": [photo("small", 20, 10), photo("large", 160, 100, tg.MAX_IMAGE_BYTES+1), photo()]}) == "photo_big"


@pytest.mark.parametrize("fields", [
    {"photo": []}, {"photo": None}, {"photo": [photo("../bad")]},
    {"photo": [photo(size=tg.MAX_IMAGE_BYTES+1)]}, {"photo": [photo(size=True)]},
    {"photo": [photo(width=9000)]}, {"photo": [photo(width=4096, height=4096)]},
    {"photo": [photo()], "media_group_id": "album"},
    {"document": {"file_id": "abc", "mime_type": "application/pdf"}},
    {"document": {"file_id": "abc", "mime_type": "image/svg+xml"}},
    {"document": {"file_id": "abc", "mime_type": "image/png", "file_size": tg.MAX_IMAGE_BYTES+1}},
])
def test_invalid_upload_rejected_before_download(env, fields):
    env.bot.handle(update(**fields))
    env.api.download_image.assert_not_called()
    env.run.assert_not_called()
    assert env.api.send.call_args.args == (123, tg.IMAGE_ERROR)


@pytest.mark.parametrize("fields", [{"uid": 999}, {"chat_type": "group"}, {"from": {"id": 123, "is_bot": True}}, {"sender_chat": {"id": 123}}])
def test_unauthorized_images_never_download(env, fields):
    env.bot.handle(update(photo=[photo()], **fields))
    env.api.download_image.assert_not_called()
    env.run.assert_not_called()


def test_discovery_never_downloads(env):
    bot = tg.Bot(env.api, {}, Mock(), env.run, env.audit, identify=True)
    bot.handle(update(photo=[photo()], caption="/id"))
    env.api.download_image.assert_not_called()
    env.run.assert_not_called()
    bot.list_users.assert_not_called()


def test_guest_groups_preserved(env):
    env.bot.handle(update(uid=456, photo=[photo()]))
    assert env.run.call_args.args[1] == {"id": "guest", "groups": ["visiteur"]}


def test_revocation_during_download(env):
    def download(fid):
        del env.users["tech"]
        return pixels()
    env.api.download_image.side_effect = download
    env.bot.handle(update(photo=[photo()]))
    env.run.assert_not_called()
    assert env.api.send.call_args.args == (123, tg.DENIED)


def test_revocation_during_analysis(env):
    result = env.run.return_value
    def run(*args, **kwargs):
        env.users["tech"] = ["visiteur"]
        return result
    env.bot.run_request = run
    env.bot.handle(update(photo=[photo()]))
    assert env.api.send.call_args.args == (123, tg.DENIED)


@pytest.mark.parametrize("caption", ["/create_ticket", "x"*3001])
def test_bad_caption_no_download(env, caption):
    env.bot.handle(update(photo=[photo()], caption=caption))
    env.api.download_image.assert_not_called()
    env.run.assert_not_called()


@pytest.mark.parametrize("data", [b"not an image", b"", pixels("GIF"), pixels("WEBP"), pixels()[:50]])
def test_bad_content_no_agent(env, data):
    env.api.download_image.return_value = data
    env.bot.handle(update(photo=[photo()]))
    env.run.assert_not_called()
    assert env.api.send.call_args.args == (123, tg.IMAGE_ERROR)


def test_dimension_limit(monkeypatch):
    monkeypatch.setattr(tg, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(tg.ImageInputError):
        tg.normalize_image(pixels())


def test_metadata_removed_and_png_pixels_preserved():
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Comment", "PRIVATE_METADATA")
    raw = pixels(pnginfo=meta)
    output = tg.normalize_image(raw)
    assert b"PRIVATE_METADATA" not in output
    with Image.open(io.BytesIO(output)) as im:
        assert im.format == "PNG" and im.getpixel((0, 0)) == (255, 165, 0)


def test_reject_animated_png():
    a, b = Image.new("RGB", (20, 20), "orange"), Image.new("RGB", (20, 20), "black")
    buf = io.BytesIO()
    a.save(buf, format="PNG", save_all=True, append_images=[b], duration=100)
    with pytest.raises(tg.ImageInputError):
        tg.normalize_image(buf.getvalue())


def test_download_errors_are_safe(env, capsys):
    env.api.download_image.side_effect = tg.BotAPIError(404)
    env.bot.handle(update(photo=[photo()]))
    env.run.assert_not_called()
    assert env.api.send.call_args.args == (123, tg.DOWNLOAD_ERROR)
    assert "code=404" in capsys.readouterr().out


def test_fatal_download_error_propagates(env):
    env.api.download_image.side_effect = tg.BotAPIError(401)
    with pytest.raises(tg.BotAPIError):
        env.bot.handle(update(photo=[photo()]))
    env.run.assert_not_called()


def download_api(info=None, status=200, data=None):
    meta_conn, file_conn = Mock(), Mock()
    if info is None:
        info = {"file_path": "photos/file_12.jpg", "file_size": 500}
    meta_conn.getresponse.return_value = NS(status=200, read=lambda n: json.dumps({"ok": True, "result": info}).encode())
    file_response = Mock(status=status)
    file_response.read.return_value = pixels() if data is None else data
    file_conn.getresponse.return_value = file_response
    factory = Mock(side_effect=[meta_conn, file_conn])
    return tg.TelegramAPI("123:fake_token", connection_factory=factory), meta_conn, file_conn, factory, file_response


def test_getfile_and_fixed_origin_bounded_read():
    api, meta, file, factory, response = download_api()
    assert api.download_image("abc_123") == pixels()
    assert meta.request.call_args.args == ("POST", "/bot123:fake_token/getFile")
    assert json.loads(meta.request.call_args.kwargs["body"]) == {"file_id": "abc_123"}
    assert file.request.call_args.args == ("GET", "/file/bot123:fake_token/photos/file_12.jpg")
    assert all(c.args == (tg.HOST,) for c in factory.call_args_list)
    response.read.assert_called_once_with(tg.MAX_IMAGE_BYTES+1)
    meta.close.assert_called_once()
    file.close.assert_called_once()


@pytest.mark.parametrize("path", ["../secret.jpg", "/etc/file.jpg", "https://evil.test/a.jpg", "photos/%2e%2e/x.jpg", "photos/a.jpg?token=bad", "photos\\a.jpg", "photos/file.jpg\r\n", None])
def test_unsafe_remote_paths_never_download(path):
    api, _, file, factory, _ = download_api({"file_path": path})
    with pytest.raises(tg.BotAPIError):
        api.download_image("valid")
    assert factory.call_count == 1
    file.request.assert_not_called()


@pytest.mark.parametrize("size", [tg.MAX_IMAGE_BYTES+1, True, -1, 0])
def test_remote_metadata_size_limit(size):
    api, _, file, _, _ = download_api({"file_path": "documents/file.png", "file_size": size})
    with pytest.raises(tg.ImageInputError):
        api.download_image("valid")
    file.request.assert_not_called()


def test_download_rejects_redirect():
    api, _, file, factory, response = download_api(status=302)
    with pytest.raises(tg.BotAPIError):
        api.download_image("valid")
    assert factory.call_count == 2
    response.read.assert_not_called()
    file.close.assert_called_once()


def test_oversized_response_even_without_size_metadata(monkeypatch):
    monkeypatch.setattr(tg, "MAX_IMAGE_BYTES", 10)
    api, _, file, _, _ = download_api({"file_path": "documents/file.png"}, data=b"x"*11)
    with pytest.raises(tg.ImageInputError):
        api.download_image("valid")
    file.close.assert_called_once()


def test_download_exception_does_not_leak_token():
    api, _, file, _, _ = download_api()
    file.request.side_effect = OSError("secret 123:fake_token")
    with pytest.raises(tg.BotAPIError) as e:
        api.download_image("valid")
    assert "fake_token" not in str(e.value)
    file.close.assert_called_once()


def test_export_four_existing_images_uses_mapped_groups(tmp_path):
    from scripts.export_telegram_test_images import export_cases, FIGURES
    panel = tmp_path / "panel.png"
    panel.write_bytes(pixels())
    def fetch(conn, groups, document, element):
        assert groups == ["maintenance"]
        name, _, page, _ = next(x for x in FIGURES if x[1] == document and x[3] == element)
        path = tmp_path / (name + ".png")
        path.write_bytes(pixels())
        return {"page": page, "modality": "figure", "image_path": str(path)}
    out = tmp_path / "output"
    paths = export_cases(object(), ["maintenance"], fetch, panel=panel, output=out)
    assert len(paths) == 4 and all(p.is_file() for p in paths)
    assert [p.stem for p in paths] == ["01_SAN_AL01", "02_SAN_architecture", "03_Brocade_port_LEDs", "04_Brocade_power_fan"]


def test_export_missing_authorized_figure_writes_nothing(tmp_path):
    from scripts.export_telegram_test_images import export_cases
    panel = tmp_path / "panel.png"
    panel.write_bytes(pixels())
    out = tmp_path / "output"
    with pytest.raises(ValueError):
        export_cases(object(), ["visiteur"], lambda *a: None, panel=panel, output=out)
    assert not out.exists()
