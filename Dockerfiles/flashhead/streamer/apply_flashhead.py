"""Turn the patched AVTR-1 streamer into FlashHead's. Run once, at image build, after
../../avtr1/live/apply_patches.py. Every edit must match exactly, or the build stops.

  constant.py, renderer/models.py   512x512, 24 frames for each piece
  renderer/config.py                ask the face service instead of AVTR-1's renderer
  worklets/rendering.py             cut pieces short (flash_pieces.py); FlashHead does not
                                    listen to the user, so the microphone is not queued for it
  localrtc/worklet.py               leave out cut frames; silence on interruption
  local_stream_cli.py               portraits from avatars/<name>/neutral.png; sessions end when
                                    nothing happens; their longest time comes from Kubernetes
  local_stream_ui.html, kio_avatar_settings.py, kio_avatar_mode.py
                                    the Tune panel with FlashHead's settings (flash_tuning.py)
  conversation_engines/local_engine.py  speech from the microphone counts as activity
  kio_required_env.py               this deployment's list of required settings
"""
import sys
from pathlib import Path

root = Path(sys.argv[1]) / "src"


def patch(name, *edits):
    path = root / name
    text = path.read_text(encoding="utf-8")
    for old, new in edits:
        if text.count(old) != 1:
            sys.exit(f"PATCH FAILED {name}: {text.count(old)} matches for:\n{old}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")
    print(f"patched {name} ({len(edits)})")


S = "avaturn_live_streamer/"
patch(S + "constant.py",
      ("VIDEO_RESOLUTION = (720, 1280)", "VIDEO_RESOLUTION = (512, 512)"),
      ("FRAMES_PER_RENDER_CHUNK = 5", "FRAMES_PER_RENDER_CHUNK = 24"))
patch(S + "renderer/models.py",
      ("present=FRAME_DURATION * 5,", "present=FRAME_DURATION * 24,"),
      ("future=FRAME_DURATION * 5 + Fraction(80, RENDERER_SPEECH_SAMPLE_RATE),", "future=Fraction(0),"))
patch(S + "renderer/config.py",
      ("        return RendererClient(model=model, instance_url=config.lb_or_instance_url, lb_url=None)",
       "        import flash_pieces\n\n        return flash_pieces.FaceClient(config.lb_or_instance_url)"))
patch(S + "worklets/rendering.py",
      ("from avaturn_live_streamer.core.logs import get_logger\n",
       "import flash_pieces\nfrom avaturn_live_streamer.core.logs import get_logger\n"),
      ("                        await speech_scheduler.append(buf, segment_id=sid)\n",
       "                        await speech_scheduler.append(buf, segment_id=sid)\n"
       "                        flash_pieces.session.speech_changed()\n"),
      ("                        await speech_scheduler.end_segment(sid)\n",
       "                        await speech_scheduler.end_segment(sid)\n"
       "                        flash_pieces.session.speech_changed()\n"),
      ("""                        await user_speech_scheduler.append(
                            buf.resample(constant.RENDERER_SPEECH_SAMPLE_RATE),
                            segment_id=SegmentId("user_speech"),
                        )
""", "                        pass\n"),
      ("""                        await user_speech_scheduler.start_segment(SegmentId("user_speech"))
""", "                        pass\n"),
      ("""                        await user_speech_scheduler.end_segment(SegmentId("user_speech"))
""", "                        pass\n"),
      ("""                    case DiscardAvatarSpeechBuffer():
                        await speech_scheduler.interrupt()
""", """                    case DiscardAvatarSpeechBuffer():
                        await speech_scheduler.interrupt()
                        flash_pieces.session.interrupted()
"""),
      ("            user_chunk = await user_speech_scheduler.do_step()\n",
       "            user_chunk = step_result  # FlashHead hears only her\n"
       "            flash_pieces.session.begin(next_ts, step_result.present)\n"),
      ("""            start_next_render_at = float(max(next_ts - durations.present / 2, clocks.now))
            sleep_for = start_next_render_at - clocks.now
""", """            waiting_since = clocks.now
            next_ts = await flash_pieces.session.wait(speech_scheduler, clocks, next_ts)
            sleep_for = clocks.now - waiting_since
"""),
      ("            await clocks.wakeup_at(start_next_render_at)\n", ""),
      ("                frame = Frame(\n", "                frame = flash_pieces.PieceFrame(\n                    piece=flash_pieces.session.number,\n"))
patch(S + "localrtc/worklet.py",
      ("            first_event = await sub.get_next()\n",
       "            import flash_pieces\n\n            pieces = flash_pieces.session\n"
       "            first_event = await pieces.next_frame(sub)\n"),
      ("                    await self._peer.push_audio_chunk(frame.audio)\n",
       "                    await self._peer.push_audio_chunk(pieces.audible(frame))\n"),
      ("                    next_event = await sub.get_next()\n",
       "                    next_event = await pieces.next_frame(sub)\n"))
patch(S + "local_stream_cli.py",
      ("    rendering = RenderingWorklet(renderer_registry, renderer_config)\n",
       '    __import__("flash_pieces").new_session()\n'
       "    rendering = RenderingWorklet(renderer_registry, renderer_config)\n"),
      ('    _kio_required.check("streamer")  # every setting must come from Kubernetes\n',
       '    _kio_required.check("streamer")  # every setting must come from Kubernetes\n'
       '    __import__("flash_tuning").use_deployment_values()\n'),
      ('help="Max session duration (s)")] = 3600,\n',
       'help="Max session duration (s)")] = _kio_required.number("KIO_MAX_SESSION", int),\n'),
      ("            timeout_worklet.run,\n",
       "            timeout_worklet.run,\n"
       '            __import__("flash_tuning").QuietTimeout(_kio_required.number("KIO_QUIET_TIMEOUT")).run,\n'),
      ("        _LOGGER.info(\"avatar settings saved\", avatar=avatar_id, overrides=saved)\n",
       "        __import__(\"flash_tuning\").activity()\n"
       "        _LOGGER.info(\"avatar settings saved\", avatar=avatar_id, overrides=saved)\n"),
      ("            engine.enqueue(text, interrupt=body.interrupt, mode=body.mode)\n",
       "            engine.enqueue(text, interrupt=body.interrupt, mode=body.mode)\n"
       '            __import__("flash_tuning").activity()\n'),
      ('storage.glob(f"*/avatars_artifacts/reference_frames/{avatar_id}.png")',
       'storage.glob(f"avatars/{avatar_id}/neutral.png")'))
patch(S + "local_stream_ui.html",
      # "saving…" and "saved …" on a line of their own, always there: they changed the height of
      # the header, and every setting below it jumped while a slider was dragged.
      ("    .kio-tune-head .kio-grow { flex: 1 1 auto; color: #9a9; font-size: 12px; }\n",
       "    .kio-tune-head .kio-grow { flex: 0 0 100%; order: 1; height: 1.4em; line-height: 1.4em; overflow: hidden;\n"
       "      white-space: nowrap; text-overflow: ellipsis; color: #9a9; font-size: 12px; }\n"
       "    #kio-tune { scrollbar-gutter: stable; overflow-anchor: none; }\n"),
      # One setting applies to every pose here; AVTR-1 has two.
      ("its own settings, and the two that apply to every pose.", "its own settings, and the strength of all poses."),
      ("(The two \u201cAll poses\u201d settings are left as they are.)", "(The strength of all poses is left as it is.)"),
      ("""              } else {
                c.text = document.createElement(f.kind === "longtext" ? "textarea" : "input");
""", """              } else if (f.key === "face.background" && backgrounds.length) {
                c.text = document.createElement("select");
                [""].concat(backgrounds).forEach(function (b) {
                  var o = document.createElement("option"); o.value = b;
                  o.textContent = b || "(as the page or the HUD asks)"; c.text.appendChild(o);
                });
                c.text.addEventListener("change", function () { change(f, c.text.value); });
                row.appendChild(c.text);
              } else {
                c.text = document.createElement(f.kind === "longtext" ? "textarea" : "input");
"""),
      ("              build(); applyPoseFilter();\n",
       "              try { backgrounds = (await (await fetch(\"/avatars\")).json()).backgrounds || []; } catch (e) {}\n"
       "              build(); applyPoseFilter();\n"),
      ("saving = 0, voices = null;", "saving = 0, voices = null, backgrounds = [];"))
patch(S + "conversation_engines/local_engine.py",
      ("""                        self._tell("hearing", on=True)
""", """                        self._tell("hearing", on=True)
                        __import__("flash_tuning").activity()
"""))
patch("kio_avatar_settings.py",
      ("SCHEMA: list[dict] = [\n", "_FIELDS = __import__(\"flash_tuning\").fields(_FIELDS)\nSCHEMA: list[dict] = [\n"),
      ('_LEGACY = {"eye_gain": "gain.eyelids"}', "_LEGACY: dict[str, str] = {}"))
import flash_tuning  # noqa: E402 - copied next to this file by the Dockerfile

patch("kio_avatar_mode.py",
      ('POSE_MODES = ("thinking", "tool", "listening", "waiting", "compacting")', f"POSE_MODES = {flash_tuning.STATES!r}"))
patch("kio_required_env.py",
      ('    "KIO_IDLE_TIMEOUT": (_INT, "seconds without activity before a session is ended"),\n',
       '    "KIO_IDLE_TIMEOUT": (_INT, "seconds without anyone connected before a session is ended"),\n'
       '    "KIO_QUIET_TIMEOUT": (_FLOAT, "seconds in which nothing happens before a session is ended; 0 = never"),\n'
       '    "KIO_MAX_SESSION": (_INT, "longest time a session may last, in seconds"),\n'
       + "".join(f'    "{name}": (_FLOAT, "starting value of a Tune panel setting: tune.yaml"),\n' for name in (flash_tuning.KEYS | flash_tuning.POSE_KEYS).values())),
      ('    "RENDERER_PORT": (_INT, "port of the renderer API inside the pod (bound to 127.0.0.1)"),\n'
       '    "PIXI_FROZEN": (_STR, \'"true" so pixi never re-solves the locked environments\'),\n',
       '    "RENDERERS__RENDERERS__AVTRN_1__MODE": (_STR, \'"single": one face service\'),\n'
       '    "RENDERERS__RENDERERS__AVTRN_1__LB_OR_INSTANCE_URL": (_STR, "address of the face service"),\n'
       '    "KIO_RENDER_AHEAD_S": (_FLOAT, "how long before it is shown each piece is asked for"),\n'),
      ('"directory holding the model artifacts and avatar_settings.json"', '"directory holding avatars/ and avatar_settings.json"'),
      ('    "HF_HOME": (_STR, "Hugging Face cache directory"),\n'
       '    "HF_HUB_OFFLINE": (_FLAG, \'"1" so nothing is fetched from the Hub at run time\'),\n'
       '    "HF_HUB_DISABLE_TELEMETRY": (_FLAG, \'"1" to disable Hub telemetry\'),\n', ""),
      ("(manual/avtr1: the deployment file, and voice.yaml for the shared voice settings)",
       "(manual/flashhead: deployment.yaml and voice.yaml)"))
