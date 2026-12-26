# hermes-alibaba-token-plan

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) plugin that
generates images and videos on an
[Alibaba Cloud Model Studio Token Plan](https://docs.modelstudio.console.alibabacloud.com/en/model-studio/token-plan-overview).
It adds an `alibaba-token-plan` backend to Hermes's own `image_generate` and
`video_generate` tools. It is not an official Alibaba or Nous Research project.

## Quick start

You need Hermes 1.0.7 or later and a Personal Token Plan key (`sk-sp-...`).

```sh
hermes plugins install tiennm99/hermes-alibaba-token-plan --enable
hermes config set ALIBABA_TOKEN_PLAN_API_KEY <key>
hermes config set image_gen.provider alibaba-token-plan
hermes config set image_gen.model qwen-image-3.0-pro
hermes config set video_gen.provider alibaba-token-plan
hermes config set video_gen.model happyhorse-1.1
hermes gateway restart
```

For a named profile, add `-p <profile>` after `hermes`. Chat needs no plugin:
Hermes has a built-in `alibaba-token-plan` provider that reads the same key.

## Models

| Setting | Model | Inputs |
| --- | --- | --- |
| `image_gen.model` | `qwen-image-3.0-pro` (default) | Text, up to 3 images |
| | `wan2.7-image-pro`, `wan2.7-image` | Text, up to 9 images |
| `video_gen.model` | `happyhorse-1.1` (default) | Text, a first frame, or up to 9 reference images; 3-15 s, always with sound |
| | `happywan` | Text, first and last frame, or reference images, videos and audio; 2-45 s |
| | `wan3.0-video` | The same kinds of input as `happywan`; 2-30 s |

Reference videos and audio must be public URLs. Images may be local files.

## Good to know

- **Credits:** every image and video uses plan credits, and video uses far more.
  A request is never sent twice on its own.
- **Slow videos:** Hermes stops a tool call after 7 minutes by default, so the
  plugin waits 6 minutes for a video. A slower one still uses credits, and the
  plugin does not fetch it later, so avoid long videos at 1080p.
- **Shape:** an edited image keeps the shape the model picks unless you ask for
  square or portrait. `happyhorse-1.1` always follows a first frame's shape; the
  other video models follow it unless you ask for a ratio other than 16:9.
- **Plan terms:** Alibaba allows a Token Plan for
  [interactive use only](https://docs.modelstudio.console.alibabacloud.com/en/model-studio/token-plan-permissions-and-usage),
  by the subscriber alone. Do not use it in scheduled jobs or a shared bot.
- **What leaves your machine:** the prompt, the source media and the key go to
  `token-plan.ap-southeast-1.maas.aliyuncs.com` only. Results are downloaded
  into the Hermes cache. There is no telemetry.

## Development

Needs [uv](https://docs.astral.sh/uv/).

```sh
uv run --project dev ruff check .
uv run --project dev ruff format --check .
uv run --project dev pytest
```

## Licence

[Apache-2.0](LICENSE)
