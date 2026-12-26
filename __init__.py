"""Hermes plugin: image and video generation on an Alibaba Cloud Token Plan."""


def register(ctx) -> None:
    from .image import TokenPlanImageProvider
    from .video import TokenPlanVideoProvider

    ctx.register_image_gen_provider(TokenPlanImageProvider())
    ctx.register_video_gen_provider(TokenPlanVideoProvider())
